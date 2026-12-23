#!/usr/bin/env python3
"""How well do the original and the fine-tuned model predict held-out examples? Both are scored in one pass.

LoRA only changes the model's top layers, so each example goes through the shared layers once and through the top ones
twice, with and without the adapter. The two models see exactly the same tokens, so the scores compare example by
example. Reading in short pieces through KV caches, as the chat engine does, keeps the memory near the weights' own
size (16.4 GB at 8,192 tokens). Close other model apps first.

  .venv/bin/python finetune/study/heldout_loss.py --adapter adapters/novelist_cot --data data/novelist_cot/test.jsonl

Loss is per trained token (the plan and the reply, not the request); lower is better. Use held-out texts the model has
never seen in any form: finetune/prepare_data.py keeps the versions of one text on one side of the split.
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402
import numpy as np  # noqa: E402
from mlx_lm import load  # noqa: E402
from mlx_lm.tuner.lora import LoRALinear  # noqa: E402
from mlx_lm.utils import maybe_set_recommended_wired_limit  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
END_OF_PLAN = 200007        # <|eom|>: Glimmer's reasoning channel ends here and the reply begins
PIECE = 768                 # tokens read at a time

_lora_call = LoRALinear.__call__
_adapter_on = True


def _switchable_lora(self, x):
    return _lora_call(self, x) if _adapter_on else self.linear(x)


LoRALinear.__call__ = _switchable_lora


class Scorer:
    def __init__(self, model, stop_gb: float):
        self.model, self.stop_gb = model, stop_gb
        self.first = min(i for i, layer in enumerate(model.layers)
                         if any(isinstance(m, LoRALinear) for _, m in layer.named_modules()))

    def token_losses(self, ids: list[int], start: int) -> tuple[np.ndarray, np.ndarray]:
        """The loss of every token from position `start` on: (original model, fine-tuned model)."""
        global _adapter_on
        model, body, first = self.model, self.model.model, self.first
        x = mx.array([ids])
        shared = model.make_cache()
        top = {False: shared[first:], True: model.make_cache()[first:]}
        out = {False: [], True: []}
        for s in range(0, len(ids) - 1, PIECE):
            e = min(s + PIECE, len(ids) - 1)
            h = mx.fast.rms_norm(body.embed_tokens(x[:, s:e]), None, body.embed_eps)
            masks = body._masks(h, shared)
            for i in range(first):
                h = body.layers[i](h, masks[i], shared[i])
            mx.eval(h)
            for _adapter_on in (False, True):
                y = h
                for i in range(first, len(body.layers)):
                    y = body.layers[i](y, masks[i], top[_adapter_on][i - first])
                y = body.norm(y)
                mx.eval(y)
                out[_adapter_on] += self._losses(x, y, s, max(s, start - 1), e)
            _adapter_on = True
            if mx.get_peak_memory() / 1e9 > self.stop_gb:
                sys.exit(f"Stopping: {mx.get_peak_memory() / 1e9:.1f} GB in use, over --stop-gb.")
        return np.concatenate(out[False]), np.concatenate(out[True])

    def _losses(self, x, hidden, offset, begin, end):
        cap, mult = self.model.args.final_logit_softcapping, self.model.args.output_multiplier
        parts = []
        for p in range(begin, end, 256):             # the 202,048 scores per token, a few tokens at a time
            q = min(p + 256, end)
            logits = (self.model.lm_head(hidden[:, p - offset:q - offset]) * mult).astype(mx.float32)
            loss = nn.losses.cross_entropy(mx.tanh(logits / cap) * cap, x[:, p + 1:q + 1])[0]
            mx.eval(loss)
            parts.append(np.array(loss))
        return parts


def interval(values: list[float], rounds: int = 4000) -> tuple[float, float]:
    """95% bootstrap interval of the mean."""
    rng = random.Random(0)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(rounds))
    return means[int(0.025 * rounds)], means[int(0.975 * rounds)]


def summarize(rows: list[dict]) -> None:
    per_token = {m: [(r["plan_loss"][m] + r["reply_loss"][m]) / (r["plan_tokens"] + r["reply_tokens"]) for r in rows]
                 for m in ("original", "tuned")}
    change = [t - o for o, t in zip(per_token["original"], per_token["tuned"])]
    lo, hi = interval(change)
    n = len(rows)
    original, tuned = (sum(per_token[m]) / n for m in ("original", "tuned"))
    print(f"\n{n} examples: original {original:.3f}, fine-tuned {tuned:.3f}, change {tuned - original:+.3f} "
          f"(95% interval {lo:+.3f} to {hi:+.3f}); "
          f"the fine-tuned model is better on {sum(c < 0 for c in change)} of {n}")
    for part in ("plan", "reply"):
        have = [r for r in rows if r[f"{part}_tokens"]]
        if have:
            o, t = (sum(r[f"{part}_loss"][m] / r[f"{part}_tokens"] for r in have) / len(have)
                    for m in ("original", "tuned"))
            print(f"  {part:5}  {o:.3f} -> {t:.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--data", required=True, help="held-out examples: a JSONL file of {\"messages\": [...]}")
    ap.add_argument("-n", type=int, default=0, help="score only the first N examples (0: all)")
    ap.add_argument("--max-tokens", type=int, default=8192, help="cut longer examples here, as training does")
    ap.add_argument("--effort", default="low", help="reasoning_effort used to render the template, as in training")
    ap.add_argument("--stop-gb", type=float, default=17.5, help="stop if MLX needs more memory than this")
    ap.add_argument("--model", default=str(ROOT / "models" / "Muse-Glimmer-1.5-30B-MLX-4bit"))
    ap.add_argument("--out", help="write the loss of every example to this JSONL file")
    a = ap.parse_args()

    mx.set_cache_limit(512 << 20)
    maybe_set_recommended_wired_limit()             # without it macOS compresses the weights and scoring crawls
    model, tok = load(a.model, adapter_path=a.adapter)
    model.eval()
    scorer = Scorer(model, a.stop_gb)
    lines = [line for line in open(a.data, encoding="utf-8") if line.strip()]
    rows, n_tokens, tic = [], 0, time.time()
    for k, line in enumerate(lines[:a.n or None], 1):
        messages = json.loads(line)["messages"]
        ids = tok.apply_chat_template(messages, return_dict=False, reasoning_effort=a.effort)[:a.max_tokens]
        start = len(tok.apply_chat_template(messages[:-1], return_dict=False, reasoning_effort=a.effort,
                                            add_generation_prompt=True))
        if start >= len(ids):
            continue                                # the request alone fills the window
        original, tuned = scorer.token_losses(ids, start)
        plan = ids.index(END_OF_PLAN, start) + 1 - start if END_OF_PLAN in ids[start:] else 0
        rows.append({"example": k - 1, "tokens": len(ids), "plan_tokens": plan, "reply_tokens": len(original) - plan,
                     "plan_loss": {"original": float(original[:plan].sum()), "tuned": float(tuned[:plan].sum())},
                     "reply_loss": {"original": float(original[plan:].sum()), "tuned": float(tuned[plan:].sum())}})
        n_tokens += len(ids)
        mx.clear_cache()
        if k <= 2 or k % 10 == 0:
            print(f"{k}/{len(lines[:a.n or None])}  {n_tokens / (time.time() - tic):.0f} tokens/s  "
                  f"peak {mx.get_peak_memory() / 1e9:.1f} GB", flush=True)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    summarize(rows)


if __name__ == "__main__":
    main()
