#!/usr/bin/env python3
"""LoRA / QLoRA fine-tuning for Muse Glimmer 1.5 on Apple Silicon (wraps `mlx_lm.lora`).

Why a wrapper: Glimmer's chat template renders a "Reasoning strength" header from the
`reasoning_effort` template argument, and `mlx_lm.lora` renders training conversations without it
(so every example would claim the default, xhigh). This pins the effort used for training data
(GLIMMER_SFT_EFFORT, default "low"; use the same effort at inference). Every `mlx_lm.lora` flag
passes through unchanged, e.g.

  .venv/bin/python finetune/train.py -c finetune/sft_1k.yaml
  .venv/bin/python finetune/train.py -c finetune/sft_1k.yaml --iters 20     # smoke test

After training, the checkpoint with the lowest validation loss is also kept as <adapter_path>-best.
"""
import os

EFFORT = os.environ.get("GLIMMER_SFT_EFFORT", "low")

import transformers.tokenization_utils_base as _tub  # noqa: E402

_orig_apply = _tub.PreTrainedTokenizerBase.apply_chat_template


def _apply_with_effort(self, conversation, *args, **kwargs):
    if EFFORT and EFFORT != "default":
        kwargs.setdefault("reasoning_effort", EFFORT)
    return _orig_apply(self, conversation, *args, **kwargs)


_tub.PreTrainedTokenizerBase.apply_chat_template = _apply_with_effort

import shutil  # noqa: E402
from pathlib import Path  # noqa: E402

from mlx_lm import lora  # noqa: E402
from mlx_lm.tuner.callbacks import TrainingCallback  # noqa: E402


class KeepBest(TrainingCallback):
    """Records validation losses, so the best saved checkpoint can be kept next to the final adapter."""

    def __init__(self):
        self.vals: list[tuple[int, float]] = []

    def on_val_loss_report(self, info: dict):
        # mlx-lm reports the loss of the weights after `iteration` steps; checkpoints are named after the next step.
        self.vals.append((info["iteration"] + 1, float(info["val_loss"])))


def keep_best(args, cb: KeepBest) -> None:
    folder = Path(args.adapter_path)
    if not getattr(args, "train", False) or not (folder / "adapter_config.json").exists():
        return
    ranked = []
    for step, loss in cb.vals:
        ckpt = folder / f"{step:07d}_adapters.safetensors"
        if not ckpt.exists() and step >= args.iters:
            ckpt = folder / "adapters.safetensors"
        if ckpt.exists() and step > 1:
            ranked.append((loss, step, ckpt))
    if not ranked:
        return
    loss, step, ckpt = min(ranked)
    best = folder.parent / f"{folder.name}-best"
    best.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ckpt, best / "adapters.safetensors")
    shutil.copy2(folder / "adapter_config.json", best / "adapter_config.json")
    final = ranked[-1]
    print(f"[glimmer] best validation loss {loss:.3f} at step {step} -> {best}"
          + (f"  (final step {final[1]}: {final[0]:.3f})" if final[1] != step else "  (the final step)"), flush=True)


_run = lora.run


def run_keeping_best(args, training_callback=None):
    cb = KeepBest()
    out = _run(args, training_callback=training_callback or cb)
    keep_best(args, cb)
    return out


lora.run = run_keeping_best

if __name__ == "__main__":
    # mlx-lm wires the model into GPU memory when training, but not in --test mode. Without it macOS
    # compresses the 14 GB of weights under memory pressure and evaluation crawls (~25 s per example).
    from mlx_lm.utils import maybe_set_recommended_wired_limit
    maybe_set_recommended_wired_limit()
    print(f"[glimmer] training conversations rendered with reasoning_effort={EFFORT!r}", flush=True)
    lora.main()
