#!/usr/bin/env python3
"""Build a small chat SFT dataset (train/valid/test JSONL) for mlx-lm.

Default: 1,000 human-written examples sampled (stratified by category) from
databricks/databricks-dolly-15k (CC BY-SA 3.0). Or bring your own JSONL with --input, in any of
these shapes (one object per line):

  {"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
  {"prompt": "...", "completion": "..."}
  {"instruction": "...", "input": "...", "output": "..."}          # Alpaca style

Examples longer than --max-tokens (after the chat template is applied) are dropped instead of
being silently truncated during training.

  .venv/bin/python finetune/prepare_data.py                         # Dolly, 1k examples
  .venv/bin/python finetune/prepare_data.py --input my.jsonl --out data/my_sft
"""
import argparse
import collections
import json
import os
import random
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOLLY_URL = "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl"


def to_messages(rec: dict):
    if "messages" in rec:
        msgs = [m for m in rec["messages"] if m.get("content")]
        return msgs if msgs and msgs[-1]["role"] == "assistant" else None
    if "prompt" in rec and "completion" in rec:
        return [{"role": "user", "content": rec["prompt"]}, {"role": "assistant", "content": rec["completion"]}]
    if "instruction" in rec:
        extra = rec.get("input") or rec.get("context") or ""
        user = rec["instruction"] + (f"\n\n{extra}" if extra.strip() else "")
        answer = rec.get("output") or rec.get("response")
        return [{"role": "user", "content": user}, {"role": "assistant", "content": answer}] if answer else None
    return None


def load_dolly(cache_dir: str):
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, "databricks-dolly-15k.jsonl")
    if not os.path.exists(path):
        print(f"downloading {DOLLY_URL}")
        urllib.request.urlretrieve(DOLLY_URL, path + ".part")
        os.replace(path + ".part", path)
    recs = [json.loads(line) for line in open(path, encoding="utf-8")]
    out = []
    for r in recs:
        if len(r["response"].strip()) < 20:
            continue
        ctx = r.get("context", "").strip()
        user = r["instruction"].strip() + (f"\n\nContext:\n{ctx}" if ctx else "")
        out.append(({"messages": [{"role": "user", "content": user},
                                  {"role": "assistant", "content": r["response"].strip()}]}, r["category"]))
    return out


def stratified_sample(items, n, seed):
    rng = random.Random(seed)
    by_cat = collections.defaultdict(list)
    for rec, cat in items:
        by_cat[cat].append(rec)
    for v in by_cat.values():
        rng.shuffle(v)
    cats = sorted(by_cat)
    picked = []
    while len(picked) < n and any(by_cat.values()):
        for c in cats:
            if by_cat[c] and len(picked) < n:
                picked.append(by_cat[c].pop())
    rng.shuffle(picked)
    return picked


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", help="your own JSONL file (default: Dolly-15k sample)")
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "sft_1k"))
    ap.add_argument("-n", "--num-examples", type=int, default=1000)
    ap.add_argument("--valid-frac", type=float, default=0.05)
    ap.add_argument("--test-frac", type=float, default=0.05)
    ap.add_argument("--max-tokens", type=int, default=1024, help="drop examples longer than this")
    ap.add_argument("--tokenizer", default=os.path.join(ROOT, "models", "Muse-Glimmer-1.5-30B-MLX-4bit"))
    ap.add_argument("--effort", default="low", help="reasoning_effort used to render the template")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    if a.input:
        raw = [json.loads(l) for l in open(a.input, encoding="utf-8") if l.strip()]
        items = [({"messages": m}, "user") for m in map(to_messages, raw) if m]
        print(f"read {len(items)} usable examples from {a.input}")
    else:
        items = load_dolly(os.path.join(ROOT, "data", "raw"))
        print(f"Dolly-15k: {len(items)} usable examples")

    tok = None
    if os.path.isdir(a.tokenizer):
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tokenizer)

    def n_tokens(rec):
        if tok is None:
            return sum(len(m["content"]) for m in rec["messages"]) // 3  # rough fallback
        return len(tok.apply_chat_template(rec["messages"], tokenize=True, return_dict=False,
                                           reasoning_effort=a.effort))

    pool = stratified_sample(items, len(items), a.seed) if not a.input else [rec for rec, _ in items]
    kept, dropped, lengths = [], 0, []
    for rec in pool:
        if len(kept) >= a.num_examples:
            break
        L = n_tokens(rec)
        if L > a.max_tokens:
            dropped += 1
            continue
        kept.append(rec)
        lengths.append(L)
    random.Random(a.seed).shuffle(kept)   # so a file sorted by topic still splits evenly

    n_valid = max(1, int(len(kept) * a.valid_frac))
    n_test = max(1, int(len(kept) * a.test_frac))
    splits = {"valid": kept[:n_valid], "test": kept[n_valid:n_valid + n_test], "train": kept[n_valid + n_test:]}
    os.makedirs(a.out, exist_ok=True)
    for name, recs in splits.items():
        with open(os.path.join(a.out, f"{name}.jsonl"), "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    lengths.sort()
    print(f"wrote {a.out}: train={len(splits['train'])} valid={len(splits['valid'])} test={len(splits['test'])} "
          f"(dropped {dropped} longer than {a.max_tokens} tokens)")
    if lengths:
        print(f"tokens/example: median {lengths[len(lengths) // 2]}, p95 {lengths[int(len(lengths) * .95)]}, "
              f"max {lengths[-1]}, total {sum(lengths):,}")


if __name__ == "__main__":
    sys.exit(main())
