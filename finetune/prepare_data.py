#!/usr/bin/env python3
"""Build a chat SFT dataset (train/valid/test JSONL) for mlx-lm.

Default: 1,000 human-written examples sampled (stratified by category) from
databricks/databricks-dolly-15k (CC BY-SA 3.0). Or bring your own data with --input: a JSONL file or a
Parquet file, one example per row, in any of these shapes:

  {"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
  {"prompt": "...", "completion": "..."}
  {"instruction": "...", "input": "...", "output": "..."}          # Alpaca style

Reasoning: if an answer starts with <think>...</think> (or <reasoning>...</reasoning>), as in DeepSeek-R1-style
datasets, the reasoning goes into Glimmer's private reasoning channel (`reasoning_content`) and any <answer> tags
are removed, so the model learns to think first and then answer. A second plan in the middle of an answer is cut out.
Prompts that mention those tags are reworded ("your private reasoning", "your final reply"), since Glimmer has no
such tags.

Examples longer than --max-tokens (after the chat template is applied) are dropped instead of being silently
truncated during training. With --trim-context, an over-long Alpaca-style `input` of 2,000 characters or more (say,
the story so far in a continuation task) is shortened instead: its first paragraph and its end are kept, and the
middle is cut.

Some datasets hold one text in several rows: a story, then longer versions of it. Rows that share a passage go to the
same side of the train/validation/test split, so the held-out examples are texts the model has never seen.

  .venv/bin/python finetune/prepare_data.py                         # Dolly, 1k examples
  .venv/bin/python finetune/prepare_data.py --input my.jsonl --out data/my_sft
  .venv/bin/python finetune/prepare_data.py --input novelist.parquet --out data/novelist_cot -n 0 \\
      --max-tokens 8192 --trim-context --exclude type=translation
"""
import argparse
import collections
import json
import os
import random
import re
import sys
import urllib.request
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOLLY_URL = "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl"
THINK = re.compile(r"^\s*<(think|reasoning)>(.*?)</\1>\s*", re.S)
LATER_THINK = re.compile(r"(?:\s*<(think|reasoning)>.*?</\1>\s*)+", re.S)
leftovers = collections.Counter()


def split_reasoning(text: str):
    """'<think>plan</think><answer>story</answer>' -> ('plan', 'story'); text without tags -> (None, text).

    Some answers were written in rounds, and the plan for each later round was left in the middle of the story. Those
    plans are cut out: trained on them, the model starts planning again halfway through its reply. An answer whose
    tags don't pair up comes back empty, and the example isn't used."""
    m = THINK.match(text or "")
    if not m:
        return None, text
    answer, n_plans = LATER_THINK.subn("\n\n", text[m.end():])
    answer = re.sub(r"\s*</?answer>\s*", "\n\n", answer).strip()
    if re.search(r"</?(think|reasoning)>", answer):
        leftovers["unusable"] += 1
        answer = ""
    elif n_plans:
        leftovers["cleaned"] += 1
    return m.group(2).strip(), answer


def reword_tags(prompt: str) -> str:
    prompt = re.sub(r"<(think|reasoning)>", "your private reasoning", prompt)
    prompt = re.sub(r"<answer>", "your final reply", prompt)
    return re.sub(r"</(think|reasoning|answer)>", "", prompt)


def to_example(rec: dict):
    """A record -> {"head": instruction, "body": input or None, "reasoning", "answer"} or {"messages": [...]}."""
    if "messages" in rec:
        msgs = [dict(m) for m in rec["messages"] if m.get("content")]
        if not msgs or msgs[-1]["role"] != "assistant":
            return None
        last = msgs[-1]
        reasoning, answer = split_reasoning(last["content"])
        if reasoning:
            if not answer:
                return None
            last.update(content=answer, reasoning_content=reasoning)
        for m in msgs[:-1]:
            if m["role"] == "user":
                m["content"] = reword_tags(m["content"])
        return {"messages": msgs}
    if "prompt" in rec and "completion" in rec:
        head, body, out = rec["prompt"], None, rec["completion"]
    elif "instruction" in rec:
        head, body = rec["instruction"], (rec.get("input") or rec.get("context") or "").strip() or None
        out = rec.get("output") or rec.get("response")
    else:
        return None
    if not out:
        return None
    reasoning, answer = split_reasoning(out)
    if not answer:
        return None
    return {"head": reword_tags(head).strip(), "body": reword_tags(body) if body else None,
            "reasoning": reasoning, "answer": answer}


def messages_of(ex: dict, body: str | None = "keep"):
    if "messages" in ex:
        return ex["messages"]
    body = ex["body"] if body == "keep" else body
    user = ex["head"] + (f"\n\n{body}" if body else "")
    assistant = {"role": "assistant", "content": ex["answer"]}
    if ex["reasoning"]:
        assistant["reasoning_content"] = ex["reasoning"]
    return [{"role": "user", "content": user}, assistant]


def load_rows(path: str) -> list[dict]:
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq
        return pq.read_table(path).to_pylist()
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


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


def field_filter(specs: list[str]):
    """['type=story,era', 'lang=en'] -> {'type': {'story', 'era'}, 'lang': {'en'}}"""
    out = {}
    for spec in specs or []:
        key, _, values = spec.partition("=")
        out.setdefault(key, set()).update(v for v in values.split(",") if v)
    return out


RUN, PASSAGE = 13, 150        # texts are compared in runs of 13 words; this many shared runs make a shared passage
BOILERPLATE = 20              # a run found in more examples than this is instruction wording, not a text


def text_groups(examples: list[list[dict]], max_runs: int = 4_000_000) -> list[int]:
    """A group number per example (a list of messages); examples that share a passage get the same number.

    Two examples share a passage when they have PASSAGE runs in common, or half of the shorter one's. Large datasets
    are compared on a fixed sample of their runs, about `max_runs` of them, to keep the memory small."""
    import numpy as np
    word = re.compile(r"\w+")

    def runs(msgs):
        text = "\n".join(f"{m.get('reasoning_content') or ''}\n{m.get('content') or ''}" for m in msgs).lower()
        w = np.fromiter((zlib.crc32(x.encode()) for x in word.findall(text)), np.uint64)
        n = max(len(w) - RUN + 1, 0)
        h = np.zeros(n, np.uint64)
        for k in range(RUN):
            h = h * np.uint64(1_000_003) + w[k:k + n]
        return np.unique(h * np.uint64(0x9E3779B97F4A7C15))      # spreads similar values over the whole range

    size = sum(len(m.get("content") or "") + len(m.get("reasoning_content") or "") for ex in examples for m in ex)
    sample = max(1, round(size / 6 / max_runs))                  # about 6 characters per word, spaces included
    keep = np.uint64(2**64 // sample - 1)
    found = [h[h <= keep] for h in map(runs, examples)]
    count = np.array([len(h) for h in found])
    h, who = np.concatenate(found), np.repeat(np.arange(len(examples), dtype=np.int32), count)
    order = np.argsort(h, kind="stable")                         # equal runs side by side, their examples in order
    h, who = h[order], who[order]
    starts = np.flatnonzero(np.r_[True, h[1:] != h[:-1]]) if len(h) else np.zeros(0, int)
    times = np.repeat(np.diff(np.r_[starts, len(h)]), np.diff(np.r_[starts, len(h)]))
    link = np.flatnonzero((h[1:] == h[:-1]) & (times[1:] <= BOILERPLATE))
    pairs, shared = np.unique(np.c_[who[link], who[link + 1]], axis=0, return_counts=True)

    parent = list(range(len(examples)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for (i, j), n in zip(pairs.tolist(), shared.tolist()):
        if n >= max(1, min(PASSAGE / sample, min(count[i], count[j]) / 2)):
            parent[root(j)] = root(i)
    return [root(i) for i in range(len(examples))]


def split_groups(groups: list[int], n_valid: int, n_test: int) -> dict[str, list[int]]:
    """Example numbers for each split, with every group on one side.

    Validation fills first, then test, in the order given, so data without shared texts splits just as it would row
    by row. A group too big for the room that is left goes to training."""
    size, room, side = collections.Counter(groups), {"valid": n_valid, "test": n_test}, {}
    out = {"valid": [], "test": [], "train": []}
    for i, g in enumerate(groups):
        if g not in side:
            side[g] = next((name for name in room if size[g] <= room[name]), "train")
            if side[g] in room:
                room[side[g]] -= size[g]
        out[side[g]].append(i)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", help="your own JSONL or Parquet file (default: Dolly-15k sample)")
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "sft_1k"))
    ap.add_argument("-n", "--num-examples", type=int, default=1000, help="how many examples to keep (0: all)")
    ap.add_argument("--valid-frac", type=float, default=0.05)
    ap.add_argument("--test-frac", type=float, default=0.05)
    ap.add_argument("--max-tokens", type=int, default=1024, help="drop examples longer than this")
    ap.add_argument("--trim-context", action="store_true",
                    help="shorten an over-long `input` (keep its first paragraph and its end) instead of dropping")
    ap.add_argument("--only", action="append", metavar="FIELD=V1,V2", help="keep rows whose FIELD is one of these")
    ap.add_argument("--exclude", action="append", metavar="FIELD=V1,V2", help="drop rows whose FIELD is one of these")
    ap.add_argument("--tokenizer", default=os.path.join(ROOT, "models", "Muse-Glimmer-1.5-30B-MLX-4bit"))
    ap.add_argument("--effort", default="low", help="reasoning_effort used to render the template")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    limit = a.num_examples or float("inf")

    kinds = {}
    if a.input:
        raw = load_rows(a.input)
        only, exclude = field_filter(a.only), field_filter(a.exclude)
        rows = [r for r in raw if all(str(r.get(k)) in v for k, v in only.items())
                and not any(str(r.get(k)) in v for k, v in exclude.items())]
        examples = []
        for r in rows:
            ex = to_example(r)
            if ex:
                examples.append(ex)
                kinds[id(ex)] = str(r.get("type", "all"))
        n_reasoning = sum(1 for ex in examples if ex.get("reasoning") or any(
            m.get("reasoning_content") for m in ex.get("messages", [])))
        print(f"read {len(raw)} rows from {a.input}; {len(rows)} after filters; {len(examples)} usable, "
              f"{n_reasoning} with reasoning")
        if leftovers:
            print(f"{leftovers['cleaned']} answers had another plan in the middle, which was cut out; "
                  f"{leftovers['unusable']} with <think> tags that don't pair up were left out")
        pool = examples
    else:
        items = load_dolly(os.path.join(ROOT, "data", "raw"))
        print(f"Dolly-15k: {len(items)} usable examples")
        pool = [{"messages": rec["messages"]} for rec in stratified_sample(items, len(items), a.seed)]

    tok = None
    if os.path.isdir(a.tokenizer):
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tokenizer)

    def n_tokens(msgs):
        if tok is None:
            return sum(len(m["content"]) + len(m.get("reasoning_content", "")) for m in msgs) // 3  # rough fallback
        return len(tok.apply_chat_template(msgs, tokenize=True, return_dict=False, reasoning_effort=a.effort))

    def trimmed(ex, overflow):
        """Cut paragraphs from the middle of `body` until the example is `overflow` tokens shorter; None if it can't."""
        paras = ex["body"].split("\n\n")
        head = paras[0] if len(paras) > 2 and len(paras[0]) <= 800 else ""
        rest = paras[1:] if head else paras
        for _ in range(3):
            removed, i = 0, 0
            while i < len(rest) - 1 and removed < overflow + 24:
                removed += len(tok(rest[i] + "\n\n", add_special_tokens=False)["input_ids"])
                i += 1
            if removed < overflow:
                return None
            body = (head + "\n\n" if head else "") + "[…]\n\n" + "\n\n".join(rest[i:])
            msgs = messages_of(ex, body)
            n = n_tokens(msgs)
            if n <= a.max_tokens:
                return msgs, n
            overflow += n - a.max_tokens          # tokens merge differently at the cut: try once more
        return None

    stats = collections.defaultdict(collections.Counter)
    kept, lengths = [], []
    for ex in pool:
        if len(kept) >= limit:
            break
        group = kinds.get(id(ex), "all")
        msgs = messages_of(ex)
        n = n_tokens(msgs)
        if n > a.max_tokens and a.trim_context and tok is not None and len(ex.get("body") or "") >= 2000:
            cut = trimmed(ex, n - a.max_tokens)
            if cut:
                msgs, n = cut
                stats[group]["trimmed"] += 1
        if n > a.max_tokens:
            stats[group]["dropped"] += 1
            continue
        stats[group]["kept"] += 1
        kept.append({"messages": msgs})
        lengths.append(n)
    random.Random(a.seed).shuffle(kept)   # so a file sorted by topic still splits evenly

    n_valid = max(1, int(len(kept) * a.valid_frac))
    n_test = max(1, int(len(kept) * a.test_frac))
    groups = text_groups([r["messages"] for r in kept])
    parts = split_groups(groups, n_valid, n_test)
    if not all(parts.values()):
        print("Almost all of these examples share text with each other, so they are split row by row: expect the "
              "validation loss to look better than the model is.")
        parts = split_groups(list(range(len(kept))), n_valid, n_test)
    splits = {name: [kept[i] for i in rows] for name, rows in parts.items()}
    os.makedirs(a.out, exist_ok=True)
    for name, recs in splits.items():
        with open(os.path.join(a.out, f"{name}.jsonl"), "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    lengths.sort()
    dropped = sum(s["dropped"] for s in stats.values())
    print(f"wrote {a.out}: train={len(splits['train'])} valid={len(splits['valid'])} test={len(splits['test'])} "
          f"(dropped {dropped} longer than {a.max_tokens} tokens)")
    several = [n for n in collections.Counter(groups).values() if n > 1]
    if several:
        print(f"{sum(several)} examples share a passage with another one: {len(several)} groups, the largest of "
              f"{max(several)}, each kept on one side of the split")
    if len(stats) > 1:
        for g, s in sorted(stats.items(), key=lambda kv: -sum(kv[1].values())):
            print(f"  {g:14} kept {s['kept']:5} (of which trimmed {s['trimmed']:4})  dropped {s['dropped']:4}")
    if lengths:
        print(f"tokens/example: median {lengths[len(lengths) // 2]}, p95 {lengths[int(len(lengths) * .95)]}, "
              f"max {lengths[-1]}, total {sum(lengths):,}")


if __name__ == "__main__":
    sys.exit(main())
