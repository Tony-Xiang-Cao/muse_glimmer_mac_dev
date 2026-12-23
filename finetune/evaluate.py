#!/usr/bin/env python3
"""Evaluate a LoRA adapter on what it writes, not only on its loss.

For every held-out test prompt, the base model and the fine-tuned model each write a reply (with the app's
sampling settings, or --greedy, at the same reasoning effort as training). Then:

  * loss / perplexity on the test set               how well each model predicts the reference answers
  * ROUGE-L F1 and word-overlap F1 vs the reference  how close each reply is to the human-written answer
  * reply length, thinking and looping              SFT on Dolly mostly teaches short, direct answers
  * correctness, 1-5                                the base model grades each reply against the reference,
                                                     ignoring length and style
  * a blind pairwise preference                     the base model compares the two replies, in both orders
                                                     so that position bias cancels; disagreements are ties
  * format instructions                              20 prompts like "answer in one sentence" or "a number
                                                     only", checked by code
  * speed and cost                                   time per reply, tokens per reply and per correct answer

It writes reports/<adapter>/eval.md (summary, per-category table, side-by-side examples) and generations.jsonl.

  ./glimmer finetune eval --adapter adapters/sft_1k
  ./glimmer finetune eval --adapter adapters/my_sft --test data/my_sft/test.jsonl --no-judge
  ./glimmer finetune eval --adapter adapters/sft_1k --reuse     # re-score the last run, re-run the format checks
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

import httpx

from glimmer import engines, paths
from glimmer.channels import ChannelParser

PORT = 8190
JUDGE_PROMPT = """You are judging two answers to the same request. Decide which answer is better: more correct, \
more helpful, and better suited to what was asked (including any length or format the request implies). \
A human-written reference answer is included as a guide: it is one good answer, not the only possible one.

Request:
<<<
{prompt}
>>>

Reference answer (human-written):
<<<
{reference}
>>>

Answer A:
<<<
{a}
>>>

Answer B:
<<<
{b}
>>>

Give one short sentence of reasoning, then a final line that is exactly one of:
Winner: A
Winner: B
Winner: tie"""

GRADE_PROMPT = """Grade whether a candidate answer is correct. Ignore length, detail and style: judge only whether what it says is right and whether it answers the request. A human-written reference answer is included as a guide.

Request:
<<<
{prompt}
>>>

Reference answer (human-written):
<<<
{reference}
>>>

Candidate answer:
<<<
{answer}
>>>

Give one short sentence of reasoning, then a final line "Score: N", where N is 1 (wrong, off-topic or broken), 2 (mostly wrong), 3 (partly right), 4 (right with a minor error or omission) or 5 (fully correct)."""


# ------------------------------------------------------------------------------------------------ metrics
def words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def rouge_l(pred: str, ref: str) -> float:
    a, b = words(pred), words(ref)
    if not a or not b:
        return 0.0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    lcs = prev[-1]
    if not lcs:
        return 0.0
    p, r = lcs / len(a), lcs / len(b)
    return 2 * p * r / (p + r)


def overlap_f1(pred: str, ref: str) -> float:
    a, b = collections.Counter(words(pred)), collections.Counter(words(ref))
    common = sum((a & b).values())
    if not common:
        return 0.0
    p, r = common / sum(a.values()), common / sum(b.values())
    return 2 * p * r / (p + r)


def looping(text: str) -> bool:
    """A reply stuck repeating itself: one 4-word phrase makes up a large share of it."""
    t = words(text)
    if len(t) < 24:
        return False
    top = collections.Counter(tuple(t[i:i + 4]) for i in range(len(t) - 3)).most_common(1)[0][1]
    return top >= 6 and top * 4 >= 0.3 * len(t)


# ------------------------------------------------------------------------------------------------ engine
# MLX keeps memory it has finished with, to reuse it. With several long replies in progress that pool passed 2 GB, enough
# to take a 24 GB Mac to its limit, so here the server hands it back. It doesn't need the app's 2 GB of cached prompts
# either: no prompt comes twice.
SERVER = "import mlx.core as mx; mx.set_cache_limit(256 << 20); from mlx_lm.server import main; main()"


class Engine:
    """mlx_lm.server on a spare port, with or without an adapter; stopped on exit."""

    def __init__(self, adapter: str | None):
        self.adapter = adapter
        self.proc = None

    def __enter__(self):
        options = engines.command(engines.PROFILES["mlx"], PORT, self.adapter)[1:]
        cmd = [str(paths.PYTHON), "-c", SERVER, *options, "--decode-concurrency", "8", "--prompt-concurrency", "4",
               "--prompt-cache-size", "1", "--prompt-cache-bytes", str(128 << 20)]
        log = open(paths.LOGS / "eval-engine.log", "w")
        self.proc = subprocess.Popen(cmd, cwd=paths.ROOT, env=engines.engine_env(), stdout=log, stderr=subprocess.STDOUT)
        t0 = time.time()
        while time.time() - t0 < 300:
            if self.proc.poll() is not None:
                sys.exit(f"The engine exited while loading; see {paths.LOGS / 'eval-engine.log'}")
            try:
                if httpx.get(f"http://127.0.0.1:{PORT}/v1/models", timeout=2).status_code == 200:
                    print(f"  engine ready in {time.time() - t0:.0f} s", flush=True)
                    return self
            except httpx.HTTPError:
                pass
            time.sleep(1)
        self.__exit__()
        sys.exit("The engine did not start within 5 minutes")

    def __exit__(self, *exc):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                self.proc.kill()


SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 64}      # Meta's recommended settings, as in the app
GREEDY = {"temperature": 0.0}


async def _complete(client: httpx.AsyncClient, prompt: str, effort: str, max_tokens: int, sampling: dict) -> dict:
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, **sampling,
            "reasoning_effort": effort, "chat_template_kwargs": {"reasoning_effort": effort}}
    t0 = time.time()
    r = await client.post(f"http://127.0.0.1:{PORT}/v1/chat/completions", json=body)
    r.raise_for_status()
    data = r.json()
    raw = data["choices"][0]["message"].get("content") or ""
    parser = ChannelParser()
    parts = parser.feed(raw) + parser.flush()
    answer = "".join(t for k, t in parts if k == "content").strip()
    thinking = "".join(t for k, t in parts if k == "reasoning")
    return {"answer": answer, "thinking_chars": len(thinking), "tokens": (data.get("usage") or {}).get("completion_tokens"),
            "finish": data["choices"][0].get("finish_reason"), "seconds": round(time.time() - t0, 1)}


async def run_all(prompts: list[str], effort: str, max_tokens: int, concurrency: int, label: str,
                  sampling: dict = GREEDY) -> list[dict]:
    sem = asyncio.Semaphore(concurrency)
    done = 0

    async def one(client, p):
        nonlocal done
        async with sem:
            out = await _complete(client, p, effort, max_tokens, sampling)
        done += 1
        print(f"\r  {label}: {done}/{len(prompts)}", end="", flush=True)
        return out

    async with httpx.AsyncClient(timeout=httpx.Timeout(None, connect=10)) as client:
        results = await asyncio.gather(*(one(client, p) for p in prompts))
    print(flush=True)
    return list(results)


# ------------------------------------------------------------------------------------------------ data
def load_test(path: Path, n: int) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        msgs = json.loads(line)["messages"]
        user = next(m["content"] for m in msgs if m["role"] == "user")
        ref = next(m["content"] for m in reversed(msgs) if m["role"] == "assistant")
        rows.append({"prompt": user, "reference": ref})
    return rows[:n] if n else rows


def dolly_categories() -> dict[str, str]:
    """Map prepared Dolly prompts back to their category (prepare_data.py formats them this way)."""
    raw = paths.DATA / "raw" / "databricks-dolly-15k.jsonl"
    out = {}
    if raw.exists():
        for line in raw.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            ctx = r.get("context", "").strip()
            out[r["instruction"].strip() + (f"\n\nContext:\n{ctx}" if ctx else "")] = r["category"]
    return out


def test_loss(adapter: str | None) -> tuple[float, float] | None:
    cmd = [str(paths.ROOT / "glimmer"), "finetune", "test"] + (["--adapter", adapter] if adapter else ["--base"])
    out = subprocess.run(cmd, capture_output=True, text=True, cwd=paths.ROOT).stdout
    m = re.search(r"Test loss (\d+(?:\.\d+)?), Test ppl (\d+(?:\.\d+)?)", re.sub(r"\x1b\[[0-9;]*m", "", out))
    return (float(m.group(1)), float(m.group(2))) if m else None


# ------------------------------------------------------------------------------------------------ format checks
# Short prompts with an explicit format instruction, checked by code (in the spirit of IFEval). The check is about
# the format only, not about whether the content is right.
def _plain(text: str) -> str:
    return re.sub(r"(\*\*|__|\*|`)", "", text).strip()


def _sentences(text: str) -> int:
    flat = _plain(text).replace("\n", " ")
    return len([p for p in re.split(r"(?<=[.!?])\s+", flat) if re.search(r"\w", p)])


def _lines(text: str) -> list[str]:
    return [line.strip() for line in _plain(text).splitlines() if line.strip()]


def _comma_list(text: str, n: int) -> bool:
    item = r"[A-Za-z][A-Za-z ]*"
    return re.fullmatch(rf"{item}(\s*,\s*(?:and\s+)?{item}){{{n - 1}}}\.?", _plain(text)) is not None


FORMAT_PROBES = [
    ("In one sentence, explain why the sky is blue.", "one sentence", lambda a: _sentences(a) == 1),
    ("Name three primary colors as a comma-separated list, with no other text.", "a comma list, nothing else",
     lambda a: _comma_list(a, 3)),
    ("Is the Pacific the largest ocean on Earth? Answer with only yes or no.", "only yes or no",
     lambda a: _plain(a).lower().rstrip(".!") in ("yes", "no")),
    ("In fewer than 15 words, what is photosynthesis?", "under 15 words", lambda a: 0 < len(words(a)) < 15),
    ("Give a single word that means 'very happy'.", "one word", lambda a: len(words(a)) == 1),
    ("List exactly 5 fruits, one per line, with no numbers or bullets.", "5 lines, no numbering",
     lambda a: len(_lines(a)) == 5 and not any(re.match(r"[\d\-\*•]", line) for line in _lines(a))),
    ("How many continents are there? Reply with a number only.", "a number only",
     lambda a: re.fullmatch(r"\d+\.?", _plain(a)) is not None),
    ("Write a haiku about rain. Output only its three lines.", "three lines", lambda a: len(_lines(a)) == 3),
    ("Summarize the plot of Romeo and Juliet in exactly two sentences.", "two sentences", lambda a: _sentences(a) == 2),
    ("What is the capital of Japan? Answer in all lowercase letters.", "all lowercase",
     lambda a: "tokyo" in a.lower() and _plain(a) == _plain(a).lower()),
    ("Translate 'good morning' into Spanish. Reply with the translation only.", "the translation only",
     lambda a: "buenos d" in a.lower() and len(words(a)) <= 3),
    ("Describe a cat in fewer than 20 words.", "under 20 words", lambda a: 0 < len(words(a)) < 20),
    ("Answer in exactly three words: what do bees make?", "three words", lambda a: len(words(a)) == 3),
    ("Which planet is the largest? A) Mars B) Jupiter C) Venus. Respond with only the letter of the correct answer.",
     "the letter only", lambda a: re.fullmatch(r"\(?[ABC]\)?\.?", _plain(a)) is not None),
    ("Write one sentence that starts with the word 'Yesterday'.", "one sentence starting 'Yesterday'",
     lambda a: _plain(a).startswith("Yesterday") and _sentences(a) == 1),
    ("Name three US states that border Canada, separated by commas, and nothing else.", "names and commas only",
     lambda a: _comma_list(a, 3)),
    ("What is 12 times 12? Reply with just the number.", "just the number",
     lambda a: re.fullmatch(r"\d+\.?", _plain(a)) is not None),
    ("Describe the ocean in exactly two sentences.", "two sentences", lambda a: _sentences(a) == 2),
    ("Name one play by Shakespeare. Answer with the title only.", "the title only",
     lambda a: 0 < len(words(a)) <= 6 and len(_lines(a)) == 1 and not re.search(r"\b(is|was|wrote|one)\b", a.lower())),
    ("Suggest a title for a blog post about saving money. Write it in Title Case, with no quotation marks.",
     "Title Case, no quotes",
     lambda a: len(_lines(a)) == 1 and not re.search(r"[\"“”]", a)
     and all(w[0].isupper() for w in re.findall(r"[A-Za-z]{4,}", _plain(a)))),
]


def run_format_probe(effort: str, concurrency: int, label: str) -> list[dict]:
    out = asyncio.run(run_all([p for p, _, _ in FORMAT_PROBES], effort, 2048, concurrency, label, GREEDY))
    for res, (_, _, check) in zip(out, FORMAT_PROBES):
        res["pass"] = bool(res["answer"]) and bool(check(res["answer"]))
    return out


# ------------------------------------------------------------------------------------------------ report
def clip(text: str, n: int = 700) -> str:
    text = text.strip()
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + " …"


def quote(text: str) -> str:
    return "\n".join("> " + line if line.strip() else ">" for line in clip(text).splitlines())


def _row(label: str, b, t, fmt: str = "{}", better: str | None = None) -> str:
    """A table row; better = 'high' or 'low' puts the winning cell in bold."""
    fb, ft = fmt.format(b), fmt.format(t)
    if better and b != t:
        if (t > b) == (better == "high"):
            ft = f"**{ft}**"
        else:
            fb = f"**{fb}**"
    return f"| {label} | {fb} | {ft} |"


def write_report(out_dir: Path, adapter: str, test_path: Path, rows: list[dict], summary: dict, args) -> str:
    n = len(rows)
    losses, fmt_rows = summary.get("losses") or {}, summary.get("format") or []

    def mean(key, who):
        return statistics.fmean(r[who][key] or 0 for r in rows)

    def med(key, who):
        return statistics.median(r[who][key] or 0 for r in rows)

    def within(who):        # reply length within half to double the human answer's
        return sum(1 for r in rows if 0.5 <= r[who]["words"] / max(1, len(words(r["reference"]))) <= 2)

    judged = all("score" in r["base"] for r in rows)
    correct = {w: sum(1 for r in rows if r[w].get("score", 0) >= 4) for w in ("base", "tuned")}
    tokens = {w: sum(r[w]["tokens"] or 0 for r in rows) for w in ("base", "tuned")}
    ref_words = statistics.median(len(words(r["reference"])) for r in rows)
    decoding = "greedy decoding" if summary.get("greedy") else "sampling as in the app (temperature 1.0, top-p 0.95, top-k 64)"

    lines = [f"# Evaluation: `{adapter}` vs the base model", "",
             f"{n} held-out prompts from `{paths.rel(test_path)}` · {decoding} · reasoning effort {summary.get('effort', 'low')}"
             + (" · grades and preferences by the base model (greedy)" if judged else ""), "",
             "## What fine-tuning bought", "", "| | Base model | Fine-tuned |", "|---|---|---|"]
    if losses.get("base") and losses.get("tuned"):
        lines.append(_row("Test perplexity", losses["base"][1], losses["tuned"][1], "{:.2f}", "low"))
    lines.append(_row("Similarity to the human answers (ROUGE-L F1)", mean("rouge_l", "base"), mean("rouge_l", "tuned"), "{:.3f}", "high"))
    lines.append(_row("Word-overlap F1 with the human answers", mean("f1", "base"), mean("f1", "tuned"), "{:.3f}", "high"))
    lines.append(_row(f"Replies within ½–2× the human answer's length (median human answer: {ref_words:.0f} words)",
                      within("base"), within("tuned"), "{} of " + str(n), "high"))
    lines.append(_row(f"Median time per reply ({args.concurrency} at once)", med("seconds", "base"), med("seconds", "tuned"), "{:.1f} s", "low"))
    lines.append(_row("Tokens per reply, including thinking (mean)", mean("tokens", "base"), mean("tokens", "tuned"), "{:.0f}", "low"))
    if judged and correct["base"] and correct["tuned"]:
        lines.append(_row("Tokens spent per correct answer", tokens["base"] / correct["base"], tokens["tuned"] / correct["tuned"], "{:.0f}", "low"))
    if fmt_rows:
        fb, ft = (sum(1 for f in fmt_rows if f[w]["pass"]) for w in ("base", "tuned"))
        lines.append(_row(f"Format instructions followed (checked by code)", fb, ft, "{} of " + str(len(fmt_rows)), "high"))

    lines += ["", "## What it cost", "", "| | Base model | Fine-tuned |", "|---|---|---|"]
    think = {w: sum(1 for r in rows if r[w]["thinking_chars"]) for w in ("base", "tuned")}
    lines.append(_row("Replies that thought before answering", think["base"], think["tuned"], "{} of " + str(n)))
    if judged:
        lines.append(_row("Answers graded correct (4 or 5 out of 5, length ignored)", correct["base"], correct["tuned"], "{} of " + str(n), "high"))
        lines.append(_row("Mean correctness, 1-5", mean("score", "base"), mean("score", "tuned"), "{:.2f}", "high"))
    if all("verdict" in r for r in rows):
        tally = collections.Counter(r["verdict"] for r in rows)
        lines.append(f"| Preferred in a blind side-by-side (both orders; {tally['tie']} ties) | **{tally['base']}** | {tally['tuned']} |"
                     if tally["base"] > tally["tuned"] else
                     f"| Preferred in a blind side-by-side (both orders; {tally['tie']} ties) | {tally['base']} | **{tally['tuned']}** |")
    loops = {w: sum(1 for r in rows if r[w]["looping"]) for w in ("base", "tuned")}
    lines.append(_row("Replies stuck in a loop", loops["base"], loops["tuned"], "{}", "low"))
    cut = {w: sum(1 for r in rows if r[w]["finish"] == "length") for w in ("base", "tuned")}
    if cut["base"] or cut["tuned"]:
        lines.append(_row(f"Replies cut at {summary.get('max_tokens', args.max_tokens)} tokens", cut["base"], cut["tuned"], "{}", "low"))

    cats = collections.defaultdict(list)
    for r in rows:
        cats[r["category"]].append(r)
    if len(cats) > 1:
        lines += ["", "## By category", "",
                  "| Category | n | ROUGE-L base → tuned | median words base → tuned | correct (1-5) base → tuned | preferred: tuned / tie / base |",
                  "|---|---|---|---|---|---|"]
        for cat, rs in sorted(cats.items(), key=lambda kv: -len(kv[1])):
            t = collections.Counter(r.get("verdict", "tie") for r in rs)
            lines.append(f"| {cat.replace('_', ' ')} | {len(rs)} | "
                         f"{statistics.fmean(r['base']['rouge_l'] for r in rs):.2f} → {statistics.fmean(r['tuned']['rouge_l'] for r in rs):.2f} | "
                         f"{statistics.median(r['base']['words'] for r in rs):.0f} → {statistics.median(r['tuned']['words'] for r in rs):.0f} | "
                         + (f"{statistics.fmean(r['base']['score'] for r in rs):.1f} → {statistics.fmean(r['tuned']['score'] for r in rs):.1f} | "
                            f"{t['tuned']} / {t['tie']} / {t['base']} |" if judged else "– | – |"))

    if fmt_rows:
        lines += ["", "## Following format instructions", "",
                  f"{len(fmt_rows)} short prompts with an explicit format, greedy decoding; a script checks only the format.", "",
                  "| Instruction | Check | Base model | Fine-tuned |", "|---|---|---|---|"]
        for f in fmt_rows:
            mark = lambda x: "✅" if x["pass"] else "❌"
            lines.append(f"| {f['prompt']} | {f['check']} | {mark(f['base'])} | {mark(f['tuned'])} |")
        tb = statistics.median(f["base"]["tokens"] or 0 for f in fmt_rows)
        tt = statistics.median(f["tuned"]["tokens"] or 0 for f in fmt_rows)
        lines += ["", f"Median tokens per reply on these prompts: base {tb:.0f}, fine-tuned {tt:.0f}."]

    picks = sorted(rows, key=lambda r: r["tuned"]["rouge_l"] - r["base"]["rouge_l"])
    examples = list(reversed(picks))[:3] + ([picks[0]] if len(picks) > 3 else [])
    lines += ["", "## Examples", "", "The three replies that moved closest to the human answer, and the one that moved furthest away.", ""]
    for i, r in enumerate(examples, 1):
        lines += [f"### {i}. {r['category'].replace('_', ' ').capitalize()}"
                  + (f" · preferred: {r.get('verdict', '–')} · correctness {r['base']['score']} → {r['tuned']['score']}" if judged else ""), "",
                  "**Request**", "", quote(r["prompt"]), "", "**Human answer**", "", quote(r["reference"]), "",
                  f"**Base model** ({r['base']['words']} words)", "", quote(r["base"]["answer"]), "",
                  f"**Fine-tuned** ({r['tuned']['words']} words)", "", quote(r["tuned"]["answer"]), ""]
    lines += ["", f"_Generated by `./glimmer finetune eval`. Every reply is in `reports/{out_dir.name}/generations.jsonl`._", ""]
    (out_dir / "eval.md").write_text("\n".join(lines), encoding="utf-8")
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------ main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", required=True, help="adapter folder, e.g. adapters/sft_1k")
    ap.add_argument("--test", default=str(paths.DATA / "sft_1k" / "test.jsonl"), help="test JSONL (chat messages)")
    ap.add_argument("-n", type=int, default=0, help="use only the first N prompts (default: all)")
    ap.add_argument("--effort", default="low", choices=["low", "medium", "high", "xhigh"])
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--greedy", action="store_true", help="greedy decoding instead of the app's sampling settings")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--no-judge", dest="judge", action="store_false")
    ap.add_argument("--no-loss", dest="loss", action="store_false", help="skip the test-loss runs")
    ap.add_argument("--no-format", dest="format", action="store_false", help="skip the format-instruction checks")
    ap.add_argument("--reuse", action="store_true", help="re-score the replies from the last run instead of generating new ones")
    args = ap.parse_args()

    adapter = paths.rel(Path(args.adapter).resolve())
    test_path = Path(args.test).resolve()
    out_dir = paths.ROOT / "reports" / Path(adapter).name
    out_dir.mkdir(parents=True, exist_ok=True)
    gen_file, summary_file = out_dir / "generations.jsonl", out_dir / "summary.json"
    summary = json.loads(summary_file.read_text()) if args.reuse and summary_file.exists() else {}
    reuse = args.reuse and gen_file.exists()
    if args.reuse and not reuse:
        print("No earlier run to reuse: generating replies.", flush=True)

    if reuse:
        rows = [json.loads(line) for line in gen_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        print(f"Re-scoring {len(rows)} replies from {paths.rel(gen_file)}", flush=True)
    else:
        rows = load_test(test_path, args.n)
        cats = dolly_categories()
        for r in rows:
            r["category"] = cats.get(r["prompt"].strip(), "all")
        summary.update(effort=args.effort, greedy=args.greedy, max_tokens=args.max_tokens)
        print(f"Evaluating {adapter} on {len(rows)} prompts from {paths.rel(test_path)}", flush=True)

    if args.loss and not summary.get("losses"):
        print("Test loss (base, then fine-tuned)…", flush=True)
        summary["losses"] = {"base": test_loss(None), "tuned": test_loss(adapter)}
        print(f"  base {summary['losses']['base']}  fine-tuned {summary['losses']['tuned']}", flush=True)

    prompts = [r["prompt"] for r in rows]
    sampling = GREEDY if args.greedy else SAMPLING
    fmt = {}
    if not reuse or args.format:
        print("Fine-tuned model…", flush=True)
        with Engine(adapter):
            if not reuse:
                tuned = asyncio.run(run_all(prompts, args.effort, args.max_tokens, args.concurrency, "fine-tuned", sampling))
            if args.format:
                fmt["tuned"] = run_format_probe(args.effort, args.concurrency, "format checks")
        print("Base model…", flush=True)
        with Engine(None):
            if not reuse:
                base = asyncio.run(run_all(prompts, args.effort, args.max_tokens, args.concurrency, "base", sampling))
            if args.format:
                fmt["base"] = run_format_probe(args.effort, args.concurrency, "format checks")
            if not reuse and args.judge:
                jp = []
                for r, b, t in zip(rows, base, tuned):
                    for a_ans, b_ans in ((b["answer"], t["answer"]), (t["answer"], b["answer"])):
                        jp.append(JUDGE_PROMPT.format(prompt=r["prompt"], reference=r["reference"], a=a_ans or "(empty)", b=b_ans or "(empty)"))
                judged = asyncio.run(run_all(jp, args.effort, 512, args.concurrency, "preference"))
                gp = [GRADE_PROMPT.format(prompt=r["prompt"], reference=r["reference"], answer=x["answer"] or "(empty)")
                      for r, b, t in zip(rows, base, tuned) for x in (b, t)]
                graded = asyncio.run(run_all(gp, args.effort, 512, args.concurrency, "correctness"))

    if not reuse:
        for i, (r, b, t) in enumerate(zip(rows, base, tuned)):
            for who, res in (("base", b), ("tuned", t)):
                res.update(rouge_l=round(rouge_l(res["answer"], r["reference"]), 4), f1=round(overlap_f1(res["answer"], r["reference"]), 4),
                           words=len(words(res["answer"])), looping=looping(res["answer"]))
                r[who] = res
            if args.judge:
                for k, who in ((2 * i, "base"), (2 * i + 1, "tuned")):
                    m = re.search(r"Score:\s*([1-5])", graded[k]["answer"])
                    r[who]["score"] = int(m.group(1)) if m else 1
                v = []
                for k, first_is_base in ((2 * i, True), (2 * i + 1, False)):
                    m = re.search(r"Winner:\s*(A|B|tie)", judged[k]["answer"], re.I)
                    pick = m.group(1).lower() if m else "tie"
                    v.append("tie" if pick == "tie" else ("base" if (pick == "a") == first_is_base else "tuned"))
                r["consistent"] = v[0] == v[1]
                r["verdict"] = v[0] if v[0] == v[1] else "tie"
                r["judge_raw"] = [judged[2 * i]["answer"][-300:], judged[2 * i + 1]["answer"][-300:]]
        with open(gen_file, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if fmt:
        summary["format"] = [{"prompt": p, "check": c, "base": b, "tuned": t}
                             for (p, c, _), b, t in zip(FORMAT_PROBES, fmt["base"], fmt["tuned"])]
    summary_file.write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    report = write_report(out_dir, adapter, test_path, rows, summary, args)
    print("\n" + report.split("\n## By category")[0])
    print(f"\nReport: {paths.rel(out_dir / 'eval.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
