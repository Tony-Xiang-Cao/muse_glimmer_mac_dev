#!/usr/bin/env python3
"""Did fine-tuning hurt the model at code and STEM? Ask both models the same questions and check the answers by code.

34 programming problems (31 in Python, 3 in SQL) are graded by running the reply against tests, and 59 math, physics,
chemistry, biology and computing questions by their final answer (see skills_questions.py). Both models use the app's
settings: temperature 1.0, top-p 0.95, top-k 64, low reasoning effort. Model-written programs run in a macOS sandbox
with no network and no access to your files (see grading.py).

  .venv/bin/python finetune/study/skills.py --adapter adapters/novelist_cot
  .venv/bin/python finetune/study/skills.py --adapter adapters/novelist_cot --repeat 3   # steadier numbers
  .venv/bin/python finetune/study/skills.py --adapter adapters/novelist_cot --reuse      # grade the last run again

One pass over both models takes about 25 minutes on an M5 Pro. Replies are saved in reports/<adapter>/skills.jsonl.
"""
import argparse
import asyncio
import collections
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "finetune"), str(Path(__file__).parent)]

import evaluate  # noqa: E402
from grading import grade_answer, grade_code, right_under_another_name  # noqa: E402
from skills_questions import ANSWER, CODE, STEM  # noqa: E402

QUESTIONS = ([{"subject": "code", "id": name, "prompt": text, "key": tests} for name, text, tests in CODE]
             + [{"subject": subject, "id": f"{subject}-{k}", "prompt": text + ANSWER, "key": answer}
                for k, (subject, text, answer) in enumerate(STEM)])
MODELS = ("original", "fine-tuned")


def grade(question: dict, reply: dict) -> dict:
    if question["subject"] == "code":
        right, note = grade_code(reply["answer"], question["key"])
        renamed = not right and right_under_another_name(reply["answer"], note, question["key"])
        return {"right": right, "note": "" if right else note, "renamed": renamed}
    right, note = grade_answer(reply["answer"], question["key"])
    return {"right": right, "note": note, "renamed": False}


def report(rows: list[dict]) -> None:
    by_model = {m: [r for r in rows if r["model"] == m] for m in MODELS}
    subjects = list(dict.fromkeys(r["subject"] for r in rows))
    print(f"\n{'':32}" + "".join(f"{m:>12}" for m in MODELS))

    def line(label, value):
        print(f"{label:32}" + "".join(f"{value(by_model[m]):>12}" for m in MODELS))

    for s in subjects:
        line(f"{s}: right", lambda rs, s=s: f"{sum(r['right'] for r in rs if r['subject'] == s)}/"
                                            f"{sum(r['subject'] == s for r in rs)}")
    line("right code, wrong function name", lambda rs: sum(r["renamed"] for r in rs))
    line("ran out of tokens", lambda rs: sum(r["finish"] == "length" for r in rs))
    line("thought before answering", lambda rs: f"{sum(r['thinking_chars'] > 0 for r in rs)}/{len(rs)}")
    line("stuck in a loop", lambda rs: sum(evaluate.looping(r["answer"]) for r in rs))
    for name, of in (("code", ["code"]), ("STEM", [s for s in subjects if s != "code"])):
        if set(of) & set(subjects):
            line(f"tokens per reply, {name}", lambda rs, of=of: _mean(r["tokens"] for r in rs if r["subject"] in of))

    score = {m: collections.Counter() for m in MODELS}
    for r in rows:
        score[r["model"]][r["id"]] += r["right"]
    for q in QUESTIONS:
        o, t = (score[m][q["id"]] for m in MODELS)
        if o != t:
            print(f"  {q['id']}: right {o} times (original), {t} times (fine-tuned)")


def _mean(values) -> int:
    values = list(values)
    return round(sum(values) / max(len(values), 1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--repeat", type=int, default=1, help="ask every question this many times")
    ap.add_argument("--max-tokens", type=int, default=3000, help="longest reply, thinking included")
    ap.add_argument("--at-once", type=int, default=5, help="questions in progress at a time; more need more memory")
    ap.add_argument("--reuse", action="store_true", help="grade the replies of the last run again")
    ap.add_argument("-n", type=int, default=0, help="only the first N questions (0: all)")
    a = ap.parse_args()

    out = ROOT / "reports" / Path(a.adapter).name / "skills.jsonl"
    questions = QUESTIONS[:a.n or None]
    if a.reuse:
        if not out.exists():
            sys.exit(f"No saved replies in {out}")
        rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    else:
        rows = []
        asked = [q for _ in range(a.repeat) for q in questions]
        for model, adapter in zip(MODELS, (None, a.adapter)):
            print(f"{model} model: {len(asked)} questions", flush=True)
            with evaluate.Engine(adapter):
                replies = asyncio.run(evaluate.run_all([q["prompt"] for q in asked], "low", a.max_tokens, a.at_once,
                                                       model, evaluate.SAMPLING))
            rows += [{"model": model, "subject": q["subject"], "id": q["id"], **r} for q, r in zip(asked, replies)]
        out.parent.mkdir(parents=True, exist_ok=True)
    by_id = {q["id"]: q for q in QUESTIONS}
    with ThreadPoolExecutor(6) as pool:
        for row, result in zip(rows, pool.map(lambda r: grade(by_id[r["id"]], r), rows)):
            row.update(result)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    report(rows)
    print(f"\nreplies: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
