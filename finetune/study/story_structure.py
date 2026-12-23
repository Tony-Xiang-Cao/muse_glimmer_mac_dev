"""Read the long answers in a data set before training on them: were they written whole, or extended after their ending?

    .venv/bin/python finetune/study/story_structure.py data/novelist_cot/train.jsonl
    .venv/bin/python finetune/study/story_structure.py data/novelist_cot/train.jsonl --outlines 10

It counts answers that carry the marks of a text written in rounds, by the length their request asks for:

  - "The End" or a word count, followed by more text
  - an epilogue, followed by another part
  - a heading such as "(Extended)" or "(Continued)"
  - a leftover <think> or </think>: the plan for the next round

Then it prints the outlines of a few long answers: every heading, with the number of words before it. The marks are only
a hint. They miss texts that were extended without leaving one, so read some answers to their last line as well.
"""
import argparse
import collections
import json
import random
import re

END = re.compile(r"^\W*(?:the end|end|fin|(?:final |total )?word count\b.*|\(?\s*(?:final|total)?\s*\d[\d,]* words\)?.*)\W*$",
                 re.I | re.M)
HEADING = re.compile(r"^\s*(?:\*\*|#+)\s*(.+?)\s*(?:\*\*)?\s*$", re.M)
EPILOGUE = re.compile(r"\bepilogue\b", re.I)
EXTENDED = re.compile(r"\b(?:extended|continued|expanded|extension|continuation|additional)\b", re.I)
ASKED = re.compile(r"\b(\d[\d,]*)(?:\s*[-–]\s*(\d[\d,]*))?\s*words\b", re.I)
PLAN = "\0"                                   # stands for a leftover plan that was cut out


def words(text):
    return len(re.findall(r"\w+", text))


def without_plans(answer):
    return re.sub(r"<think>.*?(</think>|$)", f"\n\n{PLAN}\n\n", answer, flags=re.S).replace("</think>", PLAN)


def marks(answer):
    """The marks of an extended text in this answer, each with the number of words before it."""
    text, found = without_plans(answer), {}
    headings = [(m.start(), m.end(), m[1]) for m in HEADING.finditer(text)]
    if PLAN in text:
        found["a leftover plan"] = text.index(PLAN)
    ends = [m.start() for m in END.finditer(text) if words(text[m.end():]) > 100]
    if ends:
        found["the end, then more"] = ends[0]
    more = [start for _, end, title in headings if EPILOGUE.search(title)
            for start, _, other in headings if start > end and not EPILOGUE.search(other) and words(text[start:]) > 60]
    if more:
        found["an epilogue, then more"] = min(more)
    extended = [start for start, _, title in headings if start > 200 and EXTENDED.search(title)]
    if extended:
        found["“(Extended)” or similar"] = extended[0]
    return {name: words(text[:at]) for name, at in found.items()}


def length_asked(request):
    """The first length the request names, such as "2,500" or "1,400–1,500"."""
    m = ASKED.search(request)
    return "–".join(f"{int(n.replace(',', '')):,}" for n in m.groups() if n) if m else "not given"


def load(path):
    """The answers of a prepared .jsonl file, by the length their request asks for."""
    answers = collections.defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for line in f:
            messages = json.loads(line)["messages"]
            answers[length_asked(messages[0]["content"])].append(messages[-1]["content"])
    return answers


def summary(answers):
    """How many of these answers have a mark, the median number of words before the first one, and the marks' counts."""
    found = [m for m in map(marks, answers) if m]
    first = sorted(min(m.values()) for m in found)
    return len(found), first[len(first) // 2] if first else None, collections.Counter(name for m in found for name in m)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", help='a prepared .jsonl file, one {"messages": [...]} per line')
    parser.add_argument("--outlines", type=int, default=5, help="how many outlines of long answers to print (default 5)")
    parser.add_argument("--seed", type=int, default=0, help="which ones")
    args = parser.parse_args()

    by_length = load(args.data)
    print(f"{'words asked for':>15}  {'answers':>7}  {'extended':>8}  first mark after")
    for length, answers in sorted(by_length.items(), key=lambda item: -len(item[1]))[:6]:
        n, first, names = summary(answers)
        detail = f"{first:,} words ({', '.join(f'{name}: {k}' for name, k in names.most_common())})" if n else ""
        print(f"{length:>15}  {len(answers):7,}  {n / len(answers):8.0%}  {detail}")

    everything = sorted((a for answers in by_length.values() for a in answers), key=words)
    longest = everything[-max(len(everything) // 4, 1):]
    for answer in random.Random(args.seed).sample(longest, min(args.outlines, len(longest))):
        text = without_plans(answer)
        print(f"\n{words(text):,} words; {', '.join(marks(answer)) or 'no marks'}")
        for m in HEADING.finditer(text):
            print(f"  {words(text[:m.start()]):6,}  {m[1].strip('*# ')[:90]}")


if __name__ == "__main__":
    main()
