"""Check answers by code: run model-written programs against tests in a sandbox, and read the number an answer gives."""
import os
import re
import subprocess
import sys
import tempfile

PYTHON = os.path.realpath(sys.executable)
PYTHON_HOME = os.path.dirname(os.path.dirname(PYTHON))
NUMBER = r"[-+]?\s*(?:\d+\.?\d*|\.\d+)"
FENCE = r"```[ \t]*[\w+-]*[ \t]*\n(.*?)"


# ---------------------------------------------------------------------------------------------- programs
def sandboxed(program: str, seconds: int = 10) -> tuple[bool, str]:
    """Run a Python program that prints ALL-OK if its tests pass. Returns (passed, last line of any error).

    macOS's sandbox gives it no network, no reading of anything under /Users except Python itself, and no writing
    outside an empty temporary folder."""
    with tempfile.TemporaryDirectory() as folder:
        folder = os.path.realpath(folder)
        path = os.path.join(folder, "program.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write("import resource; resource.setrlimit(resource.RLIMIT_CPU, (8, 8))\n" + program)
        profile = (f'(version 1)(allow default)(deny network*)(deny file-write*)'
                   f'(allow file-write* (subpath "{folder}") (literal "/dev/null"))'
                   f'(deny file-read-data (subpath "/Users"))(allow file-read-data (subpath "{PYTHON_HOME}"))')
        try:
            r = subprocess.run(["/usr/bin/sandbox-exec", "-p", profile, PYTHON, "-I", path], cwd=folder,
                               env={"PATH": "/usr/bin:/bin"}, capture_output=True, text=True, timeout=seconds)
        except subprocess.TimeoutExpired:
            return False, "timed out"
    error = (r.stderr.strip().splitlines() or ["the tests did not finish"])[-1][:200]
    return r.returncode == 0 and r.stdout.strip().endswith("ALL-OK"), error


def code_of(reply: str) -> str:
    """The last code block of a reply (or everything after an unclosed fence, or the whole reply)."""
    blocks = re.findall(FENCE + "```", reply, re.S) or re.findall(FENCE.replace(".*?", ".*"), reply, re.S)
    return blocks[-1] if blocks else reply


def grade_code(reply: str, tests) -> tuple[bool, str]:
    """`tests`: assert statements for a Python reply, or ("sql", setup statements, expected rows) for a query."""
    code = code_of(reply)
    if isinstance(tests, tuple):
        _, setup, want = tests
        return sandboxed(f"""import sqlite3
db = sqlite3.connect(":memory:")
for statement in {setup!r}:
    db.execute(statement)
rows = db.execute({code.strip().rstrip(';')!r}).fetchall()
got = [tuple(float(x) if isinstance(x, (int, float)) else x for x in row) for row in rows]
assert got == {want!r}, got
print("ALL-OK")
""")
    return sandboxed(f"{code}\n\n{tests}\nprint('ALL-OK')\n")


def right_under_another_name(reply: str, error: str, tests) -> bool:
    """The function asked for is missing: do the tests pass on one the reply defined under a different name?"""
    missing = re.match(r"NameError: name '(\w+)' is not defined", error)
    if not missing or isinstance(tests, tuple):
        return False
    code = code_of(reply)
    return any(sandboxed(f"{code}\n\n{missing[1]} = {name}\n{tests}\nprint('ALL-OK')\n")[0]
               for name in re.findall(r"^(?:def|class) (\w+)", code, re.M))


# ---------------------------------------------------------------------------------------------- short answers
def final_answer(reply: str) -> str:
    """What follows the last "Answer:", or else the last line."""
    plain = re.sub(r"[*_`]|\\boxed|\\text|\\mathrm|\\left|\\right", "", reply)
    found = re.findall(r"answer\s*(?:is)?\s*[:=]\s*(.+)", plain, re.I)
    return found[-1].strip() if found else (reply.strip().splitlines() or [""])[-1]


def number_in(text: str) -> float | None:
    """The number an answer states: 1,260 · $2,315.25 · 5/18 · \\frac{5}{18} · 2 x 10^-2 · 47.6% (as 0.476)."""
    text = re.sub(r"\\d?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"(\1)/(\2)", text)
    text = text.replace("\u2212", "-").replace("\\,", "").replace("\\%", "%").replace("\\pi", "pi")
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    text = text.split("≈")[-1].split("\\approx")[-1].split("=")[-1]
    text = re.sub(r"[(){}$\\]", " ", text)
    power = re.search(rf"({NUMBER})\s*(?:x|×|times|\*)\s*10\s*\^?\s*({NUMBER})", text)
    if power:
        return float(power[1].replace(" ", "")) * 10 ** float(power[2].replace(" ", ""))
    ratio = re.search(rf"({NUMBER})\s*/\s*({NUMBER})", text)
    if ratio and float(ratio[2].replace(" ", "")):
        value = float(ratio[1].replace(" ", "")) / float(ratio[2].replace(" ", ""))
    else:
        single = re.search(NUMBER, text)
        if not single:
            return None
        value = float(single[0].replace(" ", ""))
    return value / 100 if re.search(r"\d\s*%", text) else value


def grade_answer(reply: str, want) -> tuple[bool, str]:
    """`want`: a number, (number, tolerance), or a pattern. Returns (right, the answer as read)."""
    line = final_answer(reply)
    if isinstance(want, str):
        text = line.replace("-", "").replace(" ", "") if "AUG" in want else line
        return bool(re.search(want, text, re.I)), line[:80]
    if isinstance(want, tuple):
        want, tolerance = want
    else:
        tolerance = max(0.006 if want != int(want) else 1e-6, abs(want) * 1e-6)
    value = number_in(line)
    if value is None:
        return False, line[:80]
    right = abs(value - want) <= tolerance or ("%" in line and abs(value * 100 - want) <= tolerance)
    if not right and abs(want) < 0.1:
        right = abs(value - want) <= abs(want) * 0.01
    return right, line[:80]
