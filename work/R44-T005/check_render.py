"""Render check: the hint of exercise N must be one single-line code span
in the generated markdown, e.g. `hint: np.eye`.

    python3 work/R44-T0XX/check_render.py N
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FILES = [
    "100_Numpy_exercises_with_hints.md",
    "100_Numpy_exercises_with_hints_with_solutions.md",
]


def hint_line(text, n):
    m = re.search(
        rf"^#### {n}\. .*?\n(.*?)(?=^#### \d+\. |\Z)", text, re.DOTALL | re.MULTILINE
    )
    if m is None:
        raise AssertionError(f"exercise {n} not found")
    body = m.group(1)
    i = body.find("`hint:")
    if i < 0:
        raise AssertionError(f"no hint found for exercise {n}")
    return body[i:].split("\n", 1)[0]


def check_span(line):
    assert (
        line.startswith("`hint:") and line.endswith("`") and line.count("`") == 2
    ), f"broken hint code span: {line!r}"


def main():
    n = int(sys.argv[1])
    try:
        check_span("`hint: np.eye")  # a hint cut by a blank line looks like this
    except AssertionError:
        print("PASS: a broken (unclosed) hint span is rejected")
    else:
        sys.exit("FAIL: a broken hint span was not rejected")
    for name in FILES:
        text = (ROOT / name).read_text(encoding="utf-8")
        line = hint_line(text, n)
        check_span(line)  # raises AssertionError (non-zero exit) if broken
        print(f"PASS: {name}: {line}")


if __name__ == "__main__":
    main()
