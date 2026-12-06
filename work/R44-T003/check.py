"""R44-T003 check: NumPy exercise 31 (ignore numpy warnings).

Reads the a31 block from source/exercises100.ktx, runs it in a subprocess and
checks what it produced: the values of the divide-by-zero examples and the
np.geterr() policy before, inside and after each block (including after an
exception). Exits non-zero if anything fails.

    python3 work/R44-T003/check.py             # check the real a31 block
    python3 work/R44-T003/check.py --ktx FILE  # check a31 from another file
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT_KTX = ROOT / "source" / "exercises100.ktx"
TOL = 1e-12
IGNORE_ALL = {"divide": "ignore", "over": "ignore", "under": "ignore", "invalid": "ignore"}

MUTANTS = [
    (
        "np.seterr policy never restored (forgot the restore line)",
        "_ = np.seterr(**defaults)",
        "_ = None",
    ),
    (
        "seterr instead of errstate in the exception test (no automatic restore)",
        '    with np.errstate(all="ignore"):\n        raise ValueError("boom")',
        '    np.seterr(all="ignore")\n    raise ValueError("boom")',
    ),
    (
        "wrong value: divide by 1 instead of 0",
        "W = np.arange(3) / 0",
        "W = np.arange(3) / 1",
    ),
]


def extract_block(ktx_path, name):
    """Return the text of the block that starts with '< <name>'."""
    text = Path(ktx_path).read_text(encoding="utf-8")
    m = re.search(rf"^< {name}\n(.*?)(?=^< |\Z)", text, re.DOTALL | re.MULTILINE)
    if m is None:
        sys.exit(f"FAIL: block '< {name}' not found in {ktx_path}")
    return m.group(1).strip()


def run_example(code, exit_on_error=True):
    """Run the example in a fresh Python process and return what it produced."""
    program = (
        "import numpy as np\n"
        "_default_policy = np.geterr()\n"
        + code
        + "\nimport json\n"
        "print('@@R@@' + json.dumps({'Z': Z.tolist(), 'W': W.tolist(),"
        " 'inside': inside, 'policy': policy, 'after': after,"
        " 'after_exception': after_exception, 'default': _default_policy}))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", program], capture_output=True, text=True
    )
    if result.returncode != 0:
        if not exit_on_error:
            return None
        print("FAIL: the example crashed:\n" + result.stderr)
        sys.exit(result.returncode or 1)
    for line in result.stdout.splitlines():
        if line.startswith("@@R@@"):
            return json.loads(line[5:])
    if not exit_on_error:
        return None
    sys.exit("FAIL: could not read the results from the example")


def verify(r):
    """Assertions for exercise 31 (raises AssertionError if wrong)."""
    # Values: 1/0 is inf, and 0/0 is nan, 1/0 and 2/0 are inf.
    np.testing.assert_allclose(r["Z"], [np.inf], rtol=0, atol=TOL)
    np.testing.assert_allclose(r["W"], [np.nan, np.inf, np.inf], rtol=0, atol=TOL)
    # Inside the errstate block everything is ignored.
    np.testing.assert_equal(r["inside"], IGNORE_ALL)
    # The seterr/restore pair put the original policy back.
    np.testing.assert_equal(r["policy"], r["default"])
    # errstate restores the policy on leaving the block, and after an exception.
    np.testing.assert_equal(r["after"], r["policy"])
    np.testing.assert_equal(r["after_exception"], r["policy"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ktx", default=str(DEFAULT_KTX))
    args = parser.parse_args()

    code = extract_block(args.ktx, "a31")
    result = run_example(code)
    verify(result)  # an AssertionError here ends the script with a non-zero code
    print("PASS: a31 values and np.geterr() policies are as expected")

    mutant_lines = []
    for name, old, new in MUTANTS:
        if old not in code:
            sys.exit(f"FAIL: could not build mutant, text not found: {old!r}")
        bad = run_example(code.replace(old, new), exit_on_error=False)
        if bad is None:
            mutant_lines.append(f"mutant '{name}': the example crashed (caught)")
        else:
            try:
                verify(bad)
            except AssertionError:
                mutant_lines.append(f"mutant '{name}': rejected by verify()")
            else:
                sys.exit(f"FAIL: mutant '{name}' was NOT caught")
        print(f"PASS: mutant '{name}' is caught by the same check")

    report = [
        "R44-T003 verification: NumPy exercise 31 (np.seterr vs np.errstate)",
        f"Python: {sys.version.split()[0]}",
        f"NumPy:  {np.__version__}",
        f"Source: {Path(args.ktx).name}, block a31",
        "",
        "Inputs: np.ones(1) / 0 and np.arange(3) / 0",
        "",
        "Check                      expected              actual",
        f"Z = np.ones(1) / 0         [inf]                 {result['Z']}",
        f"W = np.arange(3) / 0       [nan, inf, inf]       {result['W']}",
        f"policy after seterr undo   {result['default']}",
        f"                           actual {result['policy']}",
        f"inside errstate            all ignore            {result['inside']}",
        f"after errstate block       equals policy         {result['after']}",
        f"after an exception         equals policy         {result['after_exception']}",
        "",
        "Why: 0/0 has no value (nan), 1/0 and 2/0 overflow to inf. np.seterr",
        "changes the global policy until you restore it by hand with",
        "np.seterr(**defaults). np.errstate changes it only inside the with",
        "block and restores it on exit, even when an exception is raised.",
        "",
        "Mutants:",
    ] + mutant_lines
    (HERE / "verification.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("Saved work/R44-T003/verification.txt")


if __name__ == "__main__":
    main()
