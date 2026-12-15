"""R44-T009 check: NumPy exercise 74 (array A such that np.bincount(A) == C).

Reads the a74 block from source/exercises100.ktx, runs it in a subprocess and
asserts what it printed. Then it re-runs the extracted code on six other C arrays
(the line that builds C is replaced) and checks the resource behaviour: the
output has C.sum() elements (not len(C)), nbytes is size * itemsize, A shares no
memory with C, the dtype is kept, and the bincount round trip needs minlength
when C ends with zeros. Four mutants are applied to the extracted text and must
be rejected. Exits non-zero if anything is wrong.

    python3 work/R44-T009/check.py             # check the real a74 block
    python3 work/R44-T009/check.py --ktx FILE  # check a74 from another file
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

ORIG_C_LINE = "C = np.bincount([1,1,2,3,4,4,6])"

# (label, expression for C, expected A or None, expected size, np.bincount(A) == C ?)
CASES = [
    ("the original C", None, [1, 1, 2, 3, 4, 4, 6], 7, True),
    ("the example from issue #9 (C = [2, 0, 3])", "[2, 0, 3]", [0, 0, 2, 2, 2], 5, True),
    ("single bin", "[3]", [0, 0, 0], 3, True),
    ("leading zeros", "[0, 0, 4]", [2, 2, 2, 2], 4, True),
    ("trailing zero", "[1, 0]", [0], 1, False),
    ("empty C", "[]", [], 0, True),
    ("zero in the middle", "[2, 0, 2]", [0, 0, 2, 2], 4, True),
    ("1000 bins of 100 (size grows with the counts)", "np.full(1000, 100)", None, 100000, True),
]
# The six lines a74 prints for the original C:
EXPECTED_BASE_PRINTED = [
    "[1 1 2 3 4 4 6]",
    "7 True True False",
    "100000 True",
    "[0] [1] [1, 0]",
    "True",
    "[0, 0, 2, 2, 2] 5 [2, 0, 3]",
]

PROBE = '''
import json
res = {
    "A": A.tolist() if A.size <= 50 else None,
    "A_size": int(A.size),
    "nbytes_ok": bool(A.nbytes == int(C.sum()) * A.itemsize),
    "shares_memory": bool(np.shares_memory(A, C)),
    "roundtrip_minlength": bool(np.array_equal(np.bincount(A, minlength=len(C)), C)),
    "plain_equals_C": bool(np.array_equal(np.bincount(A), C)),
    "same_dtype": bool(A.dtype == np.arange(len(C)).dtype),
    "bincount_minlength": np.bincount(A, minlength=len(C)).tolist() if A.size <= 50 else None,
    "A3": A3.tolist(),
    "A3_size": int(A3.size),
    "A3_bincount": np.bincount(A3, minlength=3).tolist(),
    "sorted": bool(np.all(A[:-1] <= A[1:])),
}
print("@@R@@" + json.dumps(res))
'''

MUTANTS = [
    (
        "np.repeat arguments swapped",
        "A = np.repeat(np.arange(len(C)), C)",
        "A = np.repeat(C, np.arange(len(C)))",
    ),
    (
        "values shifted by one",
        "A = np.repeat(np.arange(len(C)), C)",
        "A = np.repeat(np.arange(1, len(C) + 1), C)",
    ),
    (
        "size taken from len(C) instead of C.sum()",
        "size = int(C.sum())",
        "size = len(C)",
    ),
    (
        "round trip claimed to work without minlength",
        "np.bincount(A2, minlength=len(C2)).tolist()",
        "np.bincount(A2).tolist()",
    ),
    (
        "wrong counts in the issue example (C = [2, 1, 3])",
        "C3 = np.array([2, 0, 3])",
        "C3 = np.array([2, 1, 3])",
    ),
]


def extract_block(ktx_path, name):
    """Return the text of the block that starts with '< <name>'."""
    text = Path(ktx_path).read_text(encoding="utf-8")
    m = re.search(rf"^< {name}\n(.*?)(?=^< |\Z)", text, re.DOTALL | re.MULTILINE)
    if m is None:
        sys.exit(f"FAIL: block '< {name}' not found in {ktx_path}")
    return m.group(1).strip()


def run_example(code, expr, exit_on_error=True):
    """Run a74 (with C built from expr, or unchanged if expr is None) plus the probe."""
    if expr is not None:
        if code.count(ORIG_C_LINE) != 1:
            sys.exit(f"FAIL: expected exactly one line {ORIG_C_LINE!r} in a74")
        code = code.replace(ORIG_C_LINE, f"C = np.array({expr}, dtype=np.intp)")
    program = "import numpy as np\n" + code + "\n" + PROBE
    result = subprocess.run(
        [sys.executable, "-c", program], capture_output=True, text=True
    )
    if result.returncode != 0:
        if not exit_on_error:
            return None
        print("FAIL: the example crashed:\n" + result.stderr)
        sys.exit(result.returncode or 1)
    printed, data = [], None
    for line in result.stdout.splitlines():
        if line.startswith("@@R@@"):
            data = json.loads(line[5:])
        else:
            printed.append(line)
    if data is None:
        if not exit_on_error:
            return None
        sys.exit("FAIL: could not read the probe results")
    data["printed"] = printed
    return data


def verify_case(case, r):
    """Assertions for one C (raises AssertionError if wrong)."""
    label, expr, expected_a, size, plain_equals = case
    np.testing.assert_equal(r["A_size"], size)           # size is C.sum(), not len(C)
    if expected_a is not None:
        np.testing.assert_equal(r["A"], expected_a)
    if expr == "[2, 0, 3]":
        # The example named by the task: C = [2, 0, 3]
        np.testing.assert_equal(r["A"], [0, 0, 2, 2, 2])
        np.testing.assert_equal(r["A_size"], 5)
        np.testing.assert_equal(r["bincount_minlength"], [2, 0, 3])
    # The same example as written inside a74
    np.testing.assert_equal(r["A3"], [0, 0, 2, 2, 2])
    np.testing.assert_equal(r["A3_size"], 5)
    np.testing.assert_equal(r["A3_bincount"], [2, 0, 3])
    np.testing.assert_equal(r["nbytes_ok"], True)         # nbytes == size * itemsize
    np.testing.assert_equal(r["shares_memory"], False)    # A is a new array
    np.testing.assert_equal(r["same_dtype"], True)
    np.testing.assert_equal(r["sorted"], True)
    np.testing.assert_equal(r["roundtrip_minlength"], True)
    np.testing.assert_equal(r["plain_equals_C"], plain_equals)
    # The size line a74 prints must agree with the real size.
    np.testing.assert_equal(r["printed"][1], f"{size} True True False")


def evaluate(code, exit_on_error=True):
    """Run the original C and the six other C arrays; return all results."""
    results = []
    for case in CASES:
        r = run_example(code, case[1], exit_on_error)
        if r is None:
            return None
        verify_case(case, r)
        if case[1] is None:
            np.testing.assert_equal(r["printed"], EXPECTED_BASE_PRINTED)
        results.append(r)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ktx", default=str(DEFAULT_KTX))
    args = parser.parse_args()

    code = extract_block(args.ktx, "a74")
    results = evaluate(code)  # an AssertionError here ends the script non-zero
    print("PASS: a74 gives the right A, the memory behaviour and the minlength boundary")

    mutant_lines = []
    for label, old, new in MUTANTS:
        if code.count(old) != 1:
            sys.exit(f"FAIL: could not build mutant, {old!r} not found exactly once")
        try:
            out = evaluate(code.replace(old, new), exit_on_error=False)
        except AssertionError:
            mutant_lines.append(f"mutant '{label}': rejected by the assertions")
        else:
            if out is None:
                mutant_lines.append(f"mutant '{label}': the example crashed (caught)")
            else:
                sys.exit(f"FAIL: mutant '{label}' was NOT caught")
        print(f"PASS: mutant '{label}' is caught by the same check")

    report = [
        "R44-T009 verification: NumPy exercise 74 (np.repeat from a bincount)",
        f"Python: {sys.version.split()[0]}",
        f"NumPy:  {np.__version__}",
        f"Source: {Path(args.ktx).name}, block a74",
        "",
        "Input: C = np.bincount([1,1,2,3,4,4,6]) = [0, 2, 1, 1, 2, 0, 1]",
        "A = np.repeat(np.arange(len(C)), C): value i is repeated C[i] times.",
        f"expected A = {CASES[0][2]}, actual A = {results[0]['A']}",
        "Issue example C = [2, 0, 3]: expected A = [0, 0, 2, 2, 2], A.size 5, bincount(A, minlength=3) = [2, 0, 3]",
        f"  actual A = {results[1]['A']}, A.size {results[1]['A_size']}, bincount(A, minlength=3) = {results[1]['bincount_minlength']}",
        "",
        "Resource behaviour: the output has C.sum() elements, not len(C); nbytes is",
        "size * itemsize; A is a new array that shares no memory with C.",
        "case                                              expected size  actual size  nbytes ok  shares memory  bincount(A)==C  with minlength",
    ]
    for case, r in zip(CASES, results):
        report.append(
            f"{case[0]:<49} {case[3]:>13} {r['A_size']:>12} {str(r['nbytes_ok']):>10} "
            f"{str(r['shares_memory']):>14} {str(r['plain_equals_C']):>15} {str(r['roundtrip_minlength']):>15}"
        )
    report += [
        "",
        "Boundary: if C ends with zeros (C = [1, 0]) np.bincount(A) is [1], shorter than C;",
        "np.bincount(A, minlength=len(C)) gives [1, 0] and the round trip holds.",
        "Scale: np.full(1000, 100) has 1000 entries but gives 100000 elements; a count of",
        "10**9 would need about 8 GB with 8-byte integers.",
        "",
        "Mutants:",
    ] + mutant_lines
    (HERE / "verification.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("Saved work/R44-T009/verification.txt")


if __name__ == "__main__":
    main()
