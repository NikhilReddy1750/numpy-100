"""R44-T006 check: NumPy exercise 55 (the equivalent of enumerate for arrays).

Reads the a55 block from source/exercises100.ktx, runs it in a subprocess and
checks what it printed and the values it defined: the original 3x3 loops, the
[[10,20],[30,40]] example, row-major order (a transposed array and a 3-D shape)
and the empty-array boundary. Four mutants are applied to the extracted text and
must be rejected. Exits non-zero if anything is wrong.

    python3 work/R44-T006/check.py             # check the real a55 block
    python3 work/R44-T006/check.py --ktx FILE  # check a55 from another file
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

# What the two original loops print for Z = np.arange(9).reshape(3,3):
FIRST_LOOP = [
    "(0, 0) 0", "(0, 1) 1", "(0, 2) 2",
    "(1, 0) 3", "(1, 1) 4", "(1, 2) 5",
    "(2, 0) 6", "(2, 1) 7", "(2, 2) 8",
]
# The [[10,20],[30,40]] example, written out by hand:
EXPECTED_PAIRS = [[[0, 0], 10], [[0, 1], 20], [[1, 0], 30], [[1, 1], 40]]
EXPECTED_PRINTED = FIRST_LOOP + FIRST_LOOP + [
    "[((0, 0), 10), ((0, 1), 20), ((1, 0), 30), ((1, 1), 40)]",
    "True",
]
# Row-major order follows the logical indices: the transpose is [[10,30],[20,40]].
EXPECTED_TRANSPOSED = [[[0, 0], 10], [[0, 1], 30], [[1, 0], 20], [[1, 1], 40]]
# np.ndindex(2, 1, 2): the last axis changes fastest.
EXPECTED_3D = [[0, 0, 0], [0, 0, 1], [1, 0, 0], [1, 0, 1]]

PROBE = '''
import json
res = {}
res["Z_shape"] = list(Z.shape)
res["pairs"] = [[list(i), int(v)] for i, v in pairs]
res["same"] = [[list(i), int(v)] for i, v in same]
res["same_equals_pairs"] = bool(same == pairs)
res["transposed"] = [[list(i), int(v)] for i, v in np.ndenumerate(A.T)]
res["index_3d"] = [list(i) for i in np.ndindex(2, 1, 2)]
res["empty"] = [list(i) for i, v in np.ndenumerate(np.zeros((0, 3)))]
res["empty_index"] = [list(i) for i in np.ndindex(0, 3)]
print("@@R@@" + json.dumps(res))
'''

MUTANTS = [
    (
        "enumerates the transposed array (column-major order)",
        "pairs = [(index, int(value)) for index, value in np.ndenumerate(A)]",
        "pairs = [(index, int(value)) for index, value in np.ndenumerate(A.T)]",
    ),
    (
        "looks the value up with the reversed index",
        "same = [(index, int(A[index])) for index in np.ndindex(A.shape)]",
        "same = [(index, int(A[index[::-1]])) for index in np.ndindex(A.shape)]",
    ),
    (
        "wrong value in the documented example",
        "A = np.array([[10, 20], [30, 40]])",
        "A = np.array([[10, 20], [30, 41]])",
    ),
    (
        "second loop prints the wrong value",
        "print(index, Z[index])",
        "print(index, Z[index] + 1)",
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
    """Run a55 plus the probe in a fresh process; return what it produced."""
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


def verify(r):
    """Assertions for exercise 55 (raises AssertionError if wrong)."""
    # Everything a55 prints: both original loops, then the new example lines.
    np.testing.assert_equal(r["printed"], EXPECTED_PRINTED)
    np.testing.assert_equal(r["Z_shape"], [3, 3])
    # [[10,20],[30,40]]: ndenumerate and ndindex + lookup give the same pairs.
    np.testing.assert_equal(r["pairs"], EXPECTED_PAIRS)
    np.testing.assert_equal(r["same"], EXPECTED_PAIRS)
    np.testing.assert_equal(r["same_equals_pairs"], True)
    # Row-major order follows the logical indices, not the memory layout.
    np.testing.assert_equal(r["transposed"], EXPECTED_TRANSPOSED)
    np.testing.assert_equal(r["index_3d"], EXPECTED_3D)
    # Boundary: an array with no elements yields nothing.
    np.testing.assert_equal(r["empty"], [])
    np.testing.assert_equal(r["empty_index"], [])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ktx", default=str(DEFAULT_KTX))
    args = parser.parse_args()

    code = extract_block(args.ktx, "a55")
    res = run_example(code)
    verify(res)  # an AssertionError here ends the script with a non-zero code
    print("PASS: a55 prints the expected pairs and the [[10,20],[30,40]] example holds")

    mutant_lines = []
    for label, old, new in MUTANTS:
        if code.count(old) != 1:
            sys.exit(f"FAIL: could not build mutant, {old!r} not found exactly once")
        bad = run_example(code.replace(old, new), exit_on_error=False)
        if bad is None:
            mutant_lines.append(f"mutant '{label}': the example crashed (caught)")
        else:
            try:
                verify(bad)
            except AssertionError:
                mutant_lines.append(f"mutant '{label}': rejected by the assertions")
            else:
                sys.exit(f"FAIL: mutant '{label}' was NOT caught")
        print(f"PASS: mutant '{label}' is caught by the same check")

    report = [
        "R44-T006 verification: NumPy exercise 55 (ndenumerate / ndindex)",
        f"Python: {sys.version.split()[0]}",
        f"NumPy:  {np.__version__}",
        f"Source: {Path(args.ktx).name}, block a55",
        "",
        "Input: A = np.array([[10, 20], [30, 40]])",
        "np.ndenumerate yields (index, value) pairs in row-major (C) order;",
        "np.ndindex(A.shape) yields the index tuples and A[index] gives the value.",
        f"expected pairs   {EXPECTED_PAIRS}",
        f"actual ndenumerate {res['pairs']}",
        f"actual ndindex     {res['same']}",
        f"same pairs from both loops: expected True, actual {res['same_equals_pairs']}",
        "",
        "Order follows the logical indices: ndenumerate(A.T) with A.T = [[10,30],[20,40]]",
        f"expected {EXPECTED_TRANSPOSED}",
        f"actual   {res['transposed']}",
        f"np.ndindex(2, 1, 2): expected {EXPECTED_3D}",
        f"                     actual   {res['index_3d']}",
        f"empty array: ndenumerate -> {res['empty']}, ndindex(0, 3) -> {res['empty_index']} (expected [] and [])",
        f"lines printed by a55: {len(res['printed'])} (expected {len(EXPECTED_PRINTED)})",
        "",
        "Mutants:",
    ] + mutant_lines
    (HERE / "verification.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("Saved work/R44-T006/verification.txt")


if __name__ == "__main__":
    main()
