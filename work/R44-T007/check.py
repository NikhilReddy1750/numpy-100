"""R44-T007 check: NumPy exercise 88 (Game of Life with numpy arrays).

Reads the a88 block from source/exercises100.ktx, runs it in a subprocess and
checks what it printed and defined: the step-by-step derivation on a 5x5 blinker
(neighbour counts N, birth, survive, next board), plus behaviours of the real
iterate() function (still life, lone cell, overcrowding, cleared border,
in-place update). Five mutants are applied to the extracted text and must be
rejected. Exits non-zero if anything is wrong.

    python3 work/R44-T007/check.py             # check the real a88 block
    python3 work/R44-T007/check.py --ktx FILE  # check a88 from another file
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

# Hand-derived expectations for the horizontal blinker on a 5x5 board:
EXPECTED_N = [[2, 3, 2], [1, 2, 1], [2, 3, 2]]
EXPECTED_BIRTH = [[False, True, False], [False, False, False], [False, True, False]]
EXPECTED_SURVIVE = [[False, False, False], [False, True, False], [False, False, False]]
EXPECTED_STEP = [
    [0, 0, 0, 0, 0],
    [0, 0, 1, 0, 0],
    [0, 0, 1, 0, 0],
    [0, 0, 1, 0, 0],
    [0, 0, 0, 0, 0],
]
EXPECTED_BLOCK = [[0, 0, 0, 0], [0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0]]
EXPECTED_ZEROS_5 = [[0] * 5 for _ in range(5)]
EXPECTED_ZEROS_3 = [[0] * 3 for _ in range(3)]
# Top row alive: cells (1,1), (1,2), (1,3) each see 3 live neighbours and are born,
# and the old border row is cleared.
EXPECTED_BORDER = [
    [0, 0, 0, 0, 0],
    [0, 1, 1, 1, 0],
    [0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0],
]
# The last five lines a88 prints (the derivation); the earlier lines are the
# random 50x50 board of the original example.
EXPECTED_LAST_PRINTED = [
    "[[2, 3, 2], [1, 2, 1], [2, 3, 2]]",
    "[[False, True, False], [False, False, False], [False, True, False]]",
    "[[False, False, False], [False, True, False], [False, False, False]]",
    "[[0, 0, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 1, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 0, 0]]",
    "True",
]

PROBE = '''
import json
res = {}
res["orig_shape"] = list(Z.shape)
res["orig_values"] = sorted(set(Z.ravel().tolist()))
res["orig_border_sum"] = int(
    Z[0, :].sum() + Z[-1, :].sum() + Z[:, 0].sum() + Z[:, -1].sum()
)
res["N"] = N.tolist()
res["birth"] = birth.tolist()
res["survive"] = survive.tolist()
res["step"] = step.tolist()
def blank(n):
    return np.zeros((n, n), dtype=int)
x = blank(5); x[2, 1:4] = 1
y = iterate(x)
res["inplace"] = bool(y is x)
blk = blank(4); blk[1:3, 1:3] = 1
res["block"] = iterate(blk.copy()).tolist()
lone = blank(5); lone[2, 2] = 1
res["lone"] = iterate(lone.copy()).tolist()
res["overcrowded"] = iterate(np.ones((3, 3), dtype=int)).tolist()
edge = blank(5); edge[0, :] = 1
res["border"] = iterate(edge.copy()).tolist()
print("@@R@@" + json.dumps(res))
'''

MUTANTS = [
    (
        "neighbour count misses one shifted slice",
        "B[2:  ,0:-2] + B[2:  ,1:-1] + B[2:  ,2:])",
        "B[2:  ,0:-2] + B[2:  ,1:-1])",
    ),
    (
        "birth rule uses 2 neighbours instead of 3",
        "birth = (N==3) & (Z[1:-1,1:-1]==0)",
        "birth = (N==2) & (Z[1:-1,1:-1]==0)",
    ),
    (
        "survive rule drops the 3-neighbour case",
        "survive = ((N==2) | (N==3)) & (Z[1:-1,1:-1]==1)",
        "survive = (N==2) & (Z[1:-1,1:-1]==1)",
    ),
    (
        "board is not cleared before the new cells are set",
        "Z[...] = 0",
        "pass",
    ),
    (
        "wrong starting board in the derivation (two live cells)",
        "B[2, 1:4] = 1",
        "B[2, 1:3] = 1",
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
    """Run a88 plus the probe in a fresh process; return what it produced."""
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
    """Assertions for exercise 88 (raises AssertionError if wrong)."""
    # The original example: a 50x50 board of 0/1 whose border has been cleared.
    np.testing.assert_equal(r["orig_shape"], [50, 50])
    np.testing.assert_equal(set(r["orig_values"]) <= {0, 1}, True)
    np.testing.assert_equal(r["orig_border_sum"], 0)
    # The derivation on the blinker, step by step.
    np.testing.assert_equal(r["N"], EXPECTED_N)
    np.testing.assert_equal(r["birth"], EXPECTED_BIRTH)
    np.testing.assert_equal(r["survive"], EXPECTED_SURVIVE)
    np.testing.assert_equal(r["step"], EXPECTED_STEP)
    np.testing.assert_equal(r["printed"][-5:], EXPECTED_LAST_PRINTED)
    # Behaviours of the real iterate().
    np.testing.assert_equal(r["inplace"], True)
    np.testing.assert_equal(r["block"], EXPECTED_BLOCK)
    np.testing.assert_equal(r["lone"], EXPECTED_ZEROS_5)
    np.testing.assert_equal(r["overcrowded"], EXPECTED_ZEROS_3)
    np.testing.assert_equal(r["border"], EXPECTED_BORDER)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ktx", default=str(DEFAULT_KTX))
    args = parser.parse_args()

    code = extract_block(args.ktx, "a88")
    res = run_example(code)
    verify(res)  # an AssertionError here ends the script with a non-zero code
    print("PASS: a88 derivation on the blinker and the iterate() behaviours hold")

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
        "R44-T007 verification: NumPy exercise 88 (Game of Life)",
        f"Python: {sys.version.split()[0]}",
        f"NumPy:  {np.__version__}",
        f"Source: {Path(args.ktx).name}, block a88",
        "",
        "Input: 5x5 board, horizontal blinker B[2, 1:4] = 1",
        f"N (neighbours of the interior cells)  expected {EXPECTED_N}",
        f"                                      actual   {res['N']}",
        f"birth   expected {EXPECTED_BIRTH}",
        f"        actual   {res['birth']}",
        f"survive expected {EXPECTED_SURVIVE}",
        f"        actual   {res['survive']}",
        f"next board expected {EXPECTED_STEP}",
        f"           actual   {res['step']}",
        "",
        f"iterate changes its argument in place: expected True, actual {res['inplace']}",
        f"2x2 block (still life) unchanged: expected {EXPECTED_BLOCK}, actual {res['block']}",
        f"lone cell dies: actual {res['lone']}",
        f"3x3 all alive (8 neighbours) dies: actual {res['overcrowded']}",
        "top row alive: the old border row is cleared and (1,1), (1,2), (1,3) are born",
        f"  expected {EXPECTED_BORDER}",
        f"  actual   {res['border']}",
        f"original 50x50 run: shape {res['orig_shape']}, values {res['orig_values']}, "
        f"border sum {res['orig_border_sum']} (expected 0)",
        "",
        "Mutants:",
    ] + mutant_lines
    (HERE / "verification.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("Saved work/R44-T007/verification.txt")


if __name__ == "__main__":
    main()
