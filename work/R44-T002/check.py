"""R44-T002 check: NumPy exercise 86 (sum of p matrix-vector products).

Reads the a86 block from source/exercises100.ktx, runs it in a subprocess and
checks the variables the example defines: S (original example) and M2, V2, S2
(the 2x2 boundary example). Exits non-zero if anything fails.

    python3 work/R44-T002/check.py             # check the real a86 block
    python3 work/R44-T002/check.py --ktx FILE  # check a86 from another file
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

MUTANTS = [
    (
        "sum over axis 0 only (wrong shape)",
        "S2 = np.tensordot(M2, V2, axes=[[0, 2], [0, 1]])",
        "S2 = np.tensordot(M2, V2, axes=[[0], [0]])",
    ),
    (
        "all-ones matrices instead of identities (wrong values)",
        "np.eye(2), np.eye(2)",
        "np.ones((2, 2)), np.ones((2, 2))",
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
    """Run the example in a fresh Python process; return S, M2, V2, S2 as arrays."""
    program = (
        "import numpy as np\n"
        + code
        + "\nimport json\n"
        "print('@@R@@' + json.dumps({'S': S.tolist(), 'M2': M2.tolist(),"
        " 'V2': V2.tolist(), 'S2': S2.tolist()}))\n"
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
            data = json.loads(line[5:])
            return {k: np.array(v, dtype=float) for k, v in data.items()}
    if not exit_on_error:
        return None
    sys.exit("FAIL: could not read S, M2, V2, S2 from the example")


def verify(r):
    """Assertions for exercise 86 (raises AssertionError if wrong)."""
    # Original example: p = 10, n = 20, all ones -> every entry is p * n = 200.
    np.testing.assert_array_equal(r["S"].shape, (20, 1))
    np.testing.assert_allclose(r["S"], np.full((20, 1), 200.0), rtol=0, atol=TOL)
    # Boundary example: two 2x2 identities and two vectors.
    np.testing.assert_array_equal(r["M2"].shape, (2, 2, 2))
    np.testing.assert_array_equal(r["V2"].shape, (2, 2, 1))
    np.testing.assert_array_equal(r["S2"].shape, (2, 1))
    np.testing.assert_allclose(r["S2"], [[4.0], [6.0]], rtol=0, atol=TOL)
    # Same result from a plain loop: sum over p of M2[p] @ V2[p].
    manual = sum(r["M2"][i] @ r["V2"][i] for i in range(r["M2"].shape[0]))
    np.testing.assert_allclose(r["S2"], manual, rtol=0, atol=TOL)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ktx", default=str(DEFAULT_KTX))
    args = parser.parse_args()

    code = extract_block(args.ktx, "a86")
    result = run_example(code)
    verify(result)  # an AssertionError here ends the script with a non-zero code
    print("PASS: a86 gives [[4], [6]] with shape (2, 1) and S = 200 everywhere")

    mutant_lines = []
    for name, old, new in MUTANTS:
        if old not in code:
            sys.exit(f"FAIL: could not build mutant, text not found: {old}")
        bad = run_example(code.replace(old, new), exit_on_error=False)
        if bad is None:
            mutant_lines.append(f"mutant '{name}': the example crashed (caught)")
        else:
            try:
                verify(bad)
            except AssertionError:
                mutant_lines.append(
                    f"mutant '{name}': rejected, S2 shape {bad['S2'].shape}, "
                    f"S2 = {bad['S2'].tolist()}"
                )
            else:
                sys.exit(f"FAIL: mutant '{name}' was NOT caught")
        print(f"PASS: mutant '{name}' is caught by the same check")

    report = [
        "R44-T002 verification: NumPy exercise 86 (np.tensordot)",
        f"Python: {sys.version.split()[0]}",
        f"NumPy:  {np.__version__}",
        f"Source: {Path(args.ktx).name}, block a86",
        "",
        "Inputs (boundary example, taken from the a86 code):",
        f"M2 = [eye(2), eye(2)], shape {result['M2'].shape}",
        f"V2 = [[[1],[2]],[[3],[4]]], shape {result['V2'].shape}",
        "",
        "Check            expected         actual",
        f"S2               [[4.] [6.]]      {result['S2'].tolist()}",
        f"S2 shape         (2, 1)           {result['S2'].shape}",
        f"S (p=10, n=20)   200.0 each       min {result['S'].min()}, max {result['S'].max()}",
        "",
        "Why: for each p, eye(2) @ V2[p] = V2[p], so the sum over p is",
        "[[1],[2]] + [[3],[4]] = [[4],[6]].",
        "Precondition: axis 0 of M and V have the same length p, and axis 2 of M",
        "equals axis 1 of V. Those are the paired axes tensordot sums over.",
        "",
        "Mutants:",
    ] + mutant_lines
    (HERE / "verification.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("Saved work/R44-T002/verification.txt")


if __name__ == "__main__":
    main()
