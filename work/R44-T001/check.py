"""R44-T001 check: NumPy exercise 44 (Cartesian to polar coordinates).

Reads the a44 block from source/exercises100.ktx, swaps the random Z for a fixed
Z, runs the code in a subprocess, reads R and T back from what the subprocess
printed and asserts them. R and T are never recomputed here. Then it applies a
mutant (arctan2(Y,X) -> arctan2(X,Y)) to the extracted text and checks that the
same assertions fail. Exits non-zero if anything is wrong.

    python3 work/R44-T001/check.py             # check the real a44 block
    python3 work/R44-T001/check.py --ktx FILE  # check a44 from another file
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

RANDOM_Z = "Z = np.random.random((10,2))"
FIXED_Z = "Z = np.array([[3, 4], [0, 1], [-1, 0]], dtype=float)"
# Expected values written as literals (not computed from Z in this file):
EXPECTED_R = [5.0, 1.0, 1.0]
EXPECTED_T = [0.9272952180016122, 1.5707963267948966, 3.141592653589793]  # atan2(4,3), pi/2, pi
MUTANT_OLD, MUTANT_NEW = "arctan2(Y,X)", "arctan2(X,Y)"


def extract_block(ktx_path, name):
    """Return the text of the block that starts with '< <name>'."""
    text = Path(ktx_path).read_text(encoding="utf-8")
    m = re.search(rf"^< {name}\n(.*?)(?=^< |\Z)", text, re.DOTALL | re.MULTILINE)
    if m is None:
        sys.exit(f"FAIL: block '< {name}' not found in {ktx_path}")
    return m.group(1).strip()


def run_example(code, exit_on_error=True):
    """Run the example on the fixed Z in a fresh process; return R and T it made."""
    if code.count(RANDOM_Z) != 1:
        sys.exit(f"FAIL: expected exactly one line {RANDOM_Z!r} in a44")
    program = (
        "import numpy as np\n"
        + code.replace(RANDOM_Z, FIXED_Z)
        + "\nimport json\n"
        "print('@@R@@' + json.dumps({'R': R.tolist(), 'T': T.tolist()}))\n"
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
    sys.exit("FAIL: could not read R and T from the example")


def verify(res):
    """Assertions for exercise 44 (raises AssertionError if wrong)."""
    np.testing.assert_array_equal(np.shape(res["R"]), (3,))
    np.testing.assert_array_equal(np.shape(res["T"]), (3,))
    np.testing.assert_allclose(res["R"], EXPECTED_R, rtol=0, atol=TOL)
    np.testing.assert_allclose(res["T"], EXPECTED_T, rtol=0, atol=TOL)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ktx", default=str(DEFAULT_KTX))
    args = parser.parse_args()

    code = extract_block(args.ktx, "a44")
    res = run_example(code)
    verify(res)  # an AssertionError here ends the script with a non-zero code
    print("PASS: a44 gives R=[5,1,1] and T=[atan2(4,3), pi/2, pi] on the fixed Z")

    if code.count(MUTANT_OLD) != 1:
        sys.exit(f"FAIL: could not build the mutant ({MUTANT_OLD} not found once)")
    bad = run_example(code.replace(MUTANT_OLD, MUTANT_NEW), exit_on_error=False)
    if bad is None:
        mutant_line = "the mutant crashed (caught)"
    else:
        try:
            verify(bad)
        except AssertionError:
            mutant_line = f"mutant T = {bad['T']} (rejected)"
        else:
            sys.exit("FAIL: the mutant arctan2(X,Y) was NOT caught")
    print("PASS: the mutant arctan2(X,Y) is caught by the same check")

    report = [
        "R44-T001 verification: NumPy exercise 44 (Cartesian to polar)",
        f"Python: {sys.version.split()[0]}",
        f"NumPy:  {np.__version__}",
        f"Source: {Path(args.ktx).name}, block a44",
        "",
        "Input (the random Z line in a44 is replaced by this fixed Z):",
        FIXED_Z,
        "",
        "Check   expected                                     actual",
        f"R       {EXPECTED_R}                  {res['R']}",
        f"T       {EXPECTED_T}  {res['T']}",
        "",
        "Why: (3,4) -> R = sqrt(9+16) = 5, T = arctan2(4,3) = 0.9273;",
        "(0,1) -> R = 1, T = pi/2; (-1,0) -> R = 1, T = pi.",
        "",
        "Mutant (arctan2(Y,X) replaced by arctan2(X,Y) in the extracted a44 text):",
        mutant_line,
    ]
    (HERE / "verification.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("Saved work/R44-T001/verification.txt")


if __name__ == "__main__":
    main()
