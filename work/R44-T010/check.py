"""R44-T010 check: NumPy exercise 11 (3x3 identity matrix).

Reads the a11 block from source/exercises100.ktx, runs it in a subprocess,
and checks the Z that code produces. Exits non-zero if anything fails.

    python3 work/R44-T010/check.py             # check the real a11 block
    python3 work/R44-T010/check.py --ktx FILE  # check a11 from another file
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


def extract_block(ktx_path, name):
    """Return the text of the block that starts with '< <name>'."""
    text = Path(ktx_path).read_text(encoding="utf-8")
    m = re.search(rf"^< {name}\n(.*?)(?=^< |\Z)", text, re.DOTALL | re.MULTILINE)
    if m is None:
        sys.exit(f"FAIL: block '< {name}' not found in {ktx_path}")
    return m.group(1).strip()


def run_example(code):
    """Run the example in a fresh Python process and return the Z it made."""
    program = (
        "import numpy as np\n"
        + code
        + "\nimport json\nprint('@@Z@@' + json.dumps(Z.tolist()))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", program], capture_output=True, text=True
    )
    if result.returncode != 0:
        print("FAIL: the example crashed:\n" + result.stderr)
        sys.exit(result.returncode or 1)
    for line in result.stdout.splitlines():
        if line.startswith("@@Z@@"):
            return np.array(json.loads(line[5:]), dtype=float)
    sys.exit("FAIL: the example did not define Z")


def verify(Z):
    """Assertions for a 3x3 identity matrix (raises AssertionError if wrong)."""
    np.testing.assert_array_equal(Z.shape, (3, 3))
    np.testing.assert_allclose(np.diag(Z), [1.0, 1.0, 1.0], rtol=0, atol=TOL)
    np.testing.assert_allclose(Z.sum(), 3.0, rtol=0, atol=TOL)
    off_diagonal = Z - np.diag(np.diag(Z))
    np.testing.assert_allclose(off_diagonal, np.zeros((3, 3)), rtol=0, atol=TOL)


def mutant_is_caught(code):
    """Swap np.eye(3) for np.ones((3, 3)) and make sure verify() rejects it."""
    mutant = code.replace("np.eye(3)", "np.ones((3, 3))")
    if mutant == code:
        sys.exit("FAIL: could not build the mutant (np.eye(3) not in a11)")
    Z_bad = run_example(mutant)
    try:
        verify(Z_bad)
    except AssertionError:
        return Z_bad
    sys.exit("FAIL: the mutant np.ones((3, 3)) was NOT caught")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ktx", default=str(DEFAULT_KTX))
    args = parser.parse_args()

    code = extract_block(args.ktx, "a11")
    Z = run_example(code)
    verify(Z)  # an AssertionError here ends the script with a non-zero code
    print("PASS: a11 produces a 3x3 identity matrix")

    Z_bad = mutant_is_caught(code)
    print("PASS: the mutant np.ones((3, 3)) is caught by the same check")

    off = np.abs(Z - np.diag(np.diag(Z))).max()
    report = [
        "R44-T010 verification: NumPy exercise 11 (3x3 identity matrix)",
        f"Python: {sys.version.split()[0]}",
        f"NumPy:  {np.__version__}",
        f"Source: {Path(args.ktx).name}, block a11",
        "",
        "Input (the a11 code, run in a subprocess):",
        code,
        "",
        "Check            expected      actual",
        f"shape            (3, 3)        {Z.shape}",
        f"diagonal         [1. 1. 1.]    {np.diag(Z)}",
        f"sum              3.0           {Z.sum()}",
        f"max |off-diag|   0.0           {off}",
        "",
        "Mutant (np.eye(3) replaced by np.ones((3, 3))) is rejected:",
        f"mutant sum       {Z_bad.sum()} (expected 3.0)",
        f"mutant off-diag  {Z_bad[0, 1]} (expected 0.0)",
        "np.ones((3, 3)) has sum 9 instead of 3, and its off-diagonal",
        "elements are 1 instead of 0, so it is not an identity matrix.",
    ]
    (HERE / "verification.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("Saved work/R44-T010/verification.txt")


if __name__ == "__main__":
    main()
