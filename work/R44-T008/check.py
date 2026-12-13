"""R44-T008 check: NumPy exercise 32 (np.sqrt(-1) versus np.emath.sqrt(-1)).

Reads the a32 block from source/exercises100.ktx, runs it in a subprocess and
checks the documented failure and its limits: np.sqrt of a negative real gives
nan plus a RuntimeWarning, np.emath.sqrt gives 1j, the comparison is False, and
the array, complex-input and errstate cases. Three mutants are applied to the
extracted text and must be rejected. Exits non-zero if anything is wrong.

    python3 work/R44-T008/check.py             # check the real a32 block
    python3 work/R44-T008/check.py --ktx FILE  # check a32 from another file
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

PROBE = '''
import json, warnings
def parts(z):
    z = complex(z)
    return [z.real, z.imag]
res = {}
res["real_is_nan"] = bool(np.isnan(real_result))
res["real_dtype"] = str(np.asarray(real_result).dtype)
res["complex_parts"] = parts(complex_result)
res["complex_dtype"] = str(np.asarray(complex_result).dtype)
res["equal"] = bool(real_result == complex_result)
res["nan_equals_nan"] = bool(np.nan == np.nan)
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    np.sqrt(-1)
res["warning_categories"] = [x.category.__name__ for x in w]
res["warning_has_invalid"] = len(w) > 0 and all("invalid value" in str(x.message) for x in w)
with warnings.catch_warnings(record=True) as w2:
    warnings.simplefilter("always")
    np.emath.sqrt(-1)
res["emath_warnings"] = len(w2)
try:
    with np.errstate(invalid="raise"):
        np.sqrt(-1)
    res["errstate_raise"] = "no error"
except FloatingPointError:
    res["errstate_raise"] = "FloatingPointError"
with warnings.catch_warnings(record=True):
    warnings.simplefilter("always")
    arr = np.sqrt(np.array([-1.0, 4.0]))
res["array_real"] = [None if np.isnan(v) else float(v) for v in arr]
res["array_real_dtype"] = str(arr.dtype)
earr = np.emath.sqrt(np.array([-1.0, 4.0]))
res["array_emath"] = [parts(v) for v in earr]
res["array_emath_dtype"] = str(earr.dtype)
res["complex_input"] = parts(np.sqrt(-1 + 0j))
pos = np.emath.sqrt(4)
res["emath_positive"] = [float(pos), str(np.asarray(pos).dtype)]
print("@@R@@" + json.dumps(res))
'''

MUTANTS = [
    (
        "np.sqrt used where np.emath.sqrt belongs",
        "complex_result = np.emath.sqrt(-1)",
        "complex_result = np.sqrt(-1)",
    ),
    (
        "complex input hides the failure",
        "real_result = np.sqrt(-1)",
        "real_result = np.sqrt(-1 + 0j)",
    ),
    (
        "the printed comparison claims True",
        "real_result == complex_result)",
        "True)",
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
    """Run a32 plus the probe in a fresh process; return what it produced."""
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
    data["stderr"] = result.stderr
    return data


def verify(r):
    """Assertions for exercise 32 (raises AssertionError if wrong)."""
    # What a32 prints: isnan(real), the complex result, and the (False) comparison.
    np.testing.assert_equal(r["printed"][-1:], ["True 1j False"])
    # The failure: np.sqrt of a negative real is nan (real dtype), with a warning.
    np.testing.assert_equal(r["real_is_nan"], True)
    np.testing.assert_equal(r["real_dtype"], "float64")
    np.testing.assert_equal(r["warning_categories"], ["RuntimeWarning"])
    np.testing.assert_equal(r["warning_has_invalid"], True)
    # The workaround: np.emath.sqrt returns 1j (complex128) and warns about nothing.
    np.testing.assert_allclose(r["complex_parts"], [0.0, 1.0], rtol=0, atol=TOL)
    np.testing.assert_equal(r["complex_dtype"], "complex128")
    np.testing.assert_equal(r["emath_warnings"], 0)
    # Hence the answer to the exercise is False (and nan is not equal to itself).
    np.testing.assert_equal(r["equal"], False)
    np.testing.assert_equal(r["nan_equals_nan"], False)
    # The silent failure can be made loud.
    np.testing.assert_equal(r["errstate_raise"], "FloatingPointError")
    # Limits: only the negative entry fails; emath promotes the whole array.
    np.testing.assert_equal(r["array_real"], [None, 2.0])
    np.testing.assert_equal(r["array_real_dtype"], "float64")
    np.testing.assert_allclose(
        r["array_emath"], [[0.0, 1.0], [2.0, 0.0]], rtol=0, atol=TOL
    )
    np.testing.assert_equal(r["array_emath_dtype"], "complex128")
    np.testing.assert_allclose(r["complex_input"], [0.0, 1.0], rtol=0, atol=TOL)
    np.testing.assert_equal(r["emath_positive"], [2.0, "float64"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ktx", default=str(DEFAULT_KTX))
    args = parser.parse_args()

    code = extract_block(args.ktx, "a32")
    res = run_example(code)
    verify(res)  # an AssertionError here ends the script with a non-zero code
    print("PASS: a32 documents the nan failure, the emath workaround and the limits")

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

    warn_line = next((l for l in res["stderr"].splitlines() if "RuntimeWarning" in l), "")
    report = [
        "R44-T008 verification: NumPy exercise 32 (np.sqrt vs np.emath.sqrt)",
        f"Python: {sys.version.split()[0]}",
        f"NumPy:  {np.__version__}",
        f"Source: {Path(args.ktx).name}, block a32",
        "",
        "Input: -1 (a negative real number)",
        f"np.sqrt(-1): expected nan (float64) with a RuntimeWarning; "
        f"actual is_nan={res['real_is_nan']}, dtype={res['real_dtype']}, "
        f"warnings={res['warning_categories']}",
        f"stderr of the run: {warn_line.strip()}",
        f"np.emath.sqrt(-1): expected 1j (complex128), no warning; "
        f"actual {res['complex_parts']} dtype={res['complex_dtype']}, "
        f"warnings={res['emath_warnings']}",
        f"np.sqrt(-1) == np.emath.sqrt(-1): expected False, actual {res['equal']}"
        f" (nan == nan is {res['nan_equals_nan']})",
        f"with np.errstate(invalid='raise'): expected FloatingPointError, actual {res['errstate_raise']}",
        "",
        "Limits:",
        f"np.sqrt([-1.0, 4.0])       expected [nan, 2.0] float64, actual {res['array_real']} {res['array_real_dtype']}",
        f"np.emath.sqrt([-1.0, 4.0]) expected [1j, (2+0j)] complex128, actual {res['array_emath']} {res['array_emath_dtype']}",
        f"np.sqrt(-1 + 0j)           expected 1j, actual {res['complex_input']}",
        f"np.emath.sqrt(4)           expected 2.0 float64, actual {res['emath_positive']}",
        "",
        "Mutants:",
    ] + mutant_lines
    (HERE / "verification.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("Saved work/R44-T008/verification.txt")


if __name__ == "__main__":
    main()
