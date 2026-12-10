"""R44-T005 check: NumPy exercise 22 (normalize a 5x5 random matrix).

Reads the a22 block from source/exercises100.ktx, runs it in a subprocess and
checks what it produced: the seeded matrix (reproducible, mean 0, std 1), that
NumPy's global random state is untouched, the [[1,2],[3,4]] example, the
constant-array policy (zeros, no warning) and five bounded variations. Four
mutants are applied to the extracted text and must be rejected. Exits non-zero
if anything is wrong.

    python3 work/R44-T005/check.py             # check the real a22 block
    python3 work/R44-T005/check.py --ktx FILE  # check a22 from another file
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

# Expected values written as literals (1.5/sqrt(1.25) and 0.5/sqrt(1.25)):
EXPECTED_TINY = [
    [-1.3416407864998738, -0.4472135954999579],
    [0.4472135954999579, 1.3416407864998738],
]
CONSTANTS = {
    "3x3 of sevens": [[7, 7, 7], [7, 7, 7], [7, 7, 7]],
    "four zeros": [0.0, 0.0, 0.0, 0.0],
    "single negative": [[-2.5]],
    "five ones": [1, 1, 1, 1, 1],
}
VARIATIONS = {
    "shifted": [10, 20, 30, 40],
    "negatives": [-1, 0, 1],
    "scaled 2x2": [[0, 100], [200, 300]],
    "tall column": [[1], [2], [4], [8]],
    "long vector": list(range(1, 21)),
}

PROBE = '''
import json, warnings
_s1 = np.random.get_state()
res = {}
res["global_state_unchanged"] = bool(
    _s0[0] == _s1[0] and np.array_equal(_s0[1], _s1[1]) and _s0[2:] == _s1[2:]
)
res["Z"] = Z.tolist()
res["Z_mean"] = float(np.mean(Z))
res["Z_std"] = float(np.std(Z))
tiny = normalize([[1, 2], [3, 4]])
res["tiny"] = tiny.tolist()
res["tiny_stats"] = [float(np.mean(tiny)), float(np.std(tiny))]
constants = json.loads(__CONSTANTS__)
variations = json.loads(__VARIATIONS__)
with warnings.catch_warnings():
    warnings.simplefilter("error")   # any RuntimeWarning (0/0) becomes a crash
    res["constants"] = {k: normalize(v).tolist() for k, v in constants.items()}
    res["variations"] = {}
    for k, v in variations.items():
        out = normalize(v)
        res["variations"][k] = {
            "shape": list(out.shape),
            "mean": float(np.mean(out)),
            "std": float(np.std(out)),
        }
print("@@R@@" + json.dumps(res))
'''

MUTANTS = [
    (
        "unseeded generator (not reproducible)",
        "rng = np.random.default_rng(0)",
        "rng = np.random.default_rng()",
    ),
    (
        "global np.random.random (the original hidden state)",
        "Z = rng.random((5,5))",
        "Z = np.random.random((5,5))",
    ),
    (
        "constant-array policy removed (0/0 gives nan)",
        "if std == 0:",
        "if False:",
    ),
    (
        "forgot to divide by the standard deviation",
        "return (Z - np.mean(Z)) / std",
        "return (Z - np.mean(Z))",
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
    """Run a22 plus the probe in a fresh process; return the parsed results."""
    probe = PROBE.replace("__CONSTANTS__", repr(json.dumps(CONSTANTS)))
    probe = probe.replace("__VARIATIONS__", repr(json.dumps(VARIATIONS)))
    program = (
        "import numpy as np\n_s0 = np.random.get_state()\n" + code + "\n" + probe
    )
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
    data["printed_lines"] = len(printed)
    return data


def verify(r):
    """Assertions for exercise 22 (raises AssertionError if wrong)."""
    assert r["printed_lines"] > 0, "a22 printed nothing"
    # No hidden state: NumPy's global random state is untouched by a22.
    np.testing.assert_equal(r["global_state_unchanged"], True)
    # The 5x5 example is normalized.
    np.testing.assert_array_equal(np.shape(r["Z"]), (5, 5))
    np.testing.assert_allclose(r["Z_mean"], 0.0, rtol=0, atol=TOL)
    np.testing.assert_allclose(r["Z_std"], 1.0, rtol=0, atol=TOL)
    # The concrete input [[1,2],[3,4]].
    np.testing.assert_allclose(r["tiny"], EXPECTED_TINY, rtol=0, atol=TOL)
    np.testing.assert_allclose(r["tiny_stats"], [0.0, 1.0], rtol=0, atol=TOL)
    # Constant-array policy: zeros of the same shape, and no warning (probe
    # turns warnings into errors, so a 0/0 would have crashed the probe).
    for key, value in CONSTANTS.items():
        out = np.array(r["constants"][key], dtype=float)
        np.testing.assert_array_equal(out.shape, np.shape(value))
        np.testing.assert_array_equal(out, np.zeros(np.shape(value)))
    # Bounded variations: shape kept, mean 0, std 1.
    for key, value in VARIATIONS.items():
        v = r["variations"][key]
        np.testing.assert_array_equal(v["shape"], np.shape(value))
        np.testing.assert_allclose(v["mean"], 0.0, rtol=0, atol=TOL)
        np.testing.assert_allclose(v["std"], 1.0, rtol=0, atol=TOL)


def evaluate(code, exit_on_error=True):
    """Run a22 twice, verify the first run and require identical matrices."""
    first = run_example(code, exit_on_error)
    if first is None:
        return None
    second = run_example(code, exit_on_error)
    if second is None:
        return None
    verify(first)
    np.testing.assert_array_equal(first["Z"], second["Z"])  # reproducible
    return first


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ktx", default=str(DEFAULT_KTX))
    args = parser.parse_args()

    code = extract_block(args.ktx, "a22")
    res = evaluate(code)  # an AssertionError here ends the script non-zero
    print("PASS: a22 is reproducible, leaves the global random state alone, "
          "normalizes to mean 0 / std 1 and applies the constant-array policy")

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
        "R44-T005 verification: NumPy exercise 22 (normalize a matrix)",
        f"Python: {sys.version.split()[0]}",
        f"NumPy:  {np.__version__}",
        f"Source: {Path(args.ktx).name}, block a22",
        "",
        "Hidden state removed: a22 uses a seeded local generator",
        "(rng = np.random.default_rng(0)), so it prints the same matrix on every run",
        "and never touches NumPy's global random state.",
        f"global random state unchanged: expected True, actual {res['global_state_unchanged']}",
        "two separate runs give identical matrices: True (asserted)",
        f"5x5 matrix: mean expected 0, actual {res['Z_mean']:.3e}; "
        f"std expected 1, actual {res['Z_std']!r}",
        "",
        "Input [[1,2],[3,4]]: mean 2.5, std sqrt(1.25) = 1.118034",
        f"expected {EXPECTED_TINY}",
        f"actual   {res['tiny']}",
        f"mean/std of the result: {res['tiny_stats']}",
        "",
        "Constant-array policy: std is 0, so 0/0 would be nan; a22 returns zeros.",
    ]
    for key, value in CONSTANTS.items():
        report.append(f"  {key}: input {value} -> {res['constants'][key]}")
    report += ["", "Bounded variations (shape kept, mean 0, std 1):"]
    for key, v in res["variations"].items():
        report.append(
            f"  {key}: shape {v['shape']}, mean {v['mean']:.3e}, std {v['std']!r}"
        )
    report += ["", "Mutants:"] + mutant_lines
    (HERE / "verification.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("Saved work/R44-T005/verification.txt")


if __name__ == "__main__":
    main()
