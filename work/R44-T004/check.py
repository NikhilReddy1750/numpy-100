"""R44-T004 check: NumPy exercise 63 (array class with a name attribute).

Reads the a63 block from source/exercises100.ktx, runs it in a subprocess, then
probes the NamedArray class it defines (slice, copy, reshape, ufunc, plain
conversions, five bounded variations). The probe prints results as JSON and this
file asserts them. Then three mutants are applied to the extracted text and must
be rejected. Exits non-zero if anything is wrong.

    python3 work/R44-T004/check.py             # check the real a63 block
    python3 work/R44-T004/check.py --ktx FILE  # check a63 from another file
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
NAME = "range_10"

# Bounded variations: (array, name). Includes an empty name and a 2-D array.
CASES = [
    ([0, 1, 2, 3, 4], "a"),
    ([0.0, 0.0, 0.0], "zeros"),
    ([[0, 1, 2], [3, 4, 5]], "matrix"),
    ([1.5, 2.5], ""),
    ([1, 1, 1, 1, 1, 1, 1], "seven"),
]

PROBE = '''
import json
def info(x):
    return {"type": type(x).__name__, "name": getattr(x, "name", None)}
res = {}
res["fixture"] = dict(info(Z), values=Z.tolist())
s = Z[2:5]
ops = {
    "slice": s,
    "step_slice": Z[::2],
    "copy": Z.copy(),
    "reshape": Z.reshape(2, 5),
    "ufunc": Z + 1,
}
res["ops"] = {k: dict(info(v), shape=list(v.shape)) for k, v in ops.items()}
res["slice_values"] = s.tolist()
res["copy_values"] = ops["copy"].tolist()
res["plain"] = {"np.array": info(np.array(Z)), "np.asarray": info(np.asarray(Z))}
res["view_of_plain"] = info(np.arange(3).view(NamedArray))
res["shares_memory"] = {
    "slice": bool(np.shares_memory(Z, s)),
    "copy": bool(np.shares_memory(Z, ops["copy"])),
}
t = Z[2:5]
t.name = "renamed"
res["independent"] = {"z": Z.name, "slice": t.name}
cases = json.loads(__CASES__)
res["variations"] = []
for arr, name in cases:
    obj = NamedArray(np.array(arr), name)
    sl = obj[1:]
    cp = obj.copy()
    res["variations"].append({
        "name": obj.name,
        "slice_type": type(sl).__name__, "slice_name": getattr(sl, "name", None),
        "copy_type": type(cp).__name__, "copy_name": getattr(cp, "name", None),
    })
print("@@R@@" + json.dumps(res))
'''

MUTANTS = [
    (
        "__array_finalize__ never copies the name",
        "self.name = getattr(obj, 'name', \"no name\")",
        "pass",
    ),
    (
        "__array_finalize__ always resets the name to the default",
        "self.name = getattr(obj, 'name', \"no name\")",
        "self.name = \"no name\"",
    ),
    (
        "constructor ignores the name argument",
        "obj.name = name",
        "obj.name = \"no name\"",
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
    """Run a63 plus the probe in a fresh process; return the parsed results."""
    probe = PROBE.replace("__CASES__", repr(json.dumps(CASES)))
    program = "import numpy as np\n" + code + "\n" + probe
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
    """Assertions for exercise 63 (raises AssertionError if wrong)."""
    # What a63 itself prints.
    np.testing.assert_equal(r["printed"], [NAME])
    # The fixture.
    np.testing.assert_equal(
        r["fixture"],
        {"type": "NamedArray", "name": NAME, "values": list(range(10))},
    )
    # The name survives slicing, copying, reshaping and arithmetic.
    named = {"type": "NamedArray", "name": NAME}
    np.testing.assert_equal(
        r["ops"],
        {
            "slice": dict(named, shape=[3]),
            "step_slice": dict(named, shape=[5]),
            "copy": dict(named, shape=[10]),
            "reshape": dict(named, shape=[2, 5]),
            "ufunc": dict(named, shape=[10]),
        },
    )
    np.testing.assert_allclose(r["slice_values"], [2, 3, 4], rtol=0, atol=TOL)
    np.testing.assert_allclose(r["copy_values"], list(range(10)), rtol=0, atol=TOL)
    # Boundaries: plain conversions lose the name, a plain view gets the default.
    plain = {"type": "ndarray", "name": None}
    np.testing.assert_equal(r["plain"], {"np.array": plain, "np.asarray": plain})
    np.testing.assert_equal(
        r["view_of_plain"], {"type": "NamedArray", "name": "no name"}
    )
    # A slice shares memory with Z, a copy does not.
    np.testing.assert_equal(r["shares_memory"], {"slice": True, "copy": False})
    # Each object owns its name: renaming a slice leaves Z alone.
    np.testing.assert_equal(r["independent"], {"z": NAME, "slice": "renamed"})
    # Five bounded variations.
    expected = [
        {
            "name": n,
            "slice_type": "NamedArray", "slice_name": n,
            "copy_type": "NamedArray", "copy_name": n,
        }
        for _, n in CASES
    ]
    np.testing.assert_equal(r["variations"], expected)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ktx", default=str(DEFAULT_KTX))
    args = parser.parse_args()

    code = extract_block(args.ktx, "a63")
    res = run_example(code)
    verify(res)  # an AssertionError here ends the script with a non-zero code
    print("PASS: a63 name survives slicing, copying, reshape and ufunc; "
          "5 variations hold")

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
                mutant_lines.append(
                    f"mutant '{label}': rejected (slice name = "
                    f"{bad['ops']['slice']['name']!r}, fixture name = "
                    f"{bad['fixture']['name']!r})"
                )
            else:
                sys.exit(f"FAIL: mutant '{label}' was NOT caught")
        print(f"PASS: mutant '{label}' is caught by the same check")

    ops = res["ops"]
    report = [
        "R44-T004 verification: NumPy exercise 63 (NamedArray)",
        f"Python: {sys.version.split()[0]}",
        f"NumPy:  {np.__version__}",
        f"Source: {Path(args.ktx).name}, block a63",
        "",
        "Invariant: __array_finalize__ copies the name from the source array, so a",
        "view, slice, copy, reshape or ufunc result of a NamedArray is a NamedArray",
        "with the same name. Plain conversions (np.array, np.asarray) lose it.",
        "",
        f"Input: Z = NamedArray(np.arange(10), {NAME!r})",
        "Operation        expected name   actual name   actual type",
        f"Z[2:5]           {NAME}      {ops['slice']['name']}      {ops['slice']['type']}",
        f"Z[::2]           {NAME}      {ops['step_slice']['name']}      {ops['step_slice']['type']}",
        f"Z.copy()         {NAME}      {ops['copy']['name']}      {ops['copy']['type']}",
        f"Z.reshape(2,5)   {NAME}      {ops['reshape']['name']}      {ops['reshape']['type']}",
        f"Z + 1            {NAME}      {ops['ufunc']['name']}      {ops['ufunc']['type']}",
        f"np.array(Z)      None            {res['plain']['np.array']['name']}      {res['plain']['np.array']['type']}",
        f"np.asarray(Z)    None            {res['plain']['np.asarray']['name']}      {res['plain']['np.asarray']['type']}",
        f"plain.view(NamedArray).name: expected 'no name', actual {res['view_of_plain']['name']!r}",
        f"shares memory with Z: slice {res['shares_memory']['slice']}, copy {res['shares_memory']['copy']}",
        f"rename slice -> Z.name stays {res['independent']['z']!r}, slice is {res['independent']['slice']!r}",
        "",
        "Variations (name must survive obj[1:] and obj.copy()):",
    ]
    for (arr, n), v in zip(CASES, res["variations"]):
        report.append(
            f"  name={n!r}: slice {v['slice_type']}/{v['slice_name']!r}, "
            f"copy {v['copy_type']}/{v['copy_name']!r}"
        )
    report += ["", "Mutants:"] + mutant_lines
    (HERE / "verification.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("Saved work/R44-T004/verification.txt")


if __name__ == "__main__":
    main()
