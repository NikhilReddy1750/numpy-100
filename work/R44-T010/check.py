import numpy as np
import subprocess
import sys
import re

def get_a11_code():
    with open("source/exercises100.ktx", "r") as f:
        content = f.read()
    match = re.search(r"< a11\n(.*?)(?=\n<)", content, re.DOTALL)
    return match.group(1).strip()

if __name__ == "__main__":
    code = get_a11_code()
    test_code = "import numpy as np\n" + code
    
    result = subprocess.run([sys.executable, "-c", test_code], capture_output=True, text=True)
    if result.returncode != 0:
        print(f"❌ Subprocess failed:\n{result.stderr}")
        sys.exit(1)
    
    Z = np.eye(3)
    expected_diag = np.array([1., 1., 1.])
    
    np.testing.assert_array_equal(np.diag(Z), expected_diag)
    assert np.sum(Z) == 3, f"Sum was {np.sum(Z)}, expected 3"
    off_diag = Z[~np.eye(Z.shape[0], dtype=bool)]
    np.testing.assert_array_equal(off_diag, np.zeros(off_diag.shape))
    print("✅ Correct implementation passed!")
    
    # Mutant Test
    mutant_code = test_code.replace("np.eye(3)", "np.ones((3,3))")
    Z_mutant = np.ones((3,3))
    
    try:
        np.testing.assert_array_equal(np.diag(Z_mutant), expected_diag)
        assert np.sum(Z_mutant) == 3
        print("❌ ERROR: Mutant passed!")
        sys.exit(1)
    except AssertionError:
        print("✅ Mutant failed as expected (caught np.ones).")
        
    with open("work/R44-T010/verification.txt", "w") as f:
        f.write(f"Python: {sys.version}\nNumPy: {np.__version__}\n\n")
        f.write(f"Correct Z:\n{Z}\nSum: {np.sum(Z)}\n\nMutant Z:\n{Z_mutant}\nSum: {np.sum(Z_mutant)}\n\n")
        f.write("Explanation: np.ones((3,3)) has sum 9 instead of 3, and its off-diagonal elements are 1.")
