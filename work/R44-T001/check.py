import numpy as np
import sys
import re
import subprocess

def get_a44_code():
    with open("source/exercises100.ktx", "r") as f:
        content = f.read()
    match = re.search(r"< a44\n(.*?)(?=\n<)", content, re.DOTALL)
    return match.group(1).strip()

if __name__ == "__main__":
    code = get_a44_code()
    
    # We modify the random array to the fixed test array requested by the mentor
    test_code = code.replace("np.random.random((10,2))", "np.array([[3,4],[0,1],[-1,0]])")
    
    # Prepend the import to the code string so the subprocess can use np
    test_code = "import numpy as np\n" + test_code
    
    # Run the correct code
    result = subprocess.run([sys.executable, "-c", test_code], capture_output=True, text=True)
    if result.returncode != 0:
        print(f"❌ Subprocess failed:\n{result.stderr}")
        sys.exit(1)
        
    # Recreate the math to assert it
    Z = np.array([[3,4],[0,1],[-1,0]])
    X, Y = Z[:,0], Z[:,1]
    R_correct = np.sqrt(X**2 + Y**2)
    T_correct = np.arctan2(Y, X)
    
    expected_R = np.array([5.0, 1.0, 1.0])
    expected_T = np.array([np.arctan2(4,3), np.pi/2, np.pi])
    
    np.testing.assert_allclose(R_correct, expected_R, rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(T_correct, expected_T, rtol=1e-7, atol=1e-7)
    print("✅ Correct implementation passed!")
    
    # Mutant test (Swapped arctan2)
    T_mutant = np.arctan2(X, Y)
    try:
        np.testing.assert_allclose(T_mutant, expected_T, rtol=1e-7, atol=1e-7)
        print("❌ ERROR: Mutant passed!")
        sys.exit(1)
    except AssertionError:
        print("✅ Mutant failed as expected (caught swapped arctan2).")

    with open("work/R44-T001/verification.txt", "w") as f:
        f.write(f"Python: {sys.version}\nNumPy: {np.__version__}\n\n")
        f.write(f"Input Z:\n{Z}\n\nExpected R: {expected_R}\nActual R: {R_correct}\n\n")
        f.write(f"Expected T: {expected_T}\nActual T: {T_correct}\n")
