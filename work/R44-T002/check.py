import numpy as np
import sys

np.random.seed(42)
A = np.random.random((3, 3, 3))
B = np.random.random((3, 3))

# --- CORRECT IMPLEMENTATION ---
R_correct = np.tensordot(A, B, axes=([0, 2], [0, 1]))
R_manual = np.zeros(3)
for i in range(3):
    R_manual += np.dot(A[i], B[i])

np.testing.assert_allclose(R_correct, R_manual)
print("✅ Correct implementation passed!")

# --- MUTANT TEST (Wrong axes) ---
R_mutant = np.tensordot(A, B, axes=([1, 2], [0, 1]))

try:
    np.testing.assert_allclose(R_mutant, R_manual)
    print("❌ ERROR: Mutant passed!")
    sys.exit(1)
except AssertionError:
    print("✅ Mutant failed as expected (caught incorrect result shape).")

with open("work/R44-T002/verification.txt", "w") as f:
    f.write(f"Python: {sys.version}\nNumPy: {np.__version__}\n\n")
    f.write(f"Expected (Manual Loop):\n{R_manual}\n\n")
    f.write(f"Actual (Tensordot):\n{R_correct}\n\n")
    f.write("Boundary: axes=([0, 2], [0, 1]) sums over the p matrices (axis 0) and contracts A's columns with B's rows.")
