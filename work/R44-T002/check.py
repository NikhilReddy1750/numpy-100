import numpy as np
import sys

np.random.seed(42)

# Exact shapes from the exercise description: p=3, n=3
p, n = 3, 3
A = np.random.random((p, n, n))  # Set of p matrices, shape (3, 3, 3)
V = np.random.random((p, n, 1))  # Set of p vectors, shape (3, 3, 1)

# --- CORRECT IMPLEMENTATION ---
# We want to multiply each (n,n) matrix with its (n,1) vector, and sum the p results.
# axes=([0, 2], [0, 1]) means:
# Sum over axis 0 (the p dimension) for both.
# Contract axis 2 of A (columns) with axis 1 of V (rows).
R_correct = np.tensordot(A, V, axes=([0, 2], [0, 1]))

# Manual loop to verify the boundary logic
R_manual = np.zeros((n, 1))
for i in range(p):
    R_manual += np.dot(A[i], V[i])

# Assertions
np.testing.assert_allclose(R_correct, R_manual)
print("✅ Correct implementation passed! Result shape:", R_correct.shape)

# --- MUTANT TEST (Wrong axes) ---
# If we swap the axes incorrectly, it will produce a wrong shape or crash.
try:
    R_mutant = np.tensordot(A, V, axes=([1, 2], [0, 1]))
    np.testing.assert_allclose(R_mutant, R_manual)
    print("❌ ERROR: Mutant passed! The test is broken.")
    sys.exit(1)
except (ValueError, AssertionError):
    print("✅ Mutant failed as expected (caught wrong axis alignment).")

with open("work/R44-T002/verification.txt", "w") as f:
    f.write(f"Python: {sys.version}\nNumPy: {np.__version__}\n\n")
    f.write(f"Expected (Manual):\n{R_manual}\n\nActual (Tensordot):\n{R_correct}\n\n")
    f.write("Boundary: axes=([0, 2], [0, 1]) sums over the p matrices and contracts A's columns with V's rows.")
