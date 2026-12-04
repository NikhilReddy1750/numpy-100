import numpy as np
import sys

# Define the problem sizes
p = 3
n = 2

# Create p matrices of shape (n, n) and p vectors of shape (n, 1)
A = np.arange(p * n * n).reshape(p, n, n)
V = np.arange(p * n).reshape(p, n, 1)

# --- CORRECT IMPLEMENTATION ---
# np.tensordot sums over the specified axes. 
# We want to multiply A(p, n, n) with V(p, n, 1) and sum over the p axis (axis 0)
R_correct = np.tensordot(A, V, axes=([0, 2], [0, 1]))

# Manual loop to verify the boundary logic
R_manual = np.zeros((n, 1))
for i in range(p):
    R_manual += np.dot(A[i], V[i])

# Assertions
np.testing.assert_allclose(R_correct, R_manual)
print("✅ Correct implementation passed! Result shape:", R_correct.shape)

# --- MUTANT TEST (Wrong axes) ---
# If we swap the axes incorrectly, it will crash or produce the wrong shape
try:
    # Incorrect: Trying to sum over axis 1 and 2 instead
    R_mutant = np.tensordot(A, V, axes=([1, 2], [0, 1]))
    print("❌ ERROR: Mutant passed! (Or it didn't crash when it should have)")
    sys.exit(1)
except ValueError as e:
    print("✅ Mutant failed as expected (caught shape mismatch).")

# Save results
with open("work/R44-T002/verification.txt", "w") as f:
    f.write(f"Python: {sys.version}\nNumPy: {np.__version__}\n\n")
    f.write(f"Expected Result (Manual):\n{R_manual}\n\n")
    f.write(f"Actual Result (Tensordot):\n{R_correct}\n\n")
    f.write("Boundary explanation: We must sum over axis 0 for both arrays, and align axis 2 of A with axis 1 of V.")
