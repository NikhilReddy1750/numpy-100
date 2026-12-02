import numpy as np

def correct():
    Z = np.eye(3)
    return Z

def mutant():
    Z = np.ones((3, 3))
    return Z

if __name__ == "__main__":
    expected = np.array([[1., 0., 0.],
                         [0., 1., 0.],
                         [0., 0., 1.]])
    c = correct()
    m = mutant()
    assert np.array_equal(c, expected), "Correct solution failed"
    assert not np.array_equal(m, expected), "Mutant was not caught"
    print("check passed: correct code matches, mutant is caught")
