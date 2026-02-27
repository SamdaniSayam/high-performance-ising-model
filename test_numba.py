import numpy as np
import numba

@numba.njit
def test():
    N, M = 10, 10
    rand_vals = np.random.rand(N, M)
    return rand_vals

test()
print("Success")
