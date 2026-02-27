import numpy as np
import numba
import time

@numba.njit
def precompute_exp(T):
    # neighbor_sum can be -4, -2, 0, 2, 4. 
    # To map to indices 0-8 linearly: index = neighbor_sum + 4
    # The minimum index is -4 + 4 = 0, maximum is 4 + 4 = 8
    # We only care when dE > 0.
    # dE = +2 * (+1) * (sum) -> dE = 2 * sum
    # dE = +2 * (-1) * (sum) -> dE = -2 * sum
    
    # Actually, we can just make a massive lookup table for all possible values of
    # dE = 2 * spin * neighbor_sum
    # Since spin is +/- 1 and neighbor_sum is [-4, -2, 0, 2, 4]
    # dE can be: -8, -4, 0, 4, 8
    # Let's map this directly to avoid if statements!
    
    exp_vals = np.zeros(17, dtype=np.float64) # -8 to 8 mapped to 0 to 16 (+8)
    
    for dE_val in range(-8, 9, 4): # -8, -4, 0, 4, 8
        if dE_val <= 0:
            exp_vals[dE_val + 8] = 1.0 # Always flip if dE <= 0
        else:
            exp_vals[dE_val + 8] = np.exp(-dE_val / T)
            
    return exp_vals

@numba.njit
def sweep_optimized(grid, exp_vals):
    N, M = grid.shape
    
    # Pass 1: Even cells (Red)
    # i%2 gives 0 for even rows. If row is even, start at 0. If row is odd, start at 1.
    for i in numba.prange(N):
        start_j = i % 2
        for j in range(start_j, M, 2):
            spin = grid[i, j]
            neighbor_sum = (
                grid[(i - 1) % N, j] + 
                grid[(i + 1) % N, j] + 
                grid[i, (j - 1) % M] + 
                grid[i, (j + 1) % M]
            )
            
            dE = 2 * spin * neighbor_sum
            prob = exp_vals[dE + 8]
            
            if np.random.rand() < prob:
                grid[i, j] = -spin

    # Pass 2: Odd cells (Black)
    # If row is even, start at 1. If row is odd, start at 0.
    for i in numba.prange(N):
        start_j = (i + 1) % 2
        for j in range(start_j, M, 2):
            spin = grid[i, j]
            neighbor_sum = (
                grid[(i - 1) % N, j] + 
                grid[(i + 1) % N, j] + 
                grid[i, (j - 1) % M] + 
                grid[i, (j + 1) % M]
            )
            
            dE = 2 * spin * neighbor_sum
            prob = exp_vals[dE + 8]
            
            if np.random.rand() < prob:
                grid[i, j] = -spin
                    
    return grid

# This is the wrapper function to be called from outside
def optimized_step(grid, T):
    exp_vals = precompute_exp(T)
    sweep_optimized(grid, exp_vals)
    return grid

def profile():
    size = 400
    T = 2.0
    num_sweeps = 500
    
    grid = np.random.choice(np.array([-1, 1], dtype=np.int32), size=(size, size))
    
    print("Warming up optimized JIT...")
    exp_vals = precompute_exp(T)
    sweep_optimized(grid, exp_vals)
    
    print(f"Running profile: {size}x{size} grid, {num_sweeps} sweeps")
    start = time.perf_counter()
    for _ in range(num_sweeps):
        sweep_optimized(grid, exp_vals)
    end = time.perf_counter()
    
    elapsed = end - start
    sweeps_per_sec = num_sweeps / elapsed
    iterations_per_sec = sweeps_per_sec * size * size
    
    print(f"Elapsed Time: {elapsed:.4f} seconds")
    print(f"Sweeps/sec: {sweeps_per_sec:.2f}")
    print(f"Iterations/sec (Spin flips/sec): {iterations_per_sec / 1e6:.2f} Million")

if __name__ == "__main__":
    profile()
