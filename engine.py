import numpy as np
import numba
import time

# ---------------------------------------------------------
# OPTIMIZATION 1: The Lookup Table
# We map the 5 possible energy states to a pre-calculated array.
# This prevents calculating 'exp()' inside the heavy loop.
# ---------------------------------------------------------
@numba.njit(cache=True)
def get_lookup_table(T):
    # Possible dE values: -8, -4, 0, 4, 8
    # We map them to indices 0..16 to avoid negative index errors.
    # index = dE + 8
    lookup = np.zeros(17, dtype=np.float64)
    
    for dE in range(-8, 9, 4): # -8, -4, 0, 4, 8
        if dE <= 0:
            lookup[dE + 8] = 1.0  # Flip immediately if energy decreases
        else:
            lookup[dE + 8] = np.exp(-dE / T) # Boltzmann probability
    return lookup

# ---------------------------------------------------------
# OPTIMIZATION 2: The Core Solver
# Uses "Checkerboard Decomposition" to allow Multithreading.
# Uses "Strided Loops" to avoid if-statements.
# ---------------------------------------------------------
@numba.njit(parallel=True, fastmath=True) # <--- ENABLE PARALLELISM & FAST MATH
def metropolis_step(grid, lookup):
    N, M = grid.shape
    
    # -----------------------------------------------------
    # PHASE 1: RED SQUARES (Even sum of coordinates)
    # We update all "Red" pixels. They only touch "Black" pixels.
    # Since Black pixels don't change in this phase, Red pixels
    # don't affect each other -> Perfect Parallelism.
    # -----------------------------------------------------
    for i in numba.prange(N):
        # LOGIC:
        # If row 'i' is even (0,2..), Red starts at 0 (0,0), (0,2)...
        # If row 'i' is odd (1,3..), Red starts at 1 (1,1), (1,3)...
        start_col = i % 2 
        
        # STRIDED LOOP: step=2. Skips the "if (i+j)%2" check entirely!
        for j in range(start_col, M, 2):
            
            # 1. Sum Neighbors (Periodic Boundary Conditions)
            # Using bitwise logic or raw modulo. Modulo is fine here.
            # We access the grid directly (Stack memory), no list allocation.
            n_sum = (grid[(i - 1) % N, j] + 
                     grid[(i + 1) % N, j] + 
                     grid[i, (j - 1) % M] + 
                     grid[i, (j + 1) % M])
            
            # 2. Calculate Energy Change (dE)
            spin = grid[i, j]
            dE = 2 * spin * n_sum
            
            # 3. Metropolis Decision (using Lookup Table)
            # If dE is -8, index is 0. If dE is +8, index is 16.
            if np.random.random() < lookup[dE + 8]:
                grid[i, j] = -spin

    # -----------------------------------------------------
    # PHASE 2: BLACK SQUARES (Odd sum of coordinates)
    # Now we update "Black" pixels using the NEW Red values.
    # -----------------------------------------------------
    for i in numba.prange(N):
        # If row 'i' is even, Black starts at 1.
        # If row 'i' is odd, Black starts at 0.
        start_col = (i + 1) % 2 
        
        for j in range(start_col, M, 2):
            n_sum = (grid[(i - 1) % N, j] + 
                     grid[(i + 1) % N, j] + 
                     grid[i, (j - 1) % M] + 
                     grid[i, (j + 1) % M])
            
            spin = grid[i, j]
            dE = 2 * spin * n_sum
            
            if np.random.random() < lookup[dE + 8]:
                grid[i, j] = -spin
                
    return grid

# ---------------------------------------------------------
# The Wrapper (Main Interface)
# ---------------------------------------------------------
def run_simulation():
    # Setup
    SIZE = 1000  # Massive grid (1 Million pixels)
    TEMP = 2.269 # Critical temperature (Curie point)
    STEPS = 100
    
    # 1. Initialize Grid (Random Spins -1 or 1)
    # Use int8 to save memory (we only need -1 and 1)
    grid = np.random.choice(np.array([-1, 1], dtype=np.int8), size=(SIZE, SIZE))
    
    # 2. Precompute Physics (The "Architect" move)
    lookup_table = get_lookup_table(TEMP)
    
    # 3. Compilation / Warmup (Numba needs to compile once)
    print("Compiling JIT Code...")
    start_compile = time.time()
    metropolis_step(grid, lookup_table)
    print(f"Compilation finished in {time.time() - start_compile:.2f}s")
    
    # 4. The Benchmark
    print(f"Running Simulation on {SIZE}x{SIZE} grid for {STEPS} frames...")
    start_time = time.time()
    
    for _ in range(STEPS):
        metropolis_step(grid, lookup_table)
        
    end_time = time.time()
    
    # 5. Results
    total_time = end_time - start_time
    fps = STEPS / total_time
    mc_steps = (SIZE * SIZE) * STEPS
    mcups = (mc_steps / total_time) / 1_000_000 # Million Updates Per Second
    
    print(f"\n--- PERFORMANCE REPORT ---")
    print(f"Total Time: {total_time:.4f} seconds")
    print(f"FPS: {fps:.2f}")
    print(f"Speed: {mcups:.2f} Million spin-flips per second")

if __name__ == "__main__":
    run_simulation()