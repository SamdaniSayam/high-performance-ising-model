import numpy as np
import numba
import time
import cProfile
import pstats
import io

try:
    from line_profiler import profile as lp_profile
except ImportError:
    def lp_profile(func):
        return func

# 1. Base Numba 
@numba.njit
def sweep_base(grid, T):
    N, M = grid.shape
    for _ in range(N * M):
        i = np.random.randint(0, N)
        j = np.random.randint(0, M)
        spin = grid[i, j]
        neighbor_sum = (
            grid[(i - 1) % N, j] + 
            grid[(i + 1) % N, j] + 
            grid[i, (j - 1) % M] + 
            grid[i, (j + 1) % M]
        )
        dE = 2 * spin * neighbor_sum
        if dE < 0:
            grid[i, j] = -spin
        else:
            if np.random.rand() < np.exp(-dE / T):
                grid[i, j] = -spin
    return grid

# 2. Optimized Numba from ising_2d
from ising_2d import sweep_optimized, precompute_exp

@lp_profile
def run_base(size, sweeps, T):
    grid = np.random.choice(np.array([-1, 1], dtype=np.int32), size=(size, size))
    sweep_base(grid, T) # Warmup
    
    start = time.perf_counter()
    for _ in range(sweeps):
        sweep_base(grid, T)
    end = time.perf_counter()
    return end - start

@lp_profile
def run_optimized(size, sweeps, T):
    grid = np.random.choice(np.array([-1, 1], dtype=np.int32), size=(size, size))
    exp_vals = precompute_exp(T)
    sweep_optimized(grid, exp_vals) # Warmup
    
    start = time.perf_counter()
    for _ in range(sweeps):
        sweep_optimized(grid, exp_vals)
    end = time.perf_counter()
    return end - start

def benchmark():
    SIZE = 500
    SWEEPS = 200
    T = 2.269
    
    print(f"Benchmarking 2D Ising Model ({SIZE}x{SIZE} grid, {SWEEPS} sweeps)")
    print("-" * 60)
    
    # 1. Base test
    time_base = run_base(SIZE, SWEEPS, T)
    base_iters = (SWEEPS * SIZE * SIZE) / time_base
    print(f"Base @njit:      {time_base:.4f} sec | {base_iters/1e6:.1f} M iter/sec")
    
    # 2. Optimized Loop Lookup + Parallel
    time_opt = run_optimized(SIZE, SWEEPS, T)
    opt_iters = (SWEEPS * SIZE * SIZE) / time_opt
    speedup = time_base / time_opt
    print(f"Optimized @njit: {time_opt:.4f} sec | {opt_iters/1e6:.1f} M iter/sec")
    print(f"=> Performance Speedup: {speedup:.2f}x!\n")
    
    print("-" * 60)
    print("Running cProfile on Optimized Function (Python Overhead)...")
    pr = cProfile.Profile()
    pr.enable()
    run_optimized(SIZE, 100, T)
    pr.disable()
    
    s = io.StringIO()
    ps = pstats.Stats(pr, stream=s).sort_stats(pstats.SortKey.CUMULATIVE)
    ps.print_stats(5)
    print(s.getvalue())
    
    print("To trace line_profiler memory, install and run:")
    print("$ pip install line_profiler")
    print("$ kernprof -v -l benchmark.py")

if __name__ == "__main__":
    benchmark()
