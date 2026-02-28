import unittest
import numpy as np
from engine import get_lookup_table, metropolis_step

class TestIsingSimulation(unittest.TestCase):

    def test_lookup_table_physics(self):
        """
        Test if the physics (Boltzmann distribution) makes sense.
        """
        # Case 1: High Temperature (T = 1000)
        # Probability of flipping should be close to 1.0 (Random chaos)
        lookup_hot = get_lookup_table(T=1000.0)
        # Check an energy increase case (index > 8)
        # dE = 4 (index 4 + 8 = 12)
        prob_hot = lookup_hot[12] 
        self.assertAlmostEqual(prob_hot, 1.0, places=1, msg="At high T, probability should be ~1")

        # Case 2: Low Temperature (T = 0.1)
        # Probability of increasing energy should be close to 0.0 (Frozen)
        lookup_cold = get_lookup_table(T=0.1)
        prob_cold = lookup_cold[12]
        self.assertAlmostEqual(prob_cold, 0.0, places=1, msg="At low T, probability should be ~0")

    def test_grid_integrity(self):
        """
        Test if the grid shape remains constant after a step.
        """
        N = 50
        grid = np.ones((N, N), dtype=np.int8)
        lookup = get_lookup_table(T=2.27)
        
        # Run one step
        new_grid = metropolis_step(grid, lookup)
        
        # Check shape
        self.assertEqual(new_grid.shape, (N, N), "Grid shape should not change")
        
        # Check values are still only -1 or 1
        unique_values = np.unique(new_grid)
        for val in unique_values:
            self.assertIn(val, [-1, 1], "Grid should only contain spins -1 and 1")

    def test_performance_sanity(self):
        """
        Ensure the function runs without errors on a small grid.
        """
        grid = np.random.choice([1, -1], size=(10, 10)).astype(np.int8)
        lookup = get_lookup_table(T=2.0)
        try:
            metropolis_step(grid, lookup)
        except Exception as e:
            self.fail(f"Simulation crashed with error: {e}")

if __name__ == '__main__':
    unittest.main()