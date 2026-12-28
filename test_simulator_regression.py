"""Offline regression tests for the board physics simulator."""

import unittest
from unittest.mock import patch

import numpy as np

import simulator


class SimulatorRegressionTests(unittest.TestCase):
    def test_gravity_preserves_obstacles_and_separates_segments(self):
        board = np.zeros((simulator.ROWS, simulator.COLS), dtype=int)
        board[:, 0] = [1, 0, -1, 2, 0, 3, -1, 4, 0]
        original = board.copy()
        result = simulator._apply_gravity(board)
        np.testing.assert_array_equal(result[:, 0], [0, 1, -1, 0, 2, 3, -1, 0, 4])
        np.testing.assert_array_equal(board, original)

    def test_history_describes_removed_matches(self):
        board = np.zeros((simulator.ROWS, simulator.COLS), dtype=int)
        board[-1, :3] = 1
        with patch.object(simulator, "_refill_top", side_effect=lambda value: value):
            result = simulator.simulate_cascade(board)
        self.assertEqual(result["step_histories"][0]["cells"],
                         {(simulator.ROWS - 1, c) for c in range(3)})
        self.assertEqual(result["step_scores"], [300, 0])

    def test_zero_and_negative_step_limits(self):
        board = np.zeros((simulator.ROWS, simulator.COLS), dtype=int)
        result = simulator.simulate_cascade(board, max_steps=0)
        self.assertEqual(result["total_steps"], 0)
        self.assertEqual(result["step_histories"], [])
        np.testing.assert_array_equal(result["final_board"], board)
        with self.assertRaises(ValueError):
            simulator.simulate_cascade(board, max_steps=-1)


if __name__ == "__main__":
    unittest.main()
