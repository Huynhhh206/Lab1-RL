"""Kiem thu StateDiscretizer (src/mdp/discretization.py)."""
import unittest

import numpy as np

from src.mdp.discretization import StateDiscretizer


class TestDiscretizer(unittest.TestCase):
    def setUp(self):
        self.d = StateDiscretizer(low=[0.0, -1.0], high=[10.0, 1.0], bins=[5, 4])

    def test_bin_index_inside_range(self):
        # chieu 0: do rong bin = 2 -> 3.0 thuoc bin 1; chieu 1: do rong 0.5 -> 0.25 thuoc bin 2
        self.assertEqual(self.d.discretize([3.0, 0.25]), (1, 2))

    def test_lower_and_upper_bounds(self):
        self.assertEqual(self.d.discretize([0.0, -1.0]), (0, 0))
        self.assertEqual(self.d.discretize([10.0, 1.0]), (4, 3))

    def test_values_outside_range_are_clipped(self):
        self.assertEqual(self.d.discretize([-100.0, -100.0]), (0, 0))
        self.assertEqual(self.d.discretize([100.0, 100.0]), (4, 3))

    def test_bin_indices_always_valid(self):
        rng = np.random.default_rng(0)
        for _ in range(500):
            state = rng.uniform(-20, 20, size=2)
            idx = self.d.discretize(state)
            self.assertTrue(0 <= idx[0] < 5 and 0 <= idx[1] < 4)

    def test_state_id_is_unique_and_in_range(self):
        ids = set()
        for x in np.linspace(0.1, 9.9, 5):
            for v in np.linspace(-0.9, 0.9, 4):
                state_id = self.d.state_to_id([x, v])
                self.assertTrue(0 <= state_id < 20)
                ids.add(state_id)
        self.assertEqual(len(ids), 20)  # 5 x 4 o khac nhau -> 20 id khac nhau

    def test_state_id_roundtrip(self):
        state_id = self.d.state_to_id([3.0, 0.25])
        self.assertEqual(tuple(int(i) for i in np.unravel_index(state_id, (5, 4))), (1, 2))

    def test_single_bin_dimension(self):
        d = StateDiscretizer([0.0], [1.0], [1])
        self.assertEqual(d.discretize([0.7]), (0,))
        self.assertEqual(d.state_to_id([0.7]), 0)

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            StateDiscretizer([0, 0], [1], [2, 2])  # lech kich thuoc
        with self.assertRaises(ValueError):
            StateDiscretizer([0.0], [0.0], [2])  # high <= low
        with self.assertRaises(ValueError):
            StateDiscretizer([0.0], [1.0], [0])  # bins <= 0
        with self.assertRaises(ValueError):
            StateDiscretizer([0.0], [1.0], [2.5])  # bins khong nguyen
        with self.assertRaises(ValueError):
            StateDiscretizer([0.0], [np.inf], [2])  # khong huu han

    def test_invalid_state(self):
        with self.assertRaises(ValueError):
            self.d.discretize([1.0])  # sai so chieu
        with self.assertRaises(ValueError):
            self.d.discretize([np.nan, 0.0])
        with self.assertRaises(ValueError):
            self.d.discretize([np.inf, 0.0])

    def test_matches_env_configs(self):
        from src.mdp.model_estimation import ENV_CONFIGS

        for name, cfg in ENV_CONFIGS.items():
            d = StateDiscretizer(cfg["low"], cfg["high"], cfg["bins"])
            n_states = int(np.prod(cfg["bins"]))
            mid = (np.array(cfg["low"]) + np.array(cfg["high"])) / 2
            self.assertTrue(0 <= d.state_to_id(mid) < n_states, name)


if __name__ == "__main__":
    unittest.main()
