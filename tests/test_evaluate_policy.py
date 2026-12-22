"""Kiem thu danh gia policy bang moi truong gia (khong can gymnasium)."""
import json
import os
import tempfile
import unittest

import numpy as np

from src.mdp import evaluate_policy as ev
from src.mdp.model_estimation import ENV_CONFIGS


class _ActionSpace:
    def __init__(self):
        self.rng = np.random.default_rng(0)

    def seed(self, seed):
        self.rng = np.random.default_rng(seed)

    def sample(self):
        return int(self.rng.integers(2))


class FakeCartPole:
    """Moi truong gia 4 chieu: episode dai 5 buoc neu action = 1, 3 buoc neu action = 0.
    Ket thuc bang truncated o buoc thu 5, bang terminated o buoc thu 3."""

    def __init__(self):
        self.action_space = _ActionSpace()
        self.reset_seeds = []
        self.actions = []

    def reset(self, seed=None):
        self.reset_seeds.append(seed)
        self.t = 0
        return np.zeros(4, dtype=np.float32), {}

    def step(self, action):
        self.actions.append(action)
        self.t += 1
        terminated = action == 0 and self.t >= 3
        truncated = self.t >= 5
        return np.zeros(4, dtype=np.float32), 1.0, terminated, truncated, {}

    def close(self):
        pass


def save_policy(tmp, env_key, action, label="value_iteration"):
    n_states = int(np.prod(ENV_CONFIGS[env_key]["bins"]))
    path = os.path.join(tmp, f"{env_key}_{label}_policy.npz")
    np.savez(path, policy=np.full(n_states, action), values=np.zeros(n_states))
    return path


class TestEvaluate(unittest.TestCase):
    def test_policy_actions_are_used_and_stats_correct(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = FakeCartPole()
            returns = ev.evaluate("cartpole", save_policy(tmp, "cartpole", 1), episodes=4, seed=10,
                                  env=env, data_dir=tmp, verbose=False)
            self.assertEqual(returns, [5.0] * 4)
            self.assertEqual(set(env.actions), {1})
            self.assertEqual(env.reset_seeds, [10, 11, 12, 13])  # seed + episode
            with open(os.path.join(tmp, "cartpole_eval_value_iteration.json"), encoding="utf-8") as f:
                report = json.load(f)
            self.assertEqual(report["mean_return"], 5.0)
            self.assertEqual(report["std_return"], 0.0)
            self.assertEqual(report["truncated_episodes"], 4)
            self.assertEqual(report["success_rate"], 1.0)  # CartPole: song du gioi han = thanh cong
            self.assertEqual(report["episodes"], 4)
            self.assertEqual(report["seed"], 10)
            self.assertEqual(len(report["episode_returns"]), 4)
            self.assertEqual(report["discretization"]["bins"], ENV_CONFIGS["cartpole"]["bins"])

    def test_bad_policy_has_zero_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            ev.evaluate("cartpole", save_policy(tmp, "cartpole", 0, "policy_iteration"), episodes=3,
                        seed=0, env=FakeCartPole(), data_dir=tmp, verbose=False)
            with open(os.path.join(tmp, "cartpole_eval_policy_iteration.json"), encoding="utf-8") as f:
                report = json.load(f)
            self.assertEqual(report["mean_return"], 3.0)
            self.assertEqual(report["terminated_episodes"], 3)
            self.assertEqual(report["success_rate"], 0.0)

    def test_policy_size_mismatch_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "cartpole_value_iteration_policy.npz")
            np.savez(path, policy=np.zeros(10, dtype=int), values=np.zeros(10))
            with self.assertRaises(ValueError):
                ev.evaluate("cartpole", path, episodes=1, env=FakeCartPole(), data_dir=tmp, verbose=False)

    def test_random_agent_reproducible_with_same_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = ev.evaluate_random("cartpole", 6, seed=5, env=FakeCartPole(), data_dir=tmp, verbose=False)
            b = ev.evaluate_random("cartpole", 6, seed=5, env=FakeCartPole(), data_dir=tmp, verbose=False)
            self.assertEqual(a, b)
            self.assertTrue(os.path.exists(os.path.join(tmp, "cartpole_eval_random.json")))

    def test_label_from_policy_path(self):
        self.assertEqual(ev.label_from_policy_path(
            "cartpole", "results/models/cartpole_value_iteration_policy.npz"), "value_iteration")
        self.assertEqual(ev.label_from_policy_path("cartpole", "x/custom.npz"), "custom")

    def test_no_save_option(self):
        with tempfile.TemporaryDirectory() as tmp:
            ev.evaluate_random("cartpole", 2, seed=0, env=FakeCartPole(), data_dir=tmp,
                               save=False, verbose=False)
            self.assertEqual(os.listdir(tmp), [])


@unittest.skipUnless(__import__("importlib").util.find_spec("gymnasium"), "can cai gymnasium")
class TestWithRealGymnasium(unittest.TestCase):
    def test_real_cartpole_random_eval(self):
        with tempfile.TemporaryDirectory() as tmp:
            returns = ev.evaluate_random("cartpole", 3, seed=1, data_dir=tmp, verbose=False)
            self.assertEqual(len(returns), 3)
            self.assertTrue(all(1 <= r <= 500 for r in returns))


if __name__ == "__main__":
    unittest.main()
