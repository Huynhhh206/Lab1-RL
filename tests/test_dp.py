"""Kiem thu Value Iteration / Policy Iteration tren MDP nho co dap an biet truoc."""
import json
import os
import tempfile
import unittest

import numpy as np

from src.mdp import policy_iteration as pi_mod
from src.mdp import value_iteration as vi_mod


def make_model(rows, n_states, n_actions, env="toy", gamma=0.9):
    """rows: (state, action, next_state, prob, reward, done)."""
    return {
        "environment": env, "bins": [n_states], "n_states": n_states,
        "n_actions": n_actions, "gamma": gamma, "total_samples": 0,
        "observed_state_action_pairs": 0,
        "transitions": [
            {"state": s, "action": a, "next_state": ns, "probability": p,
             "reward": r, "done": d, "count": 1}
            for s, a, ns, p, r, d in rows
        ],
    }


def chain_model():
    """3 state, 2 action. Action 1 = tien (state 0->1->2 roi done), action 0 = o lai.
    Reward chi nhan khi di vao dich: (1, action 1) -> done, reward 10.
    Policy toi uu: action 1 o state 0 va 1."""
    rows = []
    for s in range(3):
        rows.append((s, 0, s, 1.0, 0.0, False))      # o lai
    rows.append((0, 1, 1, 1.0, 0.0, False))
    rows.append((1, 1, 2, 1.0, 10.0, True))
    rows.append((2, 1, 2, 1.0, 0.0, False))
    return make_model(rows, 3, 2)


class TestGreedyAction(unittest.TestCase):
    def test_picks_max(self):
        self.assertEqual(vi_mod.greedy_action([1.0, 3.0, 2.0]), 1)

    def test_tie_prefers_lowest_index_without_current(self):
        self.assertEqual(vi_mod.greedy_action([2.0, 2.0 + 1e-13]), 0)

    def test_tie_keeps_current_action(self):
        self.assertEqual(vi_mod.greedy_action([2.0, 2.0 + 1e-13], current=1), 1)

    def test_real_improvement_overrides_current(self):
        self.assertEqual(vi_mod.greedy_action([1.0, 2.0], current=0), 1)


class TestValueAndPolicyIteration(unittest.TestCase):
    def test_value_iteration_known_solution(self):
        policy, values, history, iters = vi_mod.value_iteration(chain_model(), gamma=0.9, theta=1e-10)
        self.assertEqual(policy[0], 1)
        self.assertEqual(policy[1], 1)
        self.assertAlmostEqual(values[1], 10.0, places=6)          # 10, done -> khong cong don
        self.assertAlmostEqual(values[0], 0.9 * 10.0, places=6)    # gamma * V(1)
        self.assertGreater(iters, 0)
        self.assertLess(history[-1], 1e-10)

    def test_done_transition_does_not_bootstrap(self):
        # Mot state, mot action, done=True reward 1 -> V = 1 (khong phai 1/(1-gamma))
        model = make_model([(0, 0, 0, 1.0, 1.0, True)], 1, 1)
        _, values, _, _ = vi_mod.value_iteration(model, gamma=0.9)
        self.assertAlmostEqual(values[0], 1.0)

    def test_self_loop_not_done_accumulates(self):
        model = make_model([(0, 0, 0, 1.0, 1.0, False)], 1, 1)
        _, values, _, _ = vi_mod.value_iteration(model, gamma=0.9, theta=1e-12)
        self.assertAlmostEqual(values[0], 10.0, places=4)  # 1/(1-0.9)

    def test_stochastic_transition_expectation(self):
        rows = [
            (0, 0, 1, 0.5, 0.0, False), (0, 0, 2, 0.5, 0.0, False),
            (1, 0, 1, 1.0, 2.0, True), (2, 0, 2, 1.0, 4.0, True),
        ]
        _, values, _, _ = vi_mod.value_iteration(make_model(rows, 3, 1), gamma=1.0, theta=1e-12)
        self.assertAlmostEqual(values[0], 3.0)

    def test_policy_iteration_matches_value_iteration(self):
        model = chain_model()
        p_vi, v_vi, _, _ = vi_mod.value_iteration(model, gamma=0.9, theta=1e-10)
        info = {}
        p_pi, v_pi, _, iters = pi_mod.policy_iteration(model, gamma=0.9, theta=1e-10, info=info)
        np.testing.assert_array_equal(p_vi, p_pi)
        np.testing.assert_allclose(v_vi, v_pi, atol=1e-6)
        self.assertEqual(info["policy_changes"][-1], 0)
        self.assertEqual(len(info["policy_changes"]), iters)
        self.assertGreater(info["sweeps"], 0)

    def test_policy_iteration_terminates_with_exact_ties(self):
        # Hai action hoan toan tuong duong o moi state: PI phai dung ngay, khong lat qua lat lai.
        rows = [(s, a, s, 1.0, 1.0, False) for s in range(4) for a in range(2)]
        info = {}
        _, _, _, iters = pi_mod.policy_iteration(make_model(rows, 4, 2), gamma=0.9, info=info)
        self.assertLessEqual(iters, 2)
        self.assertEqual(info["policy_changes"][-1], 0)

    def test_random_mdp_vi_pi_agree_on_values(self):
        rng = np.random.default_rng(3)
        n_s, n_a = 6, 3
        rows = []
        for s in range(n_s):
            for a in range(n_a):
                probs = rng.dirichlet(np.ones(3))
                nxt = rng.choice(n_s, size=3, replace=False)
                r = float(rng.normal())
                for p, ns in zip(probs, nxt):
                    rows.append((s, a, int(ns), float(p), r, False))
        model = make_model(rows, n_s, n_a, gamma=0.9)
        _, v_vi, _, _ = vi_mod.value_iteration(model, gamma=0.9, theta=1e-12)
        _, v_pi, _, _ = pi_mod.policy_iteration(model, gamma=0.9, theta=1e-12)
        np.testing.assert_allclose(v_vi, v_pi, atol=1e-6)

    def test_run_and_save_writes_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_path = os.path.join(tmp, "toy_mdp.json")
            with open(model_path, "w", encoding="utf-8") as f:
                json.dump(chain_model(), f)
            dirs = dict(model_dir=os.path.join(tmp, "m"), data_dir=os.path.join(tmp, "d"),
                        plot_dir=os.path.join(tmp, "p"))
            *_, vi_summary = vi_mod.run_and_save(model_path, 0.9, 1e-8, **dirs)
            *_, pi_summary = pi_mod.run_and_save(model_path, 0.9, 1e-8, **dirs)
            for name in ["m/toy_value_iteration_policy.npz", "m/toy_policy_iteration_policy.npz",
                         "d/toy_value_iteration_summary.json", "d/toy_policy_iteration_summary.json",
                         "p/toy_value_iteration_convergence.png", "p/toy_policy_iteration_convergence.png"]:
                self.assertTrue(os.path.exists(os.path.join(tmp, name)), name)
            self.assertEqual((vi_summary["gamma"], vi_summary["theta"]), (0.9, 1e-8))
            self.assertTrue(vi_summary["converged"])
            self.assertTrue(pi_summary["converged"])
            policy = np.load(os.path.join(tmp, "m/toy_value_iteration_policy.npz"))["policy"]
            self.assertEqual(policy.shape, (3,))


class TestRealArtifacts(unittest.TestCase):
    """Kiem tra file ket qua that trong results/ (bo qua neu chua co)."""

    def test_saved_policies_are_valid(self):
        checked = 0
        for env, n_actions in [("cartpole", 2), ("mountaincar", 3)]:
            model_path = f"results/models/{env}_mdp.json"
            if not os.path.exists(model_path):
                continue
            with open(model_path, encoding="utf-8") as f:
                n_states = json.load(f)["n_states"]
            for algo in ["value_iteration", "policy_iteration"]:
                path = f"results/models/{env}_{algo}_policy.npz"
                if not os.path.exists(path):
                    continue
                data = np.load(path)
                self.assertEqual(data["policy"].shape, (n_states,), path)
                self.assertEqual(data["values"].shape, (n_states,), path)
                self.assertTrue(((data["policy"] >= 0) & (data["policy"] < n_actions)).all(), path)
                self.assertTrue(np.isfinite(data["values"]).all(), path)
                checked += 1
        if checked == 0:
            self.skipTest("chua co policy trong results/models/")


if __name__ == "__main__":
    unittest.main()
