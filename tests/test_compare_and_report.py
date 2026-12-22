"""Kiem thu bang so sanh va bo sinh bao cao."""
import csv
import json
import os
import tempfile
import unittest

import numpy as np

from src.mdp import compare_results as cr
from src.utils import generate_report as gr


def fake_eval(env_key, label, mean, std=1.0, success=0.0):
    return {
        "environment": {"cartpole": "CartPole-v1", "mountaincar": "MountainCar-v0"}[env_key],
        "env_key": env_key, "label": label, "agent": label, "episodes": 10, "seed": 123,
        "mean_return": mean, "std_return": std, "median_return": mean, "min_return": mean - 1,
        "max_return": mean + 1, "mean_episode_length": abs(mean), "success_rate": success,
        "terminated_episodes": 10, "truncated_episodes": 0,
        "episode_returns": [mean] * 10, "episode_lengths": [int(abs(mean))] * 10,
    }


def write(tmp, name, obj):
    with open(os.path.join(tmp, name), "w", encoding="utf-8") as f:
        json.dump(obj, f)


class TestCompare(unittest.TestCase):
    def test_rows_delta_and_ratio(self):
        with tempfile.TemporaryDirectory() as tmp:
            write(tmp, "cartpole_eval_random.json", fake_eval("cartpole", "random", 20.0))
            write(tmp, "cartpole_eval_value_iteration.json", fake_eval("cartpole", "value_iteration", 100.0))
            rows = cr.comparison_rows("cartpole", tmp)
            self.assertEqual([r["method"] for r in rows], ["Random Agent", "Value Iteration"])
            self.assertEqual(rows[0]["delta_vs_random"], 0.0)
            self.assertEqual(rows[1]["delta_vs_random"], 80.0)
            self.assertEqual(rows[1]["ratio_vs_random"], 5.0)

    def test_negative_returns_have_no_ratio(self):
        with tempfile.TemporaryDirectory() as tmp:
            write(tmp, "mountaincar_eval_random.json", fake_eval("mountaincar", "random", -200.0))
            write(tmp, "mountaincar_eval_policy_iteration.json",
                  fake_eval("mountaincar", "policy_iteration", -150.0))
            rows = cr.comparison_rows("mountaincar", tmp)
            self.assertIsNone(rows[1]["ratio_vs_random"])
            self.assertEqual(rows[1]["delta_vs_random"], 50.0)

    def test_missing_files_are_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(cr.comparison_rows("cartpole", tmp), [])

    def test_save_comparison_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            write(tmp, "cartpole_eval_random.json", fake_eval("cartpole", "random", 20.0))
            rows = cr.comparison_rows("cartpole", tmp)
            csv_path, json_path = cr.save_comparison(rows, tmp)
            with open(csv_path, encoding="utf-8") as f:
                parsed = list(csv.DictReader(f))
            self.assertEqual(parsed[0]["method"], "Random Agent")
            self.assertEqual(list(parsed[0].keys()), cr.CSV_COLUMNS)
            self.assertTrue(os.path.exists(json_path))

    def test_policy_agreement_detects_ties(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = {"gamma": 0.9, "n_actions": 2, "n_states": 2, "transitions": [
                {"state": s, "action": a, "next_state": s, "probability": 1.0,
                 "reward": 1.0, "done": False, "count": 1} for s in range(2) for a in range(2)]}
            write(tmp, "toy_mdp.json", model)
            np.savez(os.path.join(tmp, "toy_value_iteration_policy.npz"),
                     policy=np.array([0, 0]), values=np.array([10.0, 10.0]))
            np.savez(os.path.join(tmp, "toy_policy_iteration_policy.npz"),
                     policy=np.array([0, 1]), values=np.array([10.0, 10.0]))
            result = cr.policy_agreement("toy", model_dir=tmp)
            self.assertEqual(result["states_with_different_action"], 1)
            self.assertAlmostEqual(result["agreement_percent"], 50.0)
            self.assertAlmostEqual(result["max_q_gap_at_differing_states"], 0.0)


class TestReport(unittest.TestCase):
    def build(self, with_eval):
        tmp = tempfile.mkdtemp()
        model_dir = tempfile.mkdtemp()
        for env, n_actions, n_states in [("cartpole", 2, 4), ("mountaincar", 3, 3)]:
            returns = [20.0 + (i % 3) for i in range(20)] if env == "cartpole" else [-200.0] * 20
            write(tmp, f"{env}_random_summary.json", {
                "seed": 42, "episodes": 20, "num_transitions": 400, "mean_return": float(np.mean(returns)),
                "std_return": float(np.std(returns)), "median_return": float(np.median(returns)),
                "min_return": min(returns), "max_return": max(returns),
                "mean_episode_length": abs(float(np.mean(returns))),
                "terminated_episodes": 20 if env == "cartpole" else 0,
                "truncated_episodes": 0 if env == "cartpole" else 20, "episode_returns": returns})
            counts = np.zeros((n_states, n_actions), dtype=int)
            counts[0, 0] = 5
            write(tmp, f"{env}_mdp_stats.json", {
                "total_samples": 400, "gamma": 0.99,
                "discretization": {"bins": [n_states]}, "coverage": gr_cov(counts)})
            for algo, name in [("value_iteration", "vi"), ("policy_iteration", "pi")]:
                write(tmp, f"{env}_{algo}_summary.json", {
                    "gamma": 0.99, "theta": 1e-6, "iterations": 10, "final_delta": 1e-7,
                    "converged": True, "runtime_seconds": 0.5, "evaluation_sweeps_total": 30,
                    "value_max": 0.0})
            if with_eval:
                for label, mean in [("random", 20.0), ("value_iteration", 100.0), ("policy_iteration", 100.0)]:
                    write(tmp, f"{env}_eval_{label}.json", fake_eval(env, label, mean, success=0.5))
        return gr.build_report(gr.collect(tmp, model_dir))

    def test_report_without_eval_states_missing(self):
        text = self.build(False)
        self.assertIn("Chưa có kết quả đánh giá trên môi trường gốc", text)
        self.assertIn("## 2. Khảo sát môi trường", text)
        self.assertIn("## 3. Random Agent", text)

    def test_report_with_eval_has_table(self):
        text = self.build(True)
        self.assertNotIn("Chưa có kết quả đánh giá", text)
        self.assertIn("Value Iteration", text)
        self.assertIn("×5,00", text)  # 100 / 20

    def test_number_formatting(self):
        self.assertEqual(gr.vn(1234.5), "1.234,50")
        self.assertEqual(gr.vn_int(10368), "10.368")
        self.assertEqual(gr.vn(None), "-")

    def test_trend_verdict(self):
        up, _ = gr.trend_verdict(list(range(100)))
        self.assertTrue(up)
        flat, _ = gr.trend_verdict([10.0, 12.0, 11.0, 9.0] * 25)
        self.assertFalse(flat)
        const, _ = gr.trend_verdict([-200.0] * 30)
        self.assertFalse(const)


def gr_cov(counts):
    from src.mdp.model_estimation import compute_coverage

    return compute_coverage(counts)


if __name__ == "__main__":
    unittest.main()
