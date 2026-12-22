"""Kiem thu uoc luong MDP va thong ke coverage (src/mdp/model_estimation.py)."""
import json
import os
import tempfile
import unittest

import numpy as np

from src.mdp import model_estimation as me
from src.mdp.discretization import StateDiscretizer


def write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def rec(state, action, reward, next_state, terminated=False, truncated=False):
    return {"state": state, "action": action, "reward": reward,
            "next_state": next_state, "terminated": terminated, "truncated": truncated}


class TestEstimateMdp(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.data_dir = os.path.join(self.tmp.name, "data")
        self.model_dir = os.path.join(self.tmp.name, "models")
        os.makedirs(self.data_dir)
        cfg = me.ENV_CONFIGS["mountaincar"]
        self.disc = StateDiscretizer(cfg["low"], cfg["high"], [2, 2])
        # Voi bins [2,2]: vi tri < -0.3 -> bin 0, >= -0.3 -> bin 1; van toc < 0 -> 0, >= 0 -> 1
        self.s_a = [-0.9, -0.03]   # bin (0,0)
        self.s_b = [0.0, 0.03]     # bin (1,1)
        self.id_a = self.disc.state_to_id(self.s_a)
        self.id_b = self.disc.state_to_id(self.s_b)

    def tearDown(self):
        self.tmp.cleanup()

    def estimate(self, records, **kw):
        write_jsonl(os.path.join(self.data_dir, "mountaincar_transitions.jsonl"), records)
        return me.estimate_mdp("mountaincar", bins=[2, 2], data_dir=self.data_dir,
                               model_dir=self.model_dir, verbose=False, **kw)

    def test_probabilities_sum_to_one_per_state_action(self):
        model, _ = self.estimate([
            rec(self.s_a, 0, -1, self.s_a), rec(self.s_a, 0, -1, self.s_b),
            rec(self.s_a, 0, -1, self.s_b), rec(self.s_b, 2, -1, self.s_a),
        ])
        totals = {}
        for t in model["transitions"]:
            key = (t["state"], t["action"])
            totals[key] = totals.get(key, 0.0) + t["probability"]
        self.assertEqual(len(totals), model["n_states"] * model["n_actions"])
        for key, total in totals.items():
            self.assertAlmostEqual(total, 1.0, msg=str(key))

    def test_transition_probability_and_mean_reward(self):
        model, _ = self.estimate([
            rec(self.s_a, 0, -1.0, self.s_a), rec(self.s_a, 0, -3.0, self.s_b),
            rec(self.s_a, 0, -2.0, self.s_b),
        ])
        rows = [t for t in model["transitions"]
                if t["state"] == self.id_a and t["action"] == 0]
        by_next = {t["next_state"]: t for t in rows}
        self.assertAlmostEqual(by_next[self.id_a]["probability"], 1 / 3)
        self.assertAlmostEqual(by_next[self.id_b]["probability"], 2 / 3)
        for t in rows:
            self.assertAlmostEqual(t["reward"], -2.0)  # R_hat = trung binh (-1-3-2)/3

    def test_unobserved_pairs_are_self_loops_with_zero_reward(self):
        model, _ = self.estimate([rec(self.s_a, 0, -1, self.s_b)])
        for t in model["transitions"]:
            if t["count"] == 0:
                self.assertEqual(t["next_state"], t["state"])
                self.assertEqual(t["probability"], 1.0)
                self.assertEqual(t["reward"], 0.0)
                self.assertFalse(t["done"])

    def test_truncated_is_treated_as_done(self):
        model, _ = self.estimate([
            rec(self.s_a, 1, -1, self.s_b, truncated=True),
            rec(self.s_b, 1, -1, self.s_a, terminated=True),
            rec(self.s_a, 2, -1, self.s_b),
        ])
        done = {(t["state"], t["action"]): t["done"] for t in model["transitions"] if t["count"]}
        self.assertTrue(done[(self.id_a, 1)])
        self.assertTrue(done[(self.id_b, 1)])
        self.assertFalse(done[(self.id_a, 2)])

    def test_coverage_statistics(self):
        _, stats = self.estimate([
            rec(self.s_a, 0, -1, self.s_b), rec(self.s_a, 0, -1, self.s_b),
            rec(self.s_a, 1, -1, self.s_b), rec(self.s_b, 2, -1, self.s_a),
        ])
        c = stats["coverage"]
        self.assertEqual(c["n_states"], 4)
        self.assertEqual(c["total_state_action_pairs"], 12)
        self.assertEqual(c["observed_state_action_pairs"], 3)
        self.assertEqual(c["unobserved_state_action_pairs"], 9)
        self.assertAlmostEqual(c["state_action_coverage_percent"], 25.0)
        self.assertEqual(c["observed_states"], 2)
        self.assertEqual(c["unobserved_states"], 2)
        self.assertEqual(sorted(c["observed_state_ids"]), sorted([self.id_a, self.id_b]))
        self.assertEqual(c["per_action"]["0"]["samples"], 2)
        self.assertEqual(c["per_action"]["2"]["observed_states"], 1)
        self.assertEqual(c["samples_per_observed_pair"]["max"], 2)
        self.assertEqual(stats["total_samples"], 4)

    def test_outputs_and_reproducibility_fields(self):
        with open(os.path.join(self.data_dir, "mountaincar_random_summary.json"), "w") as f:
            json.dump({"seed": 7, "episodes": 3, "mean_return": -200.0}, f)
        _, stats = self.estimate([rec(self.s_a, 0, -1, self.s_b, truncated=True)], gamma=0.9)
        self.assertEqual(stats["gamma"], 0.9)
        self.assertEqual(stats["data_seed"], 7)
        self.assertEqual(stats["data_episodes"], 3)
        self.assertEqual(stats["discretization"]["bins"], [2, 2])
        self.assertEqual(stats["truncated_samples"], 1)
        for name in ["mountaincar_mdp_stats.json", "mountaincar_state_action_counts.csv"]:
            self.assertTrue(os.path.exists(os.path.join(self.data_dir, name)), name)
        self.assertTrue(os.path.exists(os.path.join(self.model_dir, "mountaincar_mdp.json")))
        with open(os.path.join(self.data_dir, "mountaincar_state_action_counts.csv")) as f:
            lines = f.read().strip().splitlines()
        self.assertEqual(len(lines), 1 + 12)  # header + moi cap (s, a), ca cap chua quan sat

    def test_invalid_action_raises(self):
        with self.assertRaises(ValueError):
            self.estimate([rec(self.s_a, 5, -1, self.s_b)])

    def test_load_transitions_errors(self):
        with self.assertRaises(FileNotFoundError):
            me.load_transitions(os.path.join(self.data_dir, "nope.jsonl"))
        bad = os.path.join(self.data_dir, "bad.jsonl")
        with open(bad, "w") as f:
            f.write('{"state": [0, 0]}\n')
        with self.assertRaises(ValueError):
            me.load_transitions(bad)
        empty = os.path.join(self.data_dir, "empty.jsonl")
        open(empty, "w").close()
        with self.assertRaises(ValueError):
            me.load_transitions(empty)


class TestComputeCoverage(unittest.TestCase):
    def test_all_observed(self):
        c = me.compute_coverage(np.ones((3, 2), dtype=int))
        self.assertEqual(c["state_action_coverage_percent"], 100.0)
        self.assertEqual(c["unobserved_states"], 0)

    def test_partial_action_coverage_counted(self):
        counts = np.array([[1, 0], [0, 0], [2, 3]])
        c = me.compute_coverage(counts)
        self.assertEqual(c["states_with_partial_action_coverage"], 1)
        self.assertEqual(c["unobserved_state_ids"], [1])


if __name__ == "__main__":
    unittest.main()
