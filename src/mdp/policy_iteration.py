"""Policy Iteration tren MDP JSON duoc tao boi model_estimation.py.

Vi du:
    python -m src.mdp.policy_iteration --model results/models/cartpole_mdp.json
"""
import argparse
import time
from pathlib import Path

import numpy as np

from src.mdp.value_iteration import (
    TIE_TOLERANCE,
    _expected_next_value,
    build_lookup,
    extract_greedy_policy,
    load_model,
    write_summary,
)
from src.utils.plotting import plot_convergence


def policy_evaluation(policy, transitions, rewards, n_states, values, gamma=0.99,
                      theta=1e-6, max_iterations=10000, info=None):
    """Danh gia policy bang lap Bellman expectation den khi delta < theta.

    `info` (dict, tuy chon): neu duoc cho thi cong don so luot quet (sweeps)
    vao info["sweeps"] de so sanh chi phi tinh toan voi Value Iteration.
    """
    delta = 0.0
    for sweep in range(max_iterations):
        delta = 0.0
        for state in range(n_states):
            action = int(policy[state])
            key = (state, action)
            new_value = rewards[key] + _expected_next_value(key, transitions, values, gamma)
            delta = max(delta, abs(new_value - values[state]))
            values[state] = new_value
        if info is not None:
            info["sweeps"] = info.get("sweeps", 0) + 1
        if delta < theta:
            break
    return values, delta


def policy_improvement(values, transitions, rewards, n_states, n_actions, gamma=0.99, current=None):
    """Cai thien policy theo tham lam. Neu `current` duoc cho, chi doi action
    khi action moi tot hon that su (> TIE_TOLERANCE), tranh lat qua lat lai."""
    return extract_greedy_policy(values, transitions, rewards, n_states, n_actions, gamma, current)


def policy_iteration(model, gamma=0.99, theta=1e-6, max_iterations=1000, info=None):
    """Tra ve (policy, values, history, iterations).

    `info` (dict, tuy chon) duoc dien them: `sweeps` (tong luot quet khi danh
    gia policy) va `policy_changes` (so state doi action o moi vong cai thien).
    """
    n_states = model["n_states"]
    n_actions = model["n_actions"]
    transitions, rewards = build_lookup(model)

    policy = np.zeros(n_states, dtype=int)
    values = np.zeros(n_states, dtype=float)
    history = []
    policy_changes = []
    iteration = -1

    for iteration in range(max_iterations):
        values, evaluation_delta = policy_evaluation(
            policy, transitions, rewards, n_states, values, gamma, theta, info=info
        )
        new_policy = policy_improvement(
            values, transitions, rewards, n_states, n_actions, gamma, current=policy
        )
        changes = int(np.sum(new_policy != policy))
        stable = changes == 0
        policy = new_policy

        history.append(float(evaluation_delta))
        policy_changes.append(changes)
        if stable:
            break

    if info is not None:
        info["policy_changes"] = policy_changes
    return policy, values, history, iteration + 1


def run_and_save(model_path, gamma=0.99, theta=1e-6, max_iterations=1000,
                 model_dir="results/models", data_dir="results/data", plot_dir="results/plots"):
    """Chay Policy Iteration, luu policy (.npz), summary (.json) va convergence curve."""
    model = load_model(model_path)
    env = model["environment"]

    info = {}
    start = time.perf_counter()
    policy, values, history, iterations = policy_iteration(
        model, gamma, theta, max_iterations, info=info
    )
    runtime = time.perf_counter() - start

    output = Path(model_dir) / f"{env}_policy_iteration_policy.npz"
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, policy=policy, values=values)
    plot_convergence(
        history, f"Policy Iteration - {env}",
        Path(plot_dir) / f"{env}_policy_iteration_convergence.png"
    )

    changes = info.get("policy_changes", [])
    summary = {
        "algorithm": "Policy Iteration",
        "environment": env,
        "model_file": str(model_path),
        "policy_file": str(output),
        "n_states": int(model["n_states"]),
        "n_actions": int(model["n_actions"]),
        "bins": model.get("bins"),
        "gamma": gamma,
        "theta": theta,
        "max_iterations": max_iterations,
        "tie_tolerance": TIE_TOLERANCE,
        "iterations": int(iterations),
        "final_delta": float(history[-1]) if history else None,
        "converged": bool(changes and changes[-1] == 0),
        "evaluation_sweeps_total": int(info.get("sweeps", 0)),
        "policy_changes_per_iteration": changes,
        "runtime_seconds": round(runtime, 3),
        "policy_action_counts": {
            str(a): int(np.sum(policy == a)) for a in range(int(model["n_actions"]))
        },
        "value_min": float(np.min(values)),
        "value_max": float(np.max(values)),
        "value_mean": float(np.mean(values)),
    }
    write_summary(Path(data_dir) / f"{env}_policy_iteration_summary.json", summary)
    return policy, values, history, iterations, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--theta", type=float, default=1e-6)
    parser.add_argument("--max-iterations", type=int, default=1000)
    args = parser.parse_args()

    _, _, _, iterations, summary = run_and_save(
        args.model, args.gamma, args.theta, args.max_iterations
    )
    print(f"Policy Iteration dung sau {iterations} vong cai thien.")
    print(f"Policy va value da luu: {summary['policy_file']}")
    print(f"Tong luot quet danh gia policy: {summary['evaluation_sweeps_total']}; "
          f"thoi gian chay: {summary['runtime_seconds']}s")


if __name__ == "__main__":
    main()
