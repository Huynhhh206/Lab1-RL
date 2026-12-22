"""Value Iteration tren MDP JSON duoc tao boi model_estimation.py.

Vi du:
    python -m src.mdp.value_iteration --model results/models/cartpole_mdp.json
"""
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.utils.plotting import plot_convergence

# Hai action co Q chenh nhau khong qua TIE_TOLERANCE duoc coi la HOA (sai lech
# chi do lam tron so thuc, vd ~1e-14). Neu khong, argmax chon ngau nhien giua
# hai action tuong duong va Policy Iteration co the "lat qua lat lai" hang tram
# vong ma khong that su cai thien gi.
TIE_TOLERANCE = 1e-9


def load_model(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_lookup(model):
    """
    Model moi (sau khi Quoc Huy viet lai model_estimation.py) khong dung mot
    "terminal state" rieng - moi dong transition tu mang `done` rieng. Mot cap
    (state, action) co the co nhieu dong (nhieu next_state khac nhau), moi dong
    la mot xac suat; reward la R_hat(s,a), giong nhau cho moi dong cung (s,a).

    Tra ve:
        transitions: dict[(state, action)] -> list of (next_state, probability, done)
        rewards: dict[(state, action)] -> reward trung binh R_hat(s,a)
    """
    transitions = defaultdict(list)
    rewards = {}
    for item in model["transitions"]:
        key = (int(item["state"]), int(item["action"]))
        transitions[key].append(
            (int(item["next_state"]), float(item["probability"]), bool(item["done"]))
        )
        rewards[key] = float(item["reward"])
    return transitions, rewards


def _expected_next_value(key, transitions, values, gamma):
    """Q(s,a) tru phan reward: gamma * E[V(s') | khong done].
    Transition co done=True duoc coi la hap thu (absorbing): khong cong don
    gia tri tuong lai, vi episode da ket thuc tai do."""
    expected = 0.0
    for next_state, probability, done in transitions[key]:
        if not done:
            expected += probability * values[next_state]
    return gamma * expected


def greedy_action(action_values, current=None, tol=TIE_TOLERANCE):
    """Chon action tham lam co kiem soat hoa (tie).

    - Neu `current` duoc cho (Policy Iteration): giu nguyen action hien tai
      khi no van nam trong `tol` so voi Q lon nhat -> policy chi doi khi co cai
      thien that su, dam bao Policy Iteration dung.
    - Neu khong (Value Iteration): chon action co chi so nho nhat trong cac
      action nam trong `tol` so voi Q lon nhat -> ket qua xac dinh.
    """
    action_values = np.asarray(action_values, dtype=float)
    best = float(np.max(action_values))
    if current is not None and action_values[int(current)] >= best - tol:
        return int(current)
    return int(np.flatnonzero(action_values >= best - tol)[0])


def extract_greedy_policy(values, transitions, rewards, n_states, n_actions, gamma, current=None):
    policy = np.zeros(n_states, dtype=int)
    for state in range(n_states):
        action_values = [
            rewards[(state, action)] + _expected_next_value((state, action), transitions, values, gamma)
            for action in range(n_actions)
        ]
        policy[state] = greedy_action(
            action_values, None if current is None else current[state]
        )
    return policy


def value_iteration(model, gamma=0.99, theta=1e-6, max_iterations=10000):
    n_states = model["n_states"]
    n_actions = model["n_actions"]
    transitions, rewards = build_lookup(model)
    values = np.zeros(n_states, dtype=float)
    history = []
    iteration = -1

    for iteration in range(max_iterations):
        delta = 0.0
        updated = values.copy()
        for state in range(n_states):
            action_values = [
                rewards[(state, action)] + _expected_next_value((state, action), transitions, values, gamma)
                for action in range(n_actions)
            ]
            updated[state] = max(action_values)
            delta = max(delta, abs(updated[state] - values[state]))
        values = updated
        history.append(delta)
        if delta < theta:
            break

    policy = extract_greedy_policy(values, transitions, rewards, n_states, n_actions, gamma)
    return policy, values, history, iteration + 1


def write_summary(path, summary):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


def run_and_save(model_path, gamma=0.99, theta=1e-6, max_iterations=10000,
                 model_dir="results/models", data_dir="results/data", plot_dir="results/plots"):
    """Chay Value Iteration, luu policy (.npz), summary (.json) va convergence curve."""
    model = load_model(model_path)
    env = model["environment"]

    start = time.perf_counter()
    policy, values, history, iterations = value_iteration(model, gamma, theta, max_iterations)
    runtime = time.perf_counter() - start

    output = Path(model_dir) / f"{env}_value_iteration_policy.npz"
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, policy=policy, values=values)
    plot_convergence(
        history, f"Value Iteration - {env}",
        Path(plot_dir) / f"{env}_value_iteration_convergence.png"
    )

    summary = {
        "algorithm": "Value Iteration",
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
        "converged": bool(history and history[-1] < theta),
        "runtime_seconds": round(runtime, 3),
        "policy_action_counts": {
            str(a): int(np.sum(policy == a)) for a in range(int(model["n_actions"]))
        },
        "value_min": float(np.min(values)),
        "value_max": float(np.max(values)),
        "value_mean": float(np.mean(values)),
    }
    summary_path = Path(data_dir) / f"{env}_value_iteration_summary.json"
    write_summary(summary_path, summary)
    return policy, values, history, iterations, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--theta", type=float, default=1e-6)
    parser.add_argument("--max-iterations", type=int, default=10000)
    args = parser.parse_args()

    _, _, history, iterations, summary = run_and_save(
        args.model, args.gamma, args.theta, args.max_iterations
    )
    print(f"Converged/stop after {iterations} iterations; final delta={history[-1]:.8g}")
    print(f"Policy va value da luu: {summary['policy_file']}")
    print(f"Thoi gian chay: {summary['runtime_seconds']}s")


if __name__ == "__main__":
    main()
