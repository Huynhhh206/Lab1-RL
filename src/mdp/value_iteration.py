"""Value Iteration tren MDP JSON duoc tao boi model_estimation.py.

Vi du:
    python -m src.mdp.value_iteration --model results/models/cartpole_mdp.json
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.utils.plotting import plot_convergence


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


def value_iteration(model, gamma=0.99, theta=1e-6, max_iterations=10000):
    n_states = model["n_states"]
    n_actions = model["n_actions"]
    transitions, rewards = build_lookup(model)
    values = np.zeros(n_states, dtype=float)
    history = []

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

    policy = np.zeros(n_states, dtype=int)
    for state in range(n_states):
        action_values = [
            rewards[(state, action)] + _expected_next_value((state, action), transitions, values, gamma)
            for action in range(n_actions)
        ]
        policy[state] = int(np.argmax(action_values))

    return policy, values, history, iteration + 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--theta", type=float, default=1e-6)
    parser.add_argument("--max-iterations", type=int, default=10000)
    args = parser.parse_args()

    model = load_model(args.model)
    policy, values, history, iterations = value_iteration(
        model, args.gamma, args.theta, args.max_iterations
    )
    env = model["environment"]
    output = Path(f"results/models/{env}_value_iteration_policy.npz")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, policy=policy, values=values)
    plot_convergence(
        history, f"Value Iteration - {env}",
        f"results/plots/{env}_value_iteration_convergence.png"
    )
    print(f"Converged/stop after {iterations} iterations; final delta={history[-1]:.8g}")
    print(f"Policy va value da luu: {output}")


if __name__ == "__main__":
    main()
