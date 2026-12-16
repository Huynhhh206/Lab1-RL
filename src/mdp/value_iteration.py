"""Value Iteration trên MDP JSON được tạo bởi model_estimation.py."""
import argparse
import json
from pathlib import Path
import numpy as np

from src.utils.plotting import plot_convergence


def load_model(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_lookup(model):
    transitions = {}
    for state, action, next_state, probability in model["transitions"]:
        transitions.setdefault((int(state), int(action)), []).append(
            (int(next_state), float(probability))
        )
    rewards = {
        (int(state), int(action)): float(reward)
        for state, action, reward in model["rewards"]
    }
    return transitions, rewards


def value_iteration(model, gamma=0.99, theta=1e-6, max_iterations=10000):
    n_states = model["n_states"]
    n_actions = model["n_actions"]
    terminal = model["terminal_state"]
    transitions, rewards = build_lookup(model)
    values = np.zeros(n_states, dtype=float)
    history = []

    for iteration in range(max_iterations):
        delta = 0.0
        updated = values.copy()
        for state in range(n_states):
            if state == terminal:
                continue
            action_values = []
            for action in range(n_actions):
                expected = 0.0
                for next_state, probability in transitions[(state, action)]:
                    expected += probability * values[next_state]
                action_values.append(
                    rewards[(state, action)] + gamma * expected
                )
            updated[state] = max(action_values)
            delta = max(delta, abs(updated[state] - values[state]))
        values = updated
        history.append(delta)
        if delta < theta:
            break

    policy = np.zeros(n_states, dtype=int)
    for state in range(n_states):
        if state == terminal:
            continue
        action_values = []
        for action in range(n_actions):
            expected = sum(
                probability * values[next_state]
                for next_state, probability in transitions[(state, action)]
            )
            action_values.append(rewards[(state, action)] + gamma * expected)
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
    print(f"Policy và value đã lưu: {output}")


if __name__ == "__main__":
    main()
