"""Policy Iteration tren MDP JSON duoc tao boi model_estimation.py.

Vi du:
    python -m src.mdp.policy_iteration --model results/models/cartpole_mdp.json
"""
import argparse
from pathlib import Path

import numpy as np

from src.mdp.value_iteration import load_model, build_lookup, _expected_next_value
from src.utils.plotting import plot_convergence


def policy_evaluation(policy, transitions, rewards, n_states, values, gamma=0.99, theta=1e-6, max_iterations=1000):
    for _ in range(max_iterations):
        delta = 0.0
        for state in range(n_states):
            action = int(policy[state])
            key = (state, action)
            new_value = rewards[key] + _expected_next_value(key, transitions, values, gamma)
            delta = max(delta, abs(new_value - values[state]))
            values[state] = new_value
        if delta < theta:
            break
    return values, delta


def policy_improvement(values, transitions, rewards, n_states, n_actions, gamma=0.99):
    policy = np.zeros(n_states, dtype=int)
    for state in range(n_states):
        action_values = [
            rewards[(state, action)] + _expected_next_value((state, action), transitions, values, gamma)
            for action in range(n_actions)
        ]
        policy[state] = int(np.argmax(action_values))
    return policy


def policy_iteration(model, gamma=0.99, theta=1e-6, max_iterations=1000):
    n_states = model["n_states"]
    n_actions = model["n_actions"]
    transitions, rewards = build_lookup(model)

    policy = np.zeros(n_states, dtype=int)
    values = np.zeros(n_states, dtype=float)
    history = []

    for iteration in range(max_iterations):
        values, evaluation_delta = policy_evaluation(
            policy, transitions, rewards, n_states, values, gamma, theta
        )
        new_policy = policy_improvement(values, transitions, rewards, n_states, n_actions, gamma)
        stable = np.array_equal(new_policy, policy)
        policy = new_policy

        history.append(float(evaluation_delta))
        if stable:
            break

    return policy, values, history, iteration + 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--theta", type=float, default=1e-6)
    parser.add_argument("--max-iterations", type=int, default=1000)
    args = parser.parse_args()

    model = load_model(args.model)
    policy, values, history, iterations = policy_iteration(
        model, args.gamma, args.theta, args.max_iterations
    )
    env = model["environment"]
    output = Path(f"results/models/{env}_policy_iteration_policy.npz")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, policy=policy, values=values)
    plot_convergence(
        history, f"Policy Iteration - {env}",
        f"results/plots/{env}_policy_iteration_convergence.png"
    )
    print(f"Policy Iteration dung sau {iterations} vong cai thien.")
    print(f"Policy va value da luu: {output}")


if __name__ == "__main__":
    main()
