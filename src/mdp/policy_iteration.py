"""Policy Iteration trên MDP JSON được tạo bởi model_estimation.py."""
import argparse
from pathlib import Path
import numpy as np

from src.mdp.value_iteration import load_model, build_lookup
from src.utils.plotting import plot_convergence


def policy_iteration(model, gamma=0.99, theta=1e-6, max_iterations=1000):
    n_states = model["n_states"]
    n_actions = model["n_actions"]
    terminal = model["terminal_state"]
    transitions, rewards = build_lookup(model)

    policy = np.zeros(n_states, dtype=int)
    values = np.zeros(n_states, dtype=float)
    history = []

    for iteration in range(max_iterations):
        # Policy evaluation: lặp đến khi value gần hội tụ.
        evaluation_delta = 0.0
        while True:
            delta = 0.0
            for state in range(n_states):
                if state == terminal:
                    continue
                action = int(policy[state])
                new_value = rewards[(state, action)] + gamma * sum(
                    probability * values[next_state]
                    for next_state, probability in transitions[(state, action)]
                )
                delta = max(delta, abs(new_value - values[state]))
                values[state] = new_value
            evaluation_delta = delta
            if delta < theta:
                break

        # Policy improvement.
        stable = True
        for state in range(n_states):
            if state == terminal:
                continue
            old_action = int(policy[state])
            action_values = []
            for action in range(n_actions):
                expected = sum(
                    probability * values[next_state]
                    for next_state, probability in transitions[(state, action)]
                )
                action_values.append(rewards[(state, action)] + gamma * expected)
            policy[state] = int(np.argmax(action_values))
            if old_action != policy[state]:
                stable = False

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
    print(f"Policy Iteration dừng sau {iterations} vòng cải thiện.")
    print(f"Policy và value đã lưu: {output}")


if __name__ == "__main__":
    main()
