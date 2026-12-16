"""Ước lượng MDP rời rạc từ transitions do Random Agent thu thập.

Ví dụ:
    python -m src.mdp.model_estimation --env cartpole
    python -m src.mdp.model_estimation --env mountaincar
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.mdp.discretization import make_discretizer


def estimate_mdp(input_path, output_path, env_key, bins=None):
    discretizer = make_discretizer(env_key, bins)
    env_actions = 2 if env_key == "cartpole" else 3
    terminal_state = discretizer.n_states
    n_states_total = discretizer.n_states + 1

    counts = defaultdict(lambda: defaultdict(int))
    reward_sums = defaultdict(float)
    pair_counts = defaultdict(int)
    total_records = 0

    with Path(input_path).open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            item = json.loads(line)
            state = discretizer.encode(item["state"])
            action = int(item["action"])
            next_state = (
                terminal_state
                if item.get("terminated", False) or item.get("truncated", False)
                else discretizer.encode(item["next_state"])
            )
            reward = float(item["reward"])
            counts[(state, action)][next_state] += 1
            reward_sums[(state, action)] += reward
            pair_counts[(state, action)] += 1
            total_records += 1

    transitions = []
    rewards = []
    observed_pairs = len(pair_counts)

    for state in range(n_states_total):
        for action in range(env_actions):
            key = (state, action)
            count = pair_counts.get(key, 0)
            if state == terminal_state:
                transitions.append([state, action, terminal_state, 1.0])
                rewards.append([state, action, 0.0])
            elif count == 0:
                # Quy ước cho cặp state-action chưa quan sát: self-loop, reward 0.
                # Đây là giả định kỹ thuật, không phải dữ liệu thực nghiệm.
                transitions.append([state, action, state, 1.0])
                rewards.append([state, action, 0.0])
            else:
                for next_state, next_count in counts[key].items():
                    transitions.append([state, action, next_state, next_count / count])
                rewards.append([state, action, reward_sums[key] / count])

    model = {
        "environment": env_key,
        "n_states": n_states_total,
        "n_nonterminal_states": discretizer.n_states,
        "n_actions": env_actions,
        "terminal_state": terminal_state,
        "discretizer": discretizer.to_dict(),
        "transitions": transitions,
        "rewards": rewards,
        "metadata": {
            "records": total_records,
            "observed_state_action_pairs": observed_pairs,
            "total_possible_nonterminal_pairs": discretizer.n_states * env_actions,
            "unobserved_pair_fallback": "self-loop with reward 0",
            "truncated_handling": "treated as terminal for this episodic approximation",
        },
    }

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(model), encoding="utf-8")
    print(f"Đã lưu MDP: {output_path}")
    print(json.dumps(model["metadata"], indent=2))
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", choices=["cartpole", "mountaincar"], required=True)
    parser.add_argument("--input", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--bins", nargs="+", type=int, default=None)
    args = parser.parse_args()

    input_path = args.input or f"results/data/{args.env}_transitions.jsonl"
    output_path = args.output or f"results/models/{args.env}_mdp.json"
    estimate_mdp(input_path, output_path, args.env, args.bins)


if __name__ == "__main__":
    main()
