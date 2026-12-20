
import os
import json
import argparse
from collections import defaultdict

import numpy as np

from src.mdp.discretization import StateDiscretizer


# ==========================================
# 1. CAU HINH MOI TRUONG
# ==========================================

ENV_CONFIGS = {
    "cartpole": {
        "low": [-4.8, -3.0, -0.418, -3.0],
        "high": [4.8, 3.0, 0.418, 3.0],
        "bins": [6, 6, 12, 12],
        "n_actions": 2
    },

    "mountaincar": {
        "low": [-1.2, -0.07],
        "high": [0.6, 0.07],
        "bins": [20, 20],
        "n_actions": 3
    }
}


# ==========================================
# 2. DOC DU LIEU JSONL
# ==========================================

def load_transitions(file_path):

    transitions = []

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"Khong tim thay file: {file_path}"
        )

    with open(file_path, "r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, 1):

            if not line.strip():
                continue

            try:
                data = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Loi JSON tai dong {line_number}: {error}"
                )

            required_fields = [
                "state",
                "action",
                "reward",
                "next_state",
                "terminated",
                "truncated"
            ]

            for field in required_fields:
                if field not in data:
                    raise ValueError(
                        f"Thieu truong {field} tai dong {line_number}"
                    )

            transitions.append(data)

    if not transitions:
        raise ValueError("File transitions khong co du lieu!")

    return transitions


# ==========================================
# 3. UOC LUONG MO HINH MDP
# ==========================================

def estimate_mdp(env_name):

    config = ENV_CONFIGS[env_name]

    data_path = f"results/data/{env_name}_transitions.jsonl"

    output_path = f"results/models/{env_name}_mdp.json"

    # Tao bo roi rac hoa state

    discretizer = StateDiscretizer(
        low=config["low"],
        high=config["high"],
        bins=config["bins"]
    )

    n_states = int(np.prod(config["bins"]))
    n_actions = config["n_actions"]

    # Doc transitions

    transitions = load_transitions(data_path)

    # Dem so lan chuyen trang thai

    transition_counts = defaultdict(int)

    # Tong reward cua moi state-action

    reward_sums = defaultdict(float)
    reward_counts = defaultdict(int)

    # ======================================
    # Xu ly tung transition
    # ======================================

    for item in transitions:

        state = discretizer.state_to_id(item["state"])

        action = int(item["action"])

        reward = float(item["reward"])

        next_state = discretizer.state_to_id(
            item["next_state"]
        )

        done = bool(
            item["terminated"] or item["truncated"]
        )

        if not 0 <= action < n_actions:
            raise ValueError(f"Action khong hop le: {action}")

        key = (state, action, next_state, done)

        transition_counts[key] += 1

        sa_key = (state, action)

        reward_sums[sa_key] += reward
        reward_counts[sa_key] += 1

    # ======================================
    # Tao P_hat va R_hat
    # ======================================

    grouped_transitions = defaultdict(list)

    for key, count in transition_counts.items():

        state, action, next_state, done = key

        grouped_transitions[(state, action)].append(
            (next_state, done, count)
        )

    model_transitions = []

    for state in range(n_states):

        for action in range(n_actions):

            sa_key = (state, action)

            total_count = reward_counts.get(sa_key, 0)

            # State-action chua duoc quan sat:
            # Gia dinh self-loop, reward = 0

            if total_count == 0:

                model_transitions.append({
                    "state": state,
                    "action": action,
                    "next_state": state,
                    "probability": 1.0,
                    "reward": 0.0,
                    "done": False,
                    "count": 0
                })

                continue

            # Reward trung binh R_hat(s,a)

            estimated_reward = (
                reward_sums[sa_key] / total_count
            )

            # Xac suat chuyen trang thai P_hat

            for next_state, done, count in (
                grouped_transitions[sa_key]
            ):

                probability = count / total_count

                model_transitions.append({
                    "state": state,
                    "action": action,
                    "next_state": next_state,
                    "probability": probability,
                    "reward": estimated_reward,
                    "done": done,
                    "count": count
                })

    # ======================================
    # LUU MODEL
    # ======================================

    os.makedirs("results/models", exist_ok=True)

    model = {
        "environment": env_name,
        "bins": config["bins"],
        "n_states": n_states,
        "n_actions": n_actions,
        "gamma": 0.99,
        "total_samples": len(transitions),
        "observed_state_action_pairs": len(reward_counts),
        "transitions": model_transitions
    }

    with open(output_path, "w", encoding="utf-8") as file:

        json.dump(
            model,
            file,
            indent=4,
            ensure_ascii=False
        )

    # ======================================
    # HIEN THI KET QUA
    # ======================================

    print("\nMODEL ESTIMATION COMPLETED!")

    print("Environment:", env_name)
    print("Total samples:", len(transitions))
    print("Number of states:", n_states)
    print("Number of actions:", n_actions)

    print(
        "Observed state-action pairs:",
        len(reward_counts)
    )

    print(
        "Total model transitions:",
        len(model_transitions)
    )

    print("Model saved:", output_path)


# ==========================================
# 4. MAIN
# ==========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--env",
        choices=["cartpole", "mountaincar"],
        required=True
    )

    args = parser.parse_args()

    estimate_mdp(args.env)
