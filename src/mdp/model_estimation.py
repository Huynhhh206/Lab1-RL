"""Uoc luong MDP (P_hat, R_hat) tu transitions cua Random Agent.

Vi du:
    python -m src.mdp.model_estimation --env cartpole
    python -m src.mdp.model_estimation --env mountaincar --bins 10 10

Dau ra:
    results/models/<env>_mdp.json           mo hinh MDP (P_hat, R_hat) cho DP
    results/data/<env>_mdp_stats.json       thong ke do bao phu state-action + tham so tai lap
    results/data/<env>_state_action_counts.csv  so mau cua MOI cap (state, action)
"""
import argparse
import csv
import json
import os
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

DEFAULT_GAMMA = 0.99

UNOBSERVED_ASSUMPTION = (
    "Cap (state, action) chua quan sat duoc gan self-loop, reward 0 "
    "(gia dinh ky thuat, khong phai du lieu that)."
)
TRUNCATED_ASSUMPTION = (
    "truncated duoc xem nhu terminal (done=True) khi uoc luong MDP "
    "(xap xi episodic)."
)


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


def _read_random_summary(env_name, data_dir):
    """Doc seed/so episode cua Random Agent (neu co) de ghi vao thong ke."""
    path = os.path.join(data_dir, f"{env_name}_random_summary.json")
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as file:
        summary = json.load(file)
    return {
        "data_seed": summary.get("seed"),
        "data_episodes": summary.get("episodes"),
        "random_agent_mean_return": summary.get("mean_return"),
    }


# ==========================================
# 3. THONG KE DO BAO PHU STATE-ACTION
# ==========================================

def compute_coverage(sa_counts):
    """Tinh thong ke do bao phu tu ma tran dem so mau.

    sa_counts: ndarray (n_states, n_actions), sa_counts[s, a] = so mau cua (s, a).
    """
    sa_counts = np.asarray(sa_counts, dtype=int)
    n_states, n_actions = sa_counts.shape
    observed_mask = sa_counts > 0

    total_pairs = n_states * n_actions
    observed_pairs = int(observed_mask.sum())

    state_visited = observed_mask.any(axis=1)
    observed_states = np.flatnonzero(state_visited)
    unobserved_states = np.flatnonzero(~state_visited)
    partially = np.flatnonzero(
        state_visited & ~observed_mask.all(axis=1)
    )

    observed_counts = sa_counts[observed_mask]

    return {
        "n_states": int(n_states),
        "n_actions": int(n_actions),
        "total_state_action_pairs": int(total_pairs),
        "observed_state_action_pairs": observed_pairs,
        "unobserved_state_action_pairs": int(total_pairs - observed_pairs),
        "state_action_coverage_percent": round(100.0 * observed_pairs / total_pairs, 4),
        "observed_states": int(len(observed_states)),
        "unobserved_states": int(len(unobserved_states)),
        "state_coverage_percent": round(100.0 * len(observed_states) / n_states, 4),
        "states_with_partial_action_coverage": int(len(partially)),
        "per_action": {
            str(a): {
                "observed_states": int(observed_mask[:, a].sum()),
                "unobserved_states": int(n_states - observed_mask[:, a].sum()),
                "coverage_percent": round(100.0 * observed_mask[:, a].sum() / n_states, 4),
                "samples": int(sa_counts[:, a].sum()),
            }
            for a in range(n_actions)
        },
        "samples_per_observed_pair": {
            "min": int(observed_counts.min()) if observed_pairs else 0,
            "median": float(np.median(observed_counts)) if observed_pairs else 0.0,
            "mean": float(observed_counts.mean()) if observed_pairs else 0.0,
            "max": int(observed_counts.max()) if observed_pairs else 0,
            "pairs_with_1_sample": int((sa_counts == 1).sum()),
        },
        "observed_state_ids": observed_states.tolist(),
        "unobserved_state_ids": unobserved_states.tolist(),
    }


def save_counts_csv(sa_counts, path):
    """Luu so mau cua MOI cap (state, action) - ca cap quan sat va chua quan sat."""
    with open(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["state", "action", "count", "observed"])
        for state in range(sa_counts.shape[0]):
            for action in range(sa_counts.shape[1]):
                count = int(sa_counts[state, action])
                writer.writerow([state, action, count, int(count > 0)])


# ==========================================
# 4. UOC LUONG MO HINH MDP
# ==========================================

def estimate_mdp(env_name, bins=None, gamma=DEFAULT_GAMMA,
                 data_dir="results/data", model_dir="results/models",
                 verbose=True):
    """Uoc luong MDP va luu model + thong ke. Tra ve (model, stats)."""

    config = ENV_CONFIGS[env_name]
    bins = list(config["bins"] if bins is None else bins)

    data_path = os.path.join(data_dir, f"{env_name}_transitions.jsonl")
    output_path = os.path.join(model_dir, f"{env_name}_mdp.json")

    # Tao bo roi rac hoa state

    discretizer = StateDiscretizer(
        low=config["low"],
        high=config["high"],
        bins=bins
    )

    n_states = int(np.prod(bins))
    n_actions = config["n_actions"]

    # Doc transitions

    transitions = load_transitions(data_path)

    # Dem so lan chuyen trang thai

    transition_counts = defaultdict(int)

    # Tong reward cua moi state-action

    reward_sums = defaultdict(float)
    reward_counts = defaultdict(int)

    n_terminated = 0
    n_truncated = 0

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

        n_terminated += int(bool(item["terminated"]))
        n_truncated += int(bool(item["truncated"]))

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

    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)

    model = {
        "environment": env_name,
        "bins": bins,
        "n_states": n_states,
        "n_actions": n_actions,
        "gamma": gamma,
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
    # LUU THONG KE DO BAO PHU + THAM SO TAI LAP
    # ======================================

    sa_counts = np.zeros((n_states, n_actions), dtype=int)

    for (state, action), count in reward_counts.items():
        sa_counts[state, action] = count

    stats = {
        "environment": env_name,
        "transitions_file": data_path,
        "model_file": output_path,
        "total_samples": len(transitions),
        "terminated_samples": n_terminated,
        "truncated_samples": n_truncated,
        "discretization": {
            "low": config["low"],
            "high": config["high"],
            "bins": bins,
            "method": "Chia deu (linspace) tung chieu, clip ngoai khoang",
        },
        "gamma": gamma,
        "assumptions": [UNOBSERVED_ASSUMPTION, TRUNCATED_ASSUMPTION],
        "coverage": compute_coverage(sa_counts),
    }
    stats.update(_read_random_summary(env_name, data_dir))

    stats_path = os.path.join(data_dir, f"{env_name}_mdp_stats.json")
    with open(stats_path, "w", encoding="utf-8") as file:
        json.dump(stats, file, indent=2, ensure_ascii=False)

    csv_path = os.path.join(data_dir, f"{env_name}_state_action_counts.csv")
    save_counts_csv(sa_counts, csv_path)

    # ======================================
    # HIEN THI KET QUA
    # ======================================

    if verbose:

        coverage = stats["coverage"]

        print("\nMODEL ESTIMATION COMPLETED!")

        print("Environment:", env_name)
        print("Total samples:", len(transitions))
        print("Bins:", bins)
        print("Number of states:", n_states)
        print("Number of actions:", n_actions)

        print(
            "Observed state-action pairs:",
            f"{coverage['observed_state_action_pairs']}"
            f"/{coverage['total_state_action_pairs']}"
            f" ({coverage['state_action_coverage_percent']:.2f}%)"
        )

        print(
            "Observed states:",
            f"{coverage['observed_states']}/{n_states}"
            f" ({coverage['state_coverage_percent']:.2f}%)"
        )

        print(
            "Total model transitions:",
            len(model_transitions)
        )

        print("Model saved:", output_path)
        print("Stats saved:", stats_path)
        print("Counts saved:", csv_path)

    return model, stats


# ==========================================
# 5. MAIN
# ==========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--env",
        choices=["cartpole", "mountaincar"],
        required=True
    )

    parser.add_argument(
        "--bins",
        type=int,
        nargs="+",
        default=None,
        help="So bins moi chieu (mac dinh theo ENV_CONFIGS)"
    )

    parser.add_argument("--gamma", type=float, default=DEFAULT_GAMMA)

    args = parser.parse_args()

    estimate_mdp(args.env, bins=args.bins, gamma=args.gamma)
