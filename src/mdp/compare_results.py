"""Tong hop ket qua: bang so sanh DP vs Random Agent + file tai lap thi nghiem.

Doc cac file da duoc tao boi cac buoc truoc (khong tu chay moi truong):
    results/data/<env>_random_summary.json     (random_agent)
    results/data/<env>_mdp_stats.json          (model_estimation)
    results/data/<env>_value_iteration_summary.json, <env>_policy_iteration_summary.json
    results/data/<env>_eval_{random,value_iteration,policy_iteration}.json (evaluate_policy)

Ghi ra:
    results/data/comparison_dp_vs_random.csv / .json
    results/data/experiment_summary.json
    results/plots/dp_vs_random_comparison.png

Vi du:
    python -m src.mdp.compare_results
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ENV_KEYS = ["cartpole", "mountaincar"]
METHODS = [
    ("random", "Random Agent"),
    ("value_iteration", "Value Iteration"),
    ("policy_iteration", "Policy Iteration"),
]
CSV_COLUMNS = [
    "environment", "method", "episodes", "seed", "mean_return", "std_return",
    "median_return", "min_return", "max_return", "mean_episode_length",
    "success_rate", "delta_vs_random", "ratio_vs_random",
]


def _load_json(path):
    path = Path(path)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def comparison_rows(env_key, data_dir="results/data"):
    """Cac dong so sanh (Random, VI, PI) cua 1 moi truong; bo qua file thieu."""
    reports = {
        label: _load_json(Path(data_dir) / f"{env_key}_eval_{label}.json")
        for label, _ in METHODS
    }
    random_mean = reports["random"]["mean_return"] if reports["random"] else None

    rows = []
    for label, name in METHODS:
        report = reports[label]
        if report is None:
            continue
        mean = report["mean_return"]
        delta = None if random_mean is None else mean - random_mean
        ratio = (
            mean / random_mean
            if random_mean is not None and random_mean > 0 and mean > 0 else None
        )
        rows.append({
            "environment": report["environment"],
            "method": name,
            "episodes": report["episodes"],
            "seed": report["seed"],
            "mean_return": mean,
            "std_return": report["std_return"],
            "median_return": report["median_return"],
            "min_return": report["min_return"],
            "max_return": report["max_return"],
            "mean_episode_length": report["mean_episode_length"],
            "success_rate": report["success_rate"],
            "delta_vs_random": delta,
            "ratio_vs_random": ratio,
        })
    return rows


def policy_agreement(env_key, data_dir="results/data", model_dir="results/models", gamma=None):
    """So sanh policy cua Value Iteration va Policy Iteration.

    Hai policy co the khac nhau o vai state ma Q cua hai action bang nhau (hoa
    chinh xac); ta do chenh lech Q thuc su tai cac state khac nhau do de phan
    biet "khac nhau that" voi "tuong duong".
    """
    from src.mdp.value_iteration import _expected_next_value, build_lookup, load_model

    vi_path = Path(model_dir) / f"{env_key}_value_iteration_policy.npz"
    pi_path = Path(model_dir) / f"{env_key}_policy_iteration_policy.npz"
    model_path = Path(model_dir) / f"{env_key}_mdp.json"
    if not (vi_path.exists() and pi_path.exists() and model_path.exists()):
        return None

    vi = np.load(vi_path)
    pi = np.load(pi_path)
    model = load_model(model_path)
    gamma = model["gamma"] if gamma is None else gamma
    transitions, rewards = build_lookup(model)
    n_actions = model["n_actions"]

    differing = np.flatnonzero(vi["policy"] != pi["policy"])
    gaps = []
    for state in differing:
        q = [
            rewards[(int(state), a)]
            + _expected_next_value((int(state), a), transitions, pi["values"], gamma)
            for a in range(n_actions)
        ]
        gaps.append(abs(q[int(vi["policy"][state])] - q[int(pi["policy"][state])]))

    n_states = len(vi["policy"])
    return {
        "n_states": int(n_states),
        "states_with_different_action": int(len(differing)),
        "agreement_percent": round(100.0 * (1 - len(differing) / n_states), 4),
        "max_q_gap_at_differing_states": float(max(gaps)) if gaps else 0.0,
        "max_abs_value_difference": float(np.max(np.abs(vi["values"] - pi["values"]))),
    }


def experiment_summary(env_key, data_dir="results/data", model_dir="results/models"):
    """Gop tham so + ket qua cua 1 moi truong de tai lap thi nghiem."""
    data_dir = Path(data_dir)
    random_summary = _load_json(data_dir / f"{env_key}_random_summary.json")
    mdp_stats = _load_json(data_dir / f"{env_key}_mdp_stats.json")
    vi = _load_json(data_dir / f"{env_key}_value_iteration_summary.json")
    pi = _load_json(data_dir / f"{env_key}_policy_iteration_summary.json")
    evals = {
        label: _load_json(data_dir / f"{env_key}_eval_{label}.json")
        for label, _ in METHODS
    }

    def brief_eval(report):
        if report is None:
            return None
        keys = ["episodes", "seed", "mean_return", "std_return", "mean_episode_length",
                "success_rate", "terminated_episodes", "truncated_episodes"]
        return {k: report[k] for k in keys}

    return {
        "environment": env_key,
        "data_collection": None if random_summary is None else {
            "agent": "Random Agent",
            "seed": random_summary["seed"],
            "episodes": random_summary["episodes"],
            "transitions": random_summary["num_transitions"],
            "mean_return": random_summary["mean_return"],
            "terminated_episodes": random_summary["terminated_episodes"],
            "truncated_episodes": random_summary["truncated_episodes"],
        },
        "discretization": None if mdp_stats is None else mdp_stats["discretization"],
        "mdp": None if mdp_stats is None else {
            "gamma": mdp_stats["gamma"],
            "total_samples": mdp_stats["total_samples"],
            "state_action_coverage_percent":
                mdp_stats["coverage"]["state_action_coverage_percent"],
            "observed_state_action_pairs":
                mdp_stats["coverage"]["observed_state_action_pairs"],
            "total_state_action_pairs":
                mdp_stats["coverage"]["total_state_action_pairs"],
        },
        "value_iteration": None if vi is None else {
            k: vi[k] for k in ["gamma", "theta", "iterations", "final_delta",
                               "converged", "runtime_seconds"]},
        "policy_iteration": None if pi is None else {
            k: pi[k] for k in ["gamma", "theta", "iterations", "final_delta",
                               "converged", "evaluation_sweeps_total", "runtime_seconds"]},
        "policy_agreement_vi_vs_pi": policy_agreement(env_key, data_dir, model_dir),
        "evaluation": {label: brief_eval(report) for label, report in evals.items()},
    }


def save_comparison(rows, data_dir="results/data"):
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    csv_path = data_dir / "comparison_dp_vs_random.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    json_path = data_dir / "comparison_dp_vs_random.json"
    json_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    return csv_path, json_path


def plot_comparison(rows, output_path="results/plots/dp_vs_random_comparison.png"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    envs = [e for e in dict.fromkeys(r["environment"] for r in rows)]
    if not envs:
        return None
    fig, axes = plt.subplots(1, len(envs), figsize=(5.5 * len(envs), 4.5), squeeze=False)
    colors = {"Random Agent": "#999999", "Value Iteration": "#4C72B0",
              "Policy Iteration": "#DD8452"}
    for ax, env in zip(axes[0], envs):
        env_rows = [r for r in rows if r["environment"] == env]
        names = [r["method"] for r in env_rows]
        ax.bar(names, [r["mean_return"] for r in env_rows],
               yerr=[r["std_return"] for r in env_rows], capsize=6,
               color=[colors.get(n, "#55A868") for n in names])
        ax.set_title(f"{env}\n({env_rows[0]['episodes']} episodes, seed={env_rows[0]['seed']})")
        ax.set_ylabel("Return trung binh +/- std")
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def main_with_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="results/data")
    parser.add_argument("--model-dir", default="results/models")
    args = parser.parse_args(argv)

    rows = []
    for env_key in ENV_KEYS:
        env_rows = comparison_rows(env_key, args.data_dir)
        if not env_rows:
            print(f"[canh bao] Chua co file danh gia cho {env_key} "
                  f"(chay: python -m src.mdp.evaluate_policy ...)")
        rows.extend(env_rows)

    if rows:
        csv_path, json_path = save_comparison(rows, args.data_dir)
        print(f"Da luu bang so sanh: {csv_path}, {json_path}")
        print(f"Da luu bieu do: {plot_comparison(rows)}")
        for row in rows:
            print(f"{row['environment']:<16} {row['method']:<17} "
                  f"mean={row['mean_return']:9.2f} std={row['std_return']:8.2f}")

    summary = {env_key: experiment_summary(env_key, args.data_dir, args.model_dir)
               for env_key in ENV_KEYS}
    path = Path(args.data_dir) / "experiment_summary.json"
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Da luu tham so + ket qua thi nghiem: {path}")


def main():
    main_with_args()


if __name__ == "__main__":
    main()
