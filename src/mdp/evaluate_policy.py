"""Danh gia policy (hoac Random Agent) tren Gymnasium environment goc.

Vi du:
    python -m src.mdp.evaluate_policy --env cartpole --policy results/models/cartpole_value_iteration_policy.npz
    python -m src.mdp.evaluate_policy --env cartpole --agent random --episodes 100 --seed 123

Ngoai in ra man hinh, ket qua duoc luu thanh JSON:
    results/data/<env>_eval_<nhan>.json   (nhan = value_iteration | policy_iteration | random)
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

from src.mdp.discretization import StateDiscretizer
from src.mdp.model_estimation import ENV_CONFIGS

ENVIRONMENTS = {
    "cartpole": "CartPole-v1",
    "mountaincar": "MountainCar-v0",
}

SUCCESS_DEFINITIONS = {
    "cartpole": "episode truncated (song sot du gioi han thoi gian 500 buoc)",
    "mountaincar": "episode terminated (xe den dich)",
}


def make_env(env_key):
    """Tao Gymnasium env (import tre de test khong can cai gymnasium)."""
    import gymnasium as gym

    return gym.make(ENVIRONMENTS[env_key])


def summarize_returns(returns, lengths, terminated_count, truncated_count):
    returns = np.asarray(returns, dtype=float)
    lengths = np.asarray(lengths, dtype=float)
    return {
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "median_return": float(np.median(returns)),
        "min_return": float(np.min(returns)),
        "max_return": float(np.max(returns)),
        "mean_episode_length": float(np.mean(lengths)),
        "terminated_episodes": int(terminated_count),
        "truncated_episodes": int(truncated_count),
    }


def run_episodes(env, choose_action, episodes, seed, after_reset=None):
    """Chay `episodes` episode, tra ve dict ket qua.

    choose_action(observation, episode) -> action
    after_reset(episode): hook goi sau moi env.reset (vd seed action space).
    """
    returns, lengths = [], []
    terminated_count = truncated_count = 0

    for episode in range(episodes):
        observation, _ = env.reset(seed=seed + episode)
        if after_reset is not None:
            after_reset(episode)
        total_reward = 0.0
        steps = 0
        while True:
            action = int(choose_action(observation, episode))
            observation, reward, terminated, truncated, _ = env.step(action)
            total_reward += float(reward)
            steps += 1
            if terminated or truncated:
                terminated_count += int(bool(terminated))
                truncated_count += int(bool(truncated))
                break
        returns.append(total_reward)
        lengths.append(steps)

    return {
        "returns": returns,
        "lengths": lengths,
        "terminated_episodes": terminated_count,
        "truncated_episodes": truncated_count,
    }


def label_from_policy_path(env_key, policy_path):
    """results/models/cartpole_value_iteration_policy.npz -> value_iteration."""
    stem = Path(policy_path).stem
    match = re.fullmatch(rf"{env_key}_(.+)_policy", stem)
    return match.group(1) if match else stem


def build_report(env_key, label, agent, run, episodes, seed, policy_path=None):
    stats = summarize_returns(
        run["returns"], run["lengths"],
        run["terminated_episodes"], run["truncated_episodes"],
    )
    success = (
        run["truncated_episodes"] if env_key == "cartpole"
        else run["terminated_episodes"]
    )
    config = ENV_CONFIGS[env_key]
    report = {
        "environment": ENVIRONMENTS[env_key],
        "env_key": env_key,
        "agent": agent,
        "label": label,
        "policy_file": str(policy_path) if policy_path else None,
        "episodes": episodes,
        "seed": seed,
        "seed_rule": "episode i dung env.reset(seed=seed+i)",
        "discretization": (
            {"low": config["low"], "high": config["high"], "bins": config["bins"]}
            if policy_path else None
        ),
        **stats,
        "success_definition": SUCCESS_DEFINITIONS[env_key],
        "success_episodes": int(success),
        "success_rate": float(success) / episodes,
        "episode_returns": [float(x) for x in run["returns"]],
        "episode_lengths": [int(x) for x in run["lengths"]],
    }
    return report


def save_report(report, data_dir="results/data"):
    path = Path(data_dir) / f"{report['env_key']}_eval_{report['label']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def print_report(report):
    print(f"Environment: {report['environment']}")
    print(f"Agent: {report['agent']} ({report['label']})")
    print(f"Episodes: {report['episodes']} | seed: {report['seed']}")
    print(f"Mean return: {report['mean_return']:.3f} +/- {report['std_return']:.3f}")
    print(f"Mean episode length: {report['mean_episode_length']:.2f}")
    print(f"Success rate: {report['success_rate']:.2%} ({report['success_definition']})")


def evaluate(env_key, policy_path, episodes=30, seed=123, env=None,
             data_dir="results/data", save=True, verbose=True):
    """Danh gia policy roi rac (.npz) tren env goc. Tra ve danh sach return.

    `env`: truyen env co san (dung cho test); mac dinh tao Gymnasium env that.
    """
    policy = np.load(policy_path)["policy"]

    # Dung dung bo gioi han (low/high/bins) ma model_estimation.py da dung de
    # uoc luong model - neu lech nhau, state_to_id se anh xa sai, policy vo nghia.
    config = ENV_CONFIGS[env_key]
    discretizer = StateDiscretizer(config["low"], config["high"], config["bins"])
    if len(policy) != int(np.prod(config["bins"])):
        raise ValueError(
            f"Policy co {len(policy)} state nhung bins {config['bins']} "
            f"tao ra {int(np.prod(config['bins']))} state - policy khong khop cau hinh."
        )

    owns_env = env is None
    env = make_env(env_key) if owns_env else env
    try:
        run = run_episodes(
            env,
            lambda obs, ep: policy[discretizer.state_to_id(obs)],
            episodes, seed,
        )
    finally:
        if owns_env:
            env.close()

    label = label_from_policy_path(env_key, policy_path)
    report = build_report(
        env_key, label, "Discrete DP policy", run, episodes, seed, policy_path
    )
    if save:
        path = save_report(report, data_dir)
    if verbose:
        print_report(report)
        if save:
            print(f"Da luu ket qua danh gia: {path}")
    return run["returns"]


def evaluate_random(env_key, episodes=30, seed=123, env=None,
                    data_dir="results/data", save=True, verbose=True):
    """Danh gia Random Agent voi cung quy tac seed nhu evaluate()."""
    owns_env = env is None
    env = make_env(env_key) if owns_env else env
    try:
        run = run_episodes(
            env,
            lambda obs, ep: env.action_space.sample(),
            episodes, seed,
            after_reset=lambda ep: env.action_space.seed(seed + ep),
        )
    finally:
        if owns_env:
            env.close()

    report = build_report(env_key, "random", "Random Agent", run, episodes, seed)
    if save:
        path = save_report(report, data_dir)
    if verbose:
        print_report(report)
        if save:
            print(f"Da luu ket qua danh gia: {path}")
    return run["returns"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", choices=["cartpole", "mountaincar"], required=True)
    parser.add_argument("--policy", help="File .npz chua policy (bat buoc neu --agent policy)")
    parser.add_argument("--agent", choices=["policy", "random"], default="policy")
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    if args.agent == "random":
        evaluate_random(args.env, args.episodes, args.seed)
    else:
        if not args.policy:
            parser.error("--policy la bat buoc khi --agent policy")
        evaluate(args.env, args.policy, args.episodes, args.seed)


if __name__ == "__main__":
    main()
