"""Random Agent cho CartPole-v1 và MountainCar-v0.

Ví dụ:
    python -m src.agents.random_agent --env all --episodes 100 --seed 42
"""
import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np

from src.utils.plotting import plot_learning_curve


ENVIRONMENTS = {
    "cartpole": "CartPole-v1",
    "mountaincar": "MountainCar-v0",
}


def run_random_agent(env_key, episodes=100, seed=42, save_transitions=True):
    env_id = ENVIRONMENTS[env_key]
    data_dir = Path("results/data")
    data_dir.mkdir(parents=True, exist_ok=True)
    transition_path = data_dir / f"{env_key}_transitions.jsonl"

    returns = []
    lengths = []
    terminated_episodes = 0
    truncated_episodes = 0
    mode = "w" if save_transitions else None
    output_file = transition_path.open(mode, encoding="utf-8") if save_transitions else None

    try:
        for episode in range(episodes):
            env = gym.make(env_id)
            observation, info = env.reset(seed=seed + episode)
            if env_key == "cartpole":
                env.action_space.seed(seed + episode)
            total_reward = 0.0
            steps = 0

            while True:
                action = int(env.action_space.sample())
                next_observation, reward, terminated, truncated, info = env.step(action)
                total_reward += float(reward)
                steps += 1

                if output_file:
                    record = {
                        "state": np.asarray(observation, dtype=float).tolist(),
                        "action": action,
                        "reward": float(reward),
                        "next_state": np.asarray(next_observation, dtype=float).tolist(),
                        "terminated": bool(terminated),
                        "truncated": bool(truncated),
                    }
                    output_file.write(json.dumps(record, allow_nan=False) + "\n")

                observation = next_observation
                if terminated or truncated:
                    break

            env.close()
            returns.append(total_reward)
            lengths.append(steps)
            terminated_episodes += int(terminated)
            truncated_episodes += int(truncated)
            print(
                f"{env_key} | Episode {episode + 1:03d}/{episodes} "
                f"| return={total_reward:.1f} | steps={steps}"
            )
    finally:
        if output_file:
            output_file.close()

    plot_learning_curve(
        returns,
        env_id,
        Path("results/plots") / f"{env_key}_random_learning_curve.png",
        episode_count=episodes,
        seed=seed,
    )

    summary = {
        "environment": env_id,
        "episodes": episodes,
        "num_episodes": len(returns),
        "seed": seed,
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "median_return": float(np.median(returns)),
        "min_return": float(np.min(returns)),
        "max_return": float(np.max(returns)),
        "mean_episode_length": float(np.mean(lengths)),
        "num_transitions": int(sum(lengths)) if save_transitions else 0,
        "terminated_episodes": terminated_episodes,
        "truncated_episodes": truncated_episodes,
        "episode_returns": returns,
        "episode_lengths": lengths,
        "transitions_file": str(transition_path) if save_transitions else None,
    }
    summary_path = data_dir / f"{env_key}_random_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nTóm tắt:", json.dumps(summary, indent=2))
    return returns, lengths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", choices=["cartpole", "mountaincar", "all"], default="all")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    selected = ENVIRONMENTS.keys() if args.env == "all" else [args.env]
    for env_key in selected:
        run_random_agent(env_key, episodes=args.episodes, seed=args.seed)


if __name__ == "__main__":
    main()
