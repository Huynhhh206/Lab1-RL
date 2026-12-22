import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np

from src.utils.plotting import plot_learning_curve


ENVIRONMENTS = {"cartpole": "CartPole-v1", "mountaincar": "MountainCar-v0"}


def run_random_agent(env_key, episodes=100, seed=42, save_transitions=True):
    if env_key not in ENVIRONMENTS:
        raise ValueError(f"Environment không hợp lệ: {env_key}")
    if episodes <= 0:
        raise ValueError("episodes phải lớn hơn 0")

    env_id = ENVIRONMENTS[env_key]
    data_dir = Path("results/data")
    plot_dir = Path("results/plots")
    data_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    transition_path = data_dir / f"{env_key}_transitions.jsonl"
    summary_path = data_dir / f"{env_key}_random_summary.json"
    plot_path = plot_dir / f"{env_key}_random_learning_curve.png"

    returns, lengths = [], []
    terminated_episodes = truncated_episodes = 0
    output_file = transition_path.open("w", encoding="utf-8") if save_transitions else None

    # Tao env 1 lan duy nhat, khong tao lai moi episode -> nhanh hon dang ke
    env = gym.make(env_id)
    try:
        for episode in range(episodes):
            observation, _ = env.reset(seed=seed + episode)
            # Seed action space moi episode, cho CA CartPole lan MountainCar,
            # de ket qua tai lap duoc (action_space.sample() dung RNG rieng,
            # khong tu dong duoc seed boi env.reset()).
            env.action_space.seed(seed + episode)
            total_reward, steps = 0.0, 0

            while True:
                action = int(env.action_space.sample())
                next_observation, reward, terminated, truncated, _ = env.step(action)
                total_reward += float(reward)
                steps += 1

                if output_file is not None:
                    record = {
                        "episode": episode + 1,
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
                    terminated_episodes += int(terminated)
                    truncated_episodes += int(truncated)
                    break

            returns.append(total_reward)
            lengths.append(steps)
            print(
                f"{env_key} | Episode {episode + 1:03d}/{episodes} "
                f"| return={total_reward:.1f} | steps={steps}"
            )
    finally:
        env.close()
        if output_file is not None:
            output_file.close()

    # Goi dung chu ky that: plot_learning_curve(returns, env_name, output_path, ...)
    plot_learning_curve(returns, env_id, plot_path, episode_count=episodes, seed=seed)

    summary = {
        "environment": env_id,
        "agent": "Random Agent",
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
        "learning_curve_file": str(plot_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nĐã lưu summary: {summary_path}")
    print(f"Đã lưu biểu đồ: {plot_path}")
    if save_transitions:
        print(f"Đã lưu transitions: {transition_path}")
    return returns, lengths


def main():
    parser = argparse.ArgumentParser(description="Random Agent cho CartPole-v1 va MountainCar-v0")
    parser.add_argument("--env", choices=["cartpole", "mountaincar", "all"], default="all")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-transitions", action="store_true")
    args = parser.parse_args()
    selected = ENVIRONMENTS.keys() if args.env == "all" else [args.env]
    for env_key in selected:
        run_random_agent(
            env_key=env_key,
            episodes=args.episodes,
            seed=args.seed,
            save_transitions=not args.no_transitions,
        )


if __name__ == "__main__":
    main()
