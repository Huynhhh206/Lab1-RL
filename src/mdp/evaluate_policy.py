"""Đánh giá policy đã học trên Gymnasium environment gốc.

Ví dụ:
    python -m src.mdp.evaluate_policy --env mountaincar --policy results/models/mountaincar_value_iteration_policy.npz
"""
import argparse
import numpy as np
import gymnasium as gym


ENVIRONMENTS = {
    "cartpole": "CartPole-v1",
    "mountaincar": "MountainCar-v0",
}


def encode(observation, config):
    low = np.asarray(config["low"], dtype=float)
    high = np.asarray(config["high"], dtype=float)
    bins = np.asarray(config["bins"], dtype=int)
    values = np.clip(np.asarray(observation, dtype=float), low, high)
    indices = np.floor((values - low) / (high - low) * bins).astype(int)
    indices = np.minimum(indices, bins - 1)
    return int(np.ravel_multi_index(tuple(indices), tuple(bins)))


def evaluate(env_key, policy_path, episodes=30, seed=123):
    env_id = ENVIRONMENTS[env_key]
    policy_data = np.load(policy_path)
    policy = policy_data["policy"]

    # Cấu hình discretizer được lưu trong file MDP cùng thư mục models.
    model_path = f"results/models/{env_key}_mdp.json"
    import json
    with open(model_path, "r", encoding="utf-8") as file:
        model = json.load(file)
    config = model["discretizer"]

    env = gym.make(env_id)
    returns = []
    lengths = []
    for episode in range(episodes):
        observation, info = env.reset(seed=seed + episode)
        total_reward = 0.0
        steps = 0
        while True:
            state = encode(observation, config)
            action = int(policy[state])
            observation, reward, terminated, truncated, info = env.step(action)
            total_reward += float(reward)
            steps += 1
            if terminated or truncated:
                break
        returns.append(total_reward)
        lengths.append(steps)
    env.close()

    print(f"Environment: {env_id}")
    print(f"Episodes: {episodes}")
    print(f"Mean return: {np.mean(returns):.3f} +/- {np.std(returns):.3f}")
    print(f"Mean episode length: {np.mean(lengths):.2f}")
    return returns


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", choices=["cartpole", "mountaincar"], required=True)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()
    evaluate(args.env, args.policy, args.episodes, args.seed)


if __name__ == "__main__":
    main()
