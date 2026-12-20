"""Danh gia policy da hoc tren Gymnasium environment goc.

Vi du:
    python -m src.mdp.evaluate_policy --env cartpole --policy results/models/cartpole_value_iteration_policy.npz
"""
import argparse
import numpy as np
import gymnasium as gym

from src.mdp.discretization import StateDiscretizer
from src.mdp.model_estimation import ENV_CONFIGS

ENVIRONMENTS = {
    "cartpole": "CartPole-v1",
    "mountaincar": "MountainCar-v0",
}


def evaluate(env_key, policy_path, episodes=30, seed=123):
    env_id = ENVIRONMENTS[env_key]
    policy_data = np.load(policy_path)
    policy = policy_data["policy"]

    # Dung dung bo gioi han (low/high/bins) ma model_estimation.py da dung de
    # uoc luong model - neu lech nhau, state_to_id se anh xa sai, policy vo nghia.
    config = ENV_CONFIGS[env_key]
    discretizer = StateDiscretizer(config["low"], config["high"], config["bins"])

    env = gym.make(env_id)
    returns = []
    lengths = []
    for episode in range(episodes):
        observation, info = env.reset(seed=seed + episode)
        total_reward = 0.0
        steps = 0
        while True:
            state = discretizer.state_to_id(observation)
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
