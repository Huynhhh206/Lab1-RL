"""Khảo sát môi trường CartPole-v1 bằng Gymnasium.

In observation space, action space, reward, điều kiện kết thúc episode
và chạy một episode ngẫu nhiên đến khi kết thúc để minh họa.

Ví dụ:
    python -m src.envs.explore_cartpole
"""
import math

import gymnasium as gym

OBSERVATION_NAMES = ["Vị trí xe", "Vận tốc xe", "Góc thanh (rad)", "Vận tốc góc"]
ACTION_NAMES = {0: "đẩy trái", 1: "đẩy phải"}


def termination_reason(observation, terminated, truncated, x_limit, theta_limit):
    if truncated:
        return "truncated: đạt giới hạn số bước"
    if abs(observation[0]) > x_limit:
        return f"terminated: |vị trí xe| > {x_limit}"
    if abs(observation[2]) > theta_limit:
        return f"terminated: |góc thanh| > {theta_limit:.4f} rad"
    return "terminated"


def main(seed=42, print_steps=5):
    env = gym.make("CartPole-v1")
    space = env.observation_space
    x_limit = env.unwrapped.x_threshold
    theta_limit = env.unwrapped.theta_threshold_radians
    max_steps = env.spec.max_episode_steps

    print("Environment: CartPole-v1")
    print("\n== Observation space ==")
    print(space)
    print("Số chiều:", space.shape[0], "| kiểu:", space.dtype, "-> liên tục")
    for name, low, high in zip(OBSERVATION_NAMES, space.low, space.high):
        print(f"  {name:<16} [{low:.4f}, {high:.4f}]")

    print("\n== Action space ==")
    print(env.action_space, "-> rời rạc,", env.action_space.n, "action")
    for action, name in ACTION_NAMES.items():
        print(f"  {action}: {name}")

    print("\n== Reward ==")
    print("  +1 cho mỗi bước (kể cả bước cuối), return = số bước sống sót")

    print("\n== Điều kiện kết thúc episode ==")
    print(f"  terminated: |vị trí xe| > {x_limit} hoặc "
          f"|góc thanh| > {theta_limit:.4f} rad ({math.degrees(theta_limit):.0f}°)")
    print(f"  truncated : đạt {max_steps} bước")

    print(f"\n== Chạy thử 1 episode ngẫu nhiên (seed={seed}) ==")
    observation, info = env.reset(seed=seed)
    env.action_space.seed(seed)  # reset(seed) không seed action_space
    print("Observation sau reset:", observation)
    total_reward = 0.0
    rewards = set()
    step = 0
    while True:
        action = int(env.action_space.sample())
        observation, reward, terminated, truncated, info = env.step(action)
        step += 1
        total_reward += reward
        rewards.add(float(reward))
        if step <= print_steps:
            print(
                f"Step {step}: action={action} ({ACTION_NAMES[action]}), reward={reward}, "
                f"terminated={terminated}, truncated={truncated}"
            )
        if terminated or truncated:
            print(f"Step {step} (cuối): observation={observation}")
            print("Lý do kết thúc:", termination_reason(
                observation, terminated, truncated, x_limit, theta_limit))
            break

    print(f"Tổng reward = {total_reward} sau {step} bước; các giá trị reward gặp: {sorted(rewards)}")
    env.close()


if __name__ == "__main__":
    main()
