
"""Khảo sát môi trường MountainCar-v0 bằng Gymnasium.

In observation space, action space, reward, điều kiện kết thúc episode
và chạy một episode ngẫu nhiên đến khi kết thúc.

Ví dụ:
    python -m src.envs.explore_mountaincar
"""

import gymnasium as gym

OBSERVATION_NAMES = ["Vị trí xe", "Vận tốc xe"]

ACTION_NAMES = {
    0: "đẩy trái",
    1: "không tác động",
    2: "đẩy phải"
}


def termination_reason(observation, terminated, truncated,
                       goal_position, goal_velocity):

    if truncated:
        return "truncated: đạt giới hạn số bước"

    if terminated:
        return (
            f"terminated: vị trí >= {goal_position} "
            f"và vận tốc >= {goal_velocity}"
        )

    return "Episode chưa kết thúc"


def main(seed=42, print_steps=5):

    # 1. Khởi tạo môi trường
    env = gym.make("MountainCar-v0")

    space = env.observation_space
    goal_position = env.unwrapped.goal_position
    goal_velocity = env.unwrapped.goal_velocity
    max_steps = env.spec.max_episode_steps

    # 2. Observation Space
    print("Environment: MountainCar-v0")

    print("\n== Observation space ==")
    print(space)

    print("Số chiều:", space.shape[0], "| kiểu:", space.dtype, "-> liên tục")

    for name, low, high in zip(
        OBSERVATION_NAMES, space.low, space.high
    ):
        print(f"  {name:<16} [{low:.4f}, {high:.4f}]")

    # 3. Action Space
    print("\n== Action space ==")
    print(env.action_space, "-> rời rạc,", env.action_space.n, "action")

    for action, name in ACTION_NAMES.items():
        print(f"  {action}: {name}")

    # 4. Reward
    print("\n== Reward ==")
    print("  -1 cho mỗi bước di chuyển")
    print("  Tổng reward = - số bước thực hiện")

    # 5. Điều kiện kết thúc
    print("\n== Điều kiện kết thúc episode ==")

    print(
        f"  terminated: vị trí >= {goal_position} "
        f"và vận tốc >= {goal_velocity}"
    )

    print(f"  truncated: đạt giới hạn {max_steps} bước")

    # 6. Chạy thử một episode ngẫu nhiên
    print(f"\n== Chạy thử 1 episode ngẫu nhiên (seed={seed}) ==")

    observation, info = env.reset(seed=seed)
    env.action_space.seed(seed)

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
                f"Step {step}: action={action} "
                f"({ACTION_NAMES[action]}), reward={reward}, "
                f"terminated={terminated}, truncated={truncated}"
            )

        if terminated or truncated:

            print(f"Step {step} (cuối): observation={observation}")

            print(
                "Lý do kết thúc:",
                termination_reason(
                    observation,
                    terminated,
                    truncated,
                    goal_position,
                    goal_velocity
                )
            )

            break

    # 7. Tổng kết
    print(
        f"\nTổng reward = {total_reward} "
        f"sau {step} bước; "
        f"các giá trị reward gặp: {sorted(rewards)}"
    )

    env.close()


if __name__ == "__main__":
    main()
