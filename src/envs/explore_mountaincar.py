"""Khảo sát môi trường MountainCar-v0 bằng Gymnasium."""
import gymnasium as gym


def main():
    env = gym.make("MountainCar-v0")
    print("Environment: MountainCar-v0")
    print("Observation space:", env.observation_space)
    print("Observation shape:", env.observation_space.shape)
    print("Action space:", env.action_space)
    print("Số action:", env.action_space.n)

    observation, info = env.reset(seed=42)
    print("\nObservation sau reset:", observation)
    print("Info:", info)

    for step in range(5):
        action = env.action_space.sample()
        next_observation, reward, terminated, truncated, info = env.step(action)
        print(
            f"Step {step + 1}: action={action}, reward={reward}, "
            f"terminated={terminated}, truncated={truncated}"
        )
        observation = next_observation
        if terminated or truncated:
            print("Episode kết thúc.")
            break

    env.close()


if __name__ == "__main__":
    main()
