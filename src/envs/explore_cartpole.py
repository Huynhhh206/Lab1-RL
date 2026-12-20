import gymnasium as gym

env = gym.make("CartPole-v1")
print(env.observation_space)
print(env.action_space)

obs, info = env.reset(seed=42)
env.action_space.seed(42)

total = 0
done = False
while not done:
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    total += reward
    done = terminated or truncated

print("Total reward:", total)
print("Final state:", obs)

if abs(obs[0]) > 2.4:
    print("cart out of bounds")
elif abs(obs[2]) > 0.2094:
    print("pole fell")
else:
    print("500 steps")

env.close()