import gymnasium as gym
from stable_baselines3 import SAC

env = gym.make(
    "Pendulum-v1",
    render_mode="human"
)

model = SAC.load("pendulum_sac")

obs, _ = env.reset()

total_reward = 0

while True:

    action, _ = model.predict(obs)

    obs, reward, terminated, truncated, _ = env.step(action)

    total_reward += reward

    if terminated or truncated:

        print("Episode Reward:", total_reward)

        total_reward = 0

        obs, _ = env.reset()