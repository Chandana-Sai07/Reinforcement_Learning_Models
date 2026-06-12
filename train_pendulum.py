from stable_baselines3 import SAC
import gymnasium as gym

env = gym.make("Pendulum-v1")

model = SAC(
    "MlpPolicy",
    env,
    verbose=1
)

model.learn(
    total_timesteps=50000
)

model.save("pendulum_sac")