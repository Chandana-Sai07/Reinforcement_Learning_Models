import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO

# 1. Create a custom wrapper to fix the sparse reward problem
class MountainCarRewardWrapper(gym.RewardWrapper):
    def __init__(self, env):
        super().__init__(env)
        
    def reward(self, reward):
        # Extract current state information from the un-wrapped environment
        position, velocity = self.env.unwrapped.state
        
        # Bonus 1: Reward the agent for moving up the right hill
        position_bonus = 0.0
        if position > -0.4:
            position_bonus = (position + 0.4) ** 2 * 15
            
        # Bonus 2: Reward the agent for maintaining high speeds/momentum
        velocity_bonus = np.abs(velocity) * 50
        
        # Combine the default step penalty (-1) with our structural guidance
        return reward + position_bonus + velocity_bonus

# 2. Initialize and wrap the environment
base_env = gym.make("MountainCar-v0")
env = MountainCarRewardWrapper(base_env)

# 3. Configure PPO with custom architecture for quick learning
model = PPO(
    "MlpPolicy",
    env,
    learning_rate=0.001,
    n_steps=2048,
    batch_size=64,
    n_epochs=10,
    gamma=0.99,
    verbose=0,
    device="cpu"
)

# 4. Train for only 30,000 steps (Takes ~45 seconds on a CPU)
print("Training with custom rewards...")
model.learn(total_timesteps=80000)
model.save("ppo_mountaincar_solved")
print("Training completed and saved.")
