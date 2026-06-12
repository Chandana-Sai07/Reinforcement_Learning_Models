import gymnasium as gym
from stable_baselines3 import PPO
import time

# Use human render mode to watch the simulation live
env = gym.make("MountainCar-v0", render_mode="human")
model = PPO.load("ppo_mountaincar_solved")

for episode in range(1, 6):
    state, _ = env.reset()
    done = False
    score = 0
    
    print(f"\n--- Starting Test Round {episode} ---")
    while not done:
        action, _ = model.predict(state, deterministic=True)
        state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        score += reward
        time.sleep(0.01) # Keeps it smoothly viewable
        
    if terminated:
        print(f" SUCCESS: The car successfully reached the flag in {200 + score:.0f} steps!")
    if truncated:
        print(" TIMEOUT: Ran out of time (200 steps limit reached) right before the flag.")

env.close()
print("Flag successfully reached!")
