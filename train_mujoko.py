import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import random

# ==========================
# Environment
# ==========================

env = gym.make("CartPole-v1")

# ==========================
# Neural Network
# ==========================

class DQN(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(4, 32),
            nn.ReLU(),

            nn.Linear(32, 32),
            nn.ReLU(),

            nn.Linear(32, 2)
        )

    def forward(self, x):
        return self.network(x)

model = DQN()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

loss_fn = nn.MSELoss()

gamma = 0.99

# ==========================
# Training
# ==========================

episodes = 500

for episode in range(episodes):

    state, info = env.reset()

    total_reward = 0

    done = False

    while not done:

        state_tensor = torch.FloatTensor(state)

        # Forward Pass
        q_values = model(state_tensor)

        # Exploration
        epsilon = max(
            0.01,
            1 - episode / 300
        )

        if random.random() < epsilon:

            action = env.action_space.sample()

        else:

            action = torch.argmax(
                q_values
            ).item()

        # Take Action

        next_state, reward, terminated, truncated, info = env.step(action)

        done = terminated or truncated

        next_state_tensor = torch.FloatTensor(next_state)

        # Target Calculation

        with torch.no_grad():

            next_q_values = model(
                next_state_tensor
            )

            target = reward

            if not done:

                target += gamma * torch.max(
                    next_q_values
                )

        target = torch.tensor(
            target,
            dtype=torch.float32
        )

        # Predicted Value

        prediction = q_values[action]

        # Loss

        loss = loss_fn(
            prediction,
            target
        )

        # Backpropagation

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        state = next_state

        total_reward += reward

    if episode % 10 == 0:

        print(
            f"Episode {episode} | Reward = {total_reward}"
        )

print("Training Finished")

torch.save(
    model.state_dict(),
    "cartpole_model.pth"
)