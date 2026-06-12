import gymnasium as gym
import torch
import torch.nn as nn
import time

class DQN(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(4,32),
            nn.ReLU(),

            nn.Linear(32,32),
            nn.ReLU(),

            nn.Linear(32,2)
        )

    def forward(self,x):
        return self.network(x)

model = DQN()

model.load_state_dict(
    torch.load("cartpole_model.pth")
)

model.eval()

env = gym.make(
    "CartPole-v1",
    render_mode="human"
)

state, info = env.reset()

while True:

    state_tensor = torch.FloatTensor(state)

    with torch.no_grad():

        q_values = model(
            state_tensor
        )

    action = torch.argmax(
        q_values
    ).item()

    state, reward, terminated, truncated, info = env.step(action)

    time.sleep(0.02)

    if terminated or truncated:

        state, info = env.reset()