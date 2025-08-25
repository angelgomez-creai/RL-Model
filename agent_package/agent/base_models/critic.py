import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

class Critic(nn.Module):
    def __init__(self, obs_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        self.optimizer = optim.Adam(self.parameters(), lr=1e-5)

    def forward(self, x):
        return self.net(x).squeeze(-1)
    
    def train_step(self, x, target):
        critic_loss = F.mse_loss(x, target.detach())
        self.optimizer.zero_grad()
        critic_loss.backward() 
        self.optimizer.step()
        