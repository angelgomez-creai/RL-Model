import torch
import torch.nn as nn
from agent.base_models.memory import Memory
from agent.base_models.sequence_actioner import SequenceActioner
from agent.base_models.visual_sensor import visual_sensor
from agent.base_models.simple_mlp import SimpleMLP
from agent.base_models.critic import Critic
import torch.nn.functional as F

class FullModel(nn.Module):
    def __init__(self, input_shape, action_shape, device):
        super().__init__()

        # Calculate input size from shape
        input_dim = 1
        for dim in input_shape:
            input_dim *= dim

        self.output_dim = action_shape
        self.device = device

        self.visual_input = visual_sensor(16)
        self.short_memory = Memory(self.visual_input.output_size, 8, 8, 2)
        self.long_memory = Memory(self.short_memory.output_size+self.visual_input.output_size, 8, 8, 5)

        # Total input to MLP = all three outputs combined
        mlp_input_size = (
            self.visual_input.output_size +
            self.short_memory.output_size +
            self.long_memory.output_size
        )

        self.simple_mlp = SimpleMLP([mlp_input_size, 16, self.output_dim])  # +1 for force_new_action
        self.optimizer = torch.optim.Adam(self.parameters(), lr=1e-3)
        self.critic = Critic(16)

        # Keep track of persistent state
        self.last_visual = torch.zeros(16).to(self.device)
        self.to(device)

    def forward(self, x):
        v_out = self.visual_input(x)
        self.last_visual = v_out.detach()
        s_out = self.short_memory(v_out)
        combined = torch.cat([v_out, s_out], dim=1)

        l_out = self.long_memory(combined)
        final_combined = torch.cat([l_out, combined], dim=1)

        logits = self.simple_mlp(final_combined)
        actions_probs = logits[:, :self.output_dim]

        probs = F.softmax(actions_probs, dim=1)
        # Save updated internal state

        return actions_probs, probs
    
    def train_step(self, logits, actions, rewards, done):
        loss = self.compute_loss(logits, actions, rewards, done)
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def compute_loss(self, logits, actions, reward, done, gamma=0.99):
        log_probs = F.log_softmax(logits, dim=-1)
        selected_log_prob = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_value = self.critic(self.last_visual)
        value = self.critic(self.last_visual)
        target = reward + gamma * next_value * (1 - done)
        advantage = target - value

        self.critic.train_step(value, target)
        actor_loss = -selected_log_prob * advantage.detach()
        probs = F.softmax(logits, dim=-1)
        entropy = -torch.sum(probs * log_probs, dim=1)  # per-sample entropy
        entropy_bonus = entropy.mean()  # average over batch

        # Weight for entropy bonus (tune this)
        entropy_coef = 0.01

        # Total loss (subtract because higher entropy = better)
        total_loss = actor_loss.mean() - entropy_coef * entropy_bonus
        return total_loss