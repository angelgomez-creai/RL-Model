import torch
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self, input_shape, action_shape):
        super().__init__()
        # Single linear layer from input_dim to action_dim
        input_dim = 1
        for dim in input_shape:
            input_dim *= dim  # multiply all dimensions
        self.fc = nn.Linear(input_dim, action_shape)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(self.parameters(), lr=1e-3)

    def forward(self, x):
        batch_size = x.shape[0]
        x = x.view(batch_size, -1)
        logits = self.fc(x)           # raw scores
        probs = F.softmax(logits, dim=-1)  # action probabilities
        return logits, probs
    
    def train_step(self, logits, actions, rewards):
        loss = self.compute_loss(logits, actions, rewards)
        loss.backward()
        self.optimizer.step()
        return loss.item()
    
    def compute_loss(self, logits, actions, rewards):
        log_probs = F.log_softmax(logits, dim=-1)
        selected_log_probs = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)
        loss = -(selected_log_probs * rewards).mean()
        return loss
