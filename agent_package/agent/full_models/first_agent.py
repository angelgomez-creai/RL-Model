import torch
from agent.full_models.first_agent_model import Model

class Agent:
    def __init__(self, low_value, high_value, input_dim, output_dim):
        self._low_value = low_value
        self._high_value = high_value
        self._input_dim = input_dim
        self._output_dim = output_dim
        self._model = Model(input_dim, output_dim)
    
    def act(self, obs):
        img = torch.tensor(obs, dtype=torch.float32)
        img -= float(self._low_value)
        img /= float(self._high_value)  # usually 255.0
        img = img.permute(2, 0, 1)  # (C, H, W)
        img = img.reshape(1, -1)
        logits, probs = self._model.forward(img)
        action = torch.argmax(probs).item()
        return logits, action
    
    def train(self, logits, actions, rewards):

        if logits.dim() == 1:
            logits = logits.unsqueeze(0)

        if isinstance(actions, int):
            actions = torch.tensor([actions], dtype=torch.long)
        elif actions.dim() == 0:
            actions = actions.unsqueeze(0)

        if isinstance(rewards, (int, float)):
            rewards = torch.tensor([rewards], dtype=torch.float)
        elif rewards.dim() == 0:
            rewards = rewards.unsqueeze(0)

        return self._model.train_step(logits, actions, rewards)
