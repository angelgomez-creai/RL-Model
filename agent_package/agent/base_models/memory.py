import torch
import torch.nn as nn

class Memory(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, num_layers=1):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.output_size = output_size

        self.gru = nn.GRU(input_size, hidden_size, num_layers=num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # x: (batch, seq_len, input_size)
        if x.dim() == 2:
            x = x.unsqueeze(1)
        out, _ = self.gru(x)          # out: (batch, seq_len, hidden_size)
        out = out[:, -1, :]           # take last time step's output (batch, hidden_size)
        out = self.fc(out)            # (batch, output_size)
        return out
