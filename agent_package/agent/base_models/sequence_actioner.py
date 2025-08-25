import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

class SequenceActioner(nn.Module):
    def __init__(self, input_size=1, hidden_size=16, output_size=5, sequence_size=1):
        super().__init__()
        self.hidden_size = hidden_size
        self.sequence_size = sequence_size
        self.output_size = output_size + 1 + sequence_size  # extra category
        self.input_size = input_size + sequence_size

        self.rnn = nn.GRU(self.input_size, hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, self.output_size)
        self.hidden = None

    def forward(self, x):
        # x: [batch_size, input_size]
        if self.hidden is None:
            self.hidden = torch.zeros(1, x.size(0), self.hidden_size).detach()

        # Add sequence dimension: [batch_size, 1, input_size]
        x = x.unsqueeze(1)

        # Run RNN
        out, temp_hidden = self.rnn(x, self.hidden)  # out: [batch, 1, hidden_size]
        self.hidden = temp_hidden.detach()
        # Output projection: [batch, 1, output_size]
        logits = self.output(out)

        # Remove sequence dimension: [batch, output_size]
        return logits.squeeze(1)
    