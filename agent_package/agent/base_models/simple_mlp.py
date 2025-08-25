import torch
import torch.nn as nn

class SimpleMLP(nn.Module):
    def __init__(self, layer_sizes):
        super().__init__()
        self.output_size = layer_sizes[-1]
        layers = []
        for i in range(len(layer_sizes) - 1):
            layers.append(nn.Linear(layer_sizes[i], layer_sizes[i+1]))
            # Add activation for all layers except last
            if i < len(layer_sizes) - 2:
                layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)
