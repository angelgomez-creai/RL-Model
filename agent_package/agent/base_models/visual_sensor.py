import torch.nn as nn

class visual_sensor(nn.Module):
    def __init__(self, output_size=10):
        super().__init__()
        self.output_size = output_size

        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),  # (3,7,7) -> (16,7,7)
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),  # (32,7,7)
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1)  # (32,1,1)
        )

        self.fc = nn.Linear(32, output_size)  # Final output vector

    def forward(self, x):
        x = self.conv(x)           # (B, 32, 1, 1)
        x = x.view(x.size(0), -1)  # Flatten: (B, 32)
        return self.fc(x)          # (B, output_size)