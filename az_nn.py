import torch
import torch.nn as nn
import torch.nn.functional as F

BOARD_SIZE = 8

class AZNet(nn.Module):
    def __init__(self, channels=64, blocks=3):
        super().__init__()
        self.conv_in = nn.Conv2d(2, channels, kernel_size=3, padding=1)
        self.blocks = nn.ModuleList()
        for _ in range(blocks):
            self.blocks.append(nn.Sequential(
                nn.ReLU(),
                nn.Conv2d(channels, channels, 3, padding=1),
                nn.ReLU(),
                nn.Conv2d(channels, channels, 3, padding=1),
            ))

        # policy head
        self.policy_conv = nn.Conv2d(channels, 2, kernel_size=1)
        self.policy_fc = nn.Linear(2 * BOARD_SIZE * BOARD_SIZE, BOARD_SIZE * BOARD_SIZE)

        # value head
        self.value_conv = nn.Conv2d(channels, 1, kernel_size=1)
        self.value_fc1 = nn.Linear(1 * BOARD_SIZE * BOARD_SIZE, 64)
        self.value_fc2 = nn.Linear(64, 1)

    def forward(self, x):
        x = F.relu(self.conv_in(x))
        for b in self.blocks:
            out = b(x)
            x = F.relu(out + x)

        p = F.relu(self.policy_conv(x))
        p = p.view(p.size(0), -1)
        policy = self.policy_fc(p)

        v = F.relu(self.value_conv(x))
        v = v.view(v.size(0), -1)
        v = F.relu(self.value_fc1(v))
        value = torch.tanh(self.value_fc2(v)).squeeze(-1)
        return policy, value

def load(path, device=None):
    device = device or torch.device('cpu')
    m = AZNet()
    m.load_state_dict(torch.load(path, map_location=device))
    m.to(device).eval()
    return m
