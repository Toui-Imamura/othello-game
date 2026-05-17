import torch
import torch.nn as nn
import torch.nn.functional as F

BOARD_SIZE = 8

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.relu(self.conv1(x))
        out = self.conv2(out)
        return self.relu(out + x)


class AlphaNet(nn.Module):
    def __init__(self):
        super().__init__()
        # feature extractor
        self.conv_in = nn.Conv2d(2, 64, kernel_size=3, padding=1)
        self.res1 = ResidualBlock(64)
        self.res2 = ResidualBlock(64)
        self.res3 = ResidualBlock(64)

        # policy head
        self.policy_conv = nn.Conv2d(64, 2, kernel_size=1)
        self.policy_fc = nn.Linear(2 * BOARD_SIZE * BOARD_SIZE, BOARD_SIZE * BOARD_SIZE)

        # value head
        self.value_conv = nn.Conv2d(64, 1, kernel_size=1)
        self.value_fc1 = nn.Linear(1 * BOARD_SIZE * BOARD_SIZE, 64)
        self.value_fc2 = nn.Linear(64, 1)

    def forward(self, x):
        # x: batch x 2 x 8 x 8
        x = F.relu(self.conv_in(x))
        x = self.res1(x)
        x = self.res2(x)
        x = self.res3(x)

        p = F.relu(self.policy_conv(x))
        p = p.view(p.size(0), -1)
        policy = self.policy_fc(p)

        v = F.relu(self.value_conv(x))
        v = v.view(v.size(0), -1)
        v = F.relu(self.value_fc1(v))
        value = torch.tanh(self.value_fc2(v)).squeeze(-1)
        return policy, value

def load_model(path, device=None):
    device = device or torch.device('cpu')
    model = AlphaNet().to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model
