import torch
import torch.nn as nn


# a small CNN that the same mini-NPU can run:
# conv 3x3 (1 -> 16 channels) + ReLU, max pool 2x2, then two fully connected layers like the MLP.
# 28x28 -> conv -> 26x26x16 -> pool -> 13x13x16 = 2704 -> 64 (ReLU) -> 10
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 16, kernel_size=3)    # no padding: 28x28 -> 26x26
        self.pool = nn.MaxPool2d(2)                    # 26x26 -> 13x13
        self.fc1 = nn.Linear(16 * 13 * 13, 64)         # 2704 -> 64
        self.fc2 = nn.Linear(64, 10)                   # 64 -> 10

    def forward(self, x):
        x = self.pool(torch.relu(self.conv(x)))        # conv + ReLU, then max pool
        x = x.view(x.size(0), -1)                      # flatten: channel, row, column
        x = torch.relu(self.fc1(x))
        return self.fc2(x)                             # raw scores, no ReLU


if __name__ == "__main__":
    model = CNN()
    print(model)
    print("Output shape:", model(torch.zeros(1, 1, 28, 28)).shape)
    print("Parameters:", sum(p.numel() for p in model.parameters()))
