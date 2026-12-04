import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from pathlib import Path

from cnn_model import CNN                      # the model from cnn_model.py

HERE = Path(__file__).parent

if __name__ == "__main__":
    # first, we load MNIST (pixels 0.0 .. 1.0, same as the MLP)
    train_set = datasets.MNIST(root=HERE / "data", train=True, download=True, transform=transforms.ToTensor())
    test_set = datasets.MNIST(root=HERE / "data", train=False, download=True, transform=transforms.ToTensor())
    train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=256)

    # then, we train it the same way as the MLP
    torch.manual_seed(0)
    model = CNN()
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(8):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            loss = loss_fn(model(images), labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        model.eval()
        correct = 0
        with torch.no_grad():
            for images, labels in test_loader:
                correct += (model(images).argmax(dim=1) == labels).sum().item()
        print(f"epoch {epoch + 1}: train loss {running_loss / len(train_loader):.4f}, "
              f"test accuracy {100 * correct / len(test_set):.2f} %")

    # last, we save the trained weights
    torch.save(model.state_dict(), HERE / "cnn_float.pt")
    print("saved cnn_float.pt")
