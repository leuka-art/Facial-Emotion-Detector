import torch
import torch.nn as nn
import numpy as np


def training(model, loss_fn, optimiser, dataloader, epochs, device=torch.device('mps'), scheduler=None):
    losses = []
    accuracies = []
    model.train()
    for i in range(epochs):
        optimiser.zero_grad()
        running_loss = 0
        correct = 0
        total = 0
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            optimiser.zero_grad()
            output = model(X)
            loss = loss_fn(output, y)
            loss.backward()
            optimiser.step()
            running_loss += loss.item()
            prediction = output.argmax(dim=1)
            correct += (prediction == y).sum().item()
            total += len(y)
        print(f"Epoch {i+1}: Loss = {running_loss / len(dataloader):.4f}, accuracy = {correct / total}")
        losses.append(running_loss)
        accuracies.append(correct / total)
        if scheduler is not None:
            scheduler.step()
    return np.array(losses), np.array(accuracies)
    

class LogisticRegression(nn.Module):

    def __init__(self, bias=True):
        super().__init__()
        self.linear = nn.Linear(48 * 48, 7, bias=bias)

    def forward(self, x):
        x = x.flatten(start_dim=1)
        return self.linear.forward(x)


class BaseCNN(nn.Module):

    def __init__(self):
        super().__init__()
        self.conv_layers = nn.Sequential(nn.Conv2d(1, 16, kernel_size=3),
                                         nn.ReLU(),
                                         nn.MaxPool2d(2),
                                         nn.Conv2d(16, 32, kernel_size=3),
                                         nn.ReLU(),
                                         nn.MaxPool2d(2))
        self.fc_layers = nn.Sequential(nn.Flatten(),
                                       nn.Linear(32 * 10 * 10, 128),
                                       nn.ReLU(),
                                       nn.Linear(128, 7))

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        return x
