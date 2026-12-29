"""One network class that can be an RNN, an LSTM or a GRU, and a simple MLP."""
import torch
from torch import nn

from config import INPUTS

# Settings
HIDDEN_SIZE = 64
CELLS = {"RNN": nn.RNN, "LSTM": nn.LSTM, "GRU": nn.GRU}


class Forecaster(nn.Module):
    """Read the window day by day, then turn the last memory into one forecast."""

    def __init__(self, cell, input_count=len(INPUTS), hidden_size=HIDDEN_SIZE):
        super().__init__()
        self.recurrent = CELLS[cell](input_count, hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, windows):
        memory, _ = self.recurrent(windows)  # (batch, days, hidden_size)
        last_memory = memory[:, -1]  # memory after the last day, t
        return self.output(last_memory).squeeze(1)  # one value per window


class MLP(nn.Module):
    """No memory: all the inputs enter at once, through one hidden layer."""

    def __init__(self, input_count, hidden_size=HIDDEN_SIZE):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_count, hidden_size), nn.ReLU(), nn.Linear(hidden_size, 1))

    def forward(self, inputs):
        return self.layers(inputs).squeeze(1)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    windows = torch.zeros(8, 30, len(INPUTS))
    for cell in CELLS:
        model = Forecaster(cell)
        print(cell, "output:", tuple(model(windows).shape), "parameters:", count_parameters(model))
