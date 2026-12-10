from __future__ import annotations

import torch
from torch import nn

ACTIVATIONS = ("relu", "sigmoid", "tanh")


class DigitMLP(nn.Module):
    def __init__(self, activation: str, hidden_size: int = 128) -> None:
        super().__init__()
        activation_layers = {
            "relu": nn.ReLU,
            "sigmoid": nn.Sigmoid,
            "tanh": nn.Tanh,
        }
        if activation not in activation_layers:
            raise ValueError(f"Unknown activation: {activation}")
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, hidden_size),
            activation_layers[activation](),
            nn.Linear(hidden_size, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)
