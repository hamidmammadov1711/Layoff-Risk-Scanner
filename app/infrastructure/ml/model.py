import torch
from torch import nn


class LayoffRiskMLP(nn.Module):
    """MLP matching checkpoint layer indices: 0,1,4,5,8."""

    def __init__(self, input_dim: int = 46, hidden1: int = 128, hidden2: int = 64, output_dim: int = 3, dropout1: float = 0.2, dropout2: float = 0.1) -> None:
        super().__init__()
        self.linear_layer_stack = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.BatchNorm1d(hidden1),
            nn.ReLU(),
            nn.Dropout(p=dropout1),
            nn.Linear(hidden1, hidden2),
            nn.BatchNorm1d(hidden2),
            nn.ReLU(),
            nn.Dropout(p=dropout2),
            nn.Linear(hidden2, output_dim),
        )


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_layer_stack(x)
