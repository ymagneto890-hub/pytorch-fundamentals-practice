"""Modelo de una neurona simple (Baseline lineal: y = Wx + b) — Semana 1."""

import torch.nn as nn


class SingleNeuronModel(nn.Module):
    def __init__(self, in_features: int, out_features: int = 1) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        return self.linear(x)
