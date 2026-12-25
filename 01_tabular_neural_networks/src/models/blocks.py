"""
EJERCICIO 5 — Activaciones y bloque lineal modular (Semanas 1 y 4).

DÓNDE CONSULTAR EN EL CURSO:
- PyTorch-Fundamentals/Week1/Labs/Lab2/C1_M1_Lab_2_activation_functions.ipynb
- PyTorch-Fundamentals/Week4/Labs/Assignment/C1M4_Assignment.ipynb -> CNNBlock (patrón nn.Sequential)
"""

from __future__ import annotations

import torch
import torch.nn as nn


def get_activation(name: str) -> nn.Module:
    key = name.lower().strip()
    activations = {
        "relu": nn.ReLU,
        "leaky_relu": nn.LeakyReLU,
        "gelu": nn.GELU,
        "tanh": nn.Tanh,
        "sigmoid": nn.Sigmoid,
    }
    if key not in activations:
        raise ValueError(f"Activación '{name}' no soportada. Opciones: {list(activations.keys())}.")
    return activations[key]()

class LinearBlock(nn.Module):
    def __init__(self, in_features, out_features, activation="relu", dropout_rate=0.0, use_batch_norm=False):
        super().__init__()
        layers = [nn.Linear(in_features, out_features)]
        if use_batch_norm:
            layers.append(nn.BatchNorm1d(out_features))
        layers.append(get_activation(activation))
        if dropout_rate > 0:
            layers.append(nn.Dropout(dropout_rate))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)
