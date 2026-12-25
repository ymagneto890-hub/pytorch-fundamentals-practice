"""
EJERCICIO 7 — Factorías de funciones de pérdida y optimizadores (Semanas 1, 2 y 4).

DÓNDE CONSULTAR EN EL CURSO:
- PyTorch-Fundamentals/Week1/Labs/Lab1/C1_M1_Lab_1_simple_nn.ipynb (MSELoss, SGD)
- PyTorch-Fundamentals/Week2/Labs/Lab1/C1_M2_Lab_1_mnist_classifier.ipynb (CrossEntropyLoss, Adam)
- PyTorch-Fundamentals/Week4/Labs/Assignment/C1M4_Assignment.ipynb (weight_decay)
"""

from __future__ import annotations

import torch
import torch.nn as nn


def get_loss_function(name: str) -> nn.Module:
    key = name.lower().strip()
    losses = {
        "mse": nn.MSELoss,
        "l1": nn.L1Loss,
        "mae": nn.L1Loss,
        "huber": nn.SmoothL1Loss,
        "cross_entropy": nn.CrossEntropyLoss,
        "bce_logits": nn.BCEWithLogitsLoss,
    }
    if key not in losses:
        raise ValueError(f"Loss '{name}' no soportada. Opciones: {list(losses.keys())}.")
    return losses[key]()


def get_optimizer(
    model: nn.Module,
    name: str = "adam",
    learning_rate: float = 1e-3,
    weight_decay: float = 0.0,
) -> torch.optim.Optimizer:
    key = name.lower().strip()
    if key == "adam":
        return torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    if key == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    if key == "sgd":
        return torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9, weight_decay=weight_decay)
    raise ValueError(f"Optimizador '{name}' no soportado. Opciones: ['adam', 'adamw', 'sgd'].")
