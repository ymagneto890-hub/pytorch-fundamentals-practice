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
    """
    TODO: Retornar la pérdida de PyTorch según `name`:
    - 'mse' -> nn.MSELoss()
    - 'l1' o 'mae' -> nn.L1Loss()
    - 'huber' -> nn.SmoothL1Loss()
    - 'cross_entropy' -> nn.CrossEntropyLoss()
    - 'bce_logits' -> nn.BCEWithLogitsLoss()
    """
    raise NotImplementedError("Completa get_loss_function() en src/training/losses.py")


def get_optimizer(
    model: nn.Module,
    name: str = "adam",
    learning_rate: float = 1e-3,
    weight_decay: float = 0.0,
) -> torch.optim.Optimizer:
    """
    TODO: Retornar torch.optim.Adam, AdamW o SGD (con momentum=0.9) pasando
    model.parameters(), lr=learning_rate y weight_decay=weight_decay.
    """
    raise NotImplementedError("Completa get_optimizer() en src/training/losses.py")
