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
    """
    TODO: Retornar instancia de activación según `name`:
    'relu', 'leaky_relu', 'gelu', 'tanh', 'sigmoid'.
    Lanzar ValueError si el nombre no es válido.
    """
    raise NotImplementedError("Completa get_activation() en src/models/blocks.py")


class LinearBlock(nn.Module):
    """
    Empaqueta en nn.Sequential:
    nn.Linear -> BatchNorm1d (opcional) -> Activación -> Dropout (opcional).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        activation: str = "relu",
        dropout_rate: float = 0.0,
        use_batch_norm: bool = False,
    ) -> None:
        super().__init__()
        # TODO: construir la lista de capas y guardarla en self.block = nn.Sequential(*layers)
        raise NotImplementedError("Completa LinearBlock.__init__() en src/models/blocks.py")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO: retornar self.block(x)
        raise NotImplementedError("Completa LinearBlock.forward()")
