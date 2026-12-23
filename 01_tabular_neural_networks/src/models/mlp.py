"""
EJERCICIO 6 — Red Neuronal Densa Multicapa (FlexibleMLP) (Semana 4).

DÓNDE CONSULTAR EN EL CURSO:
- PyTorch-Fundamentals/Week4/Labs/Assignment/C1M4_Assignment.ipynb -> SimpleCNN
"""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn

from .blocks import LinearBlock


class FlexibleMLP(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_dims: List[int],
        out_features: int = 1,
        activation: str = "relu",
        dropout_rate: float = 0.0,
        use_batch_norm: bool = False,
    ) -> None:
        super().__init__()
        """
        TODO:
        1. Validar que hidden_dims no esté vacía (si está vacía, lanzar ValueError).
        2. Iterar sobre hidden_dims creando instancias de LinearBlock y actualizar prev_dim.
        3. Guardar self.feature_extractor = nn.Sequential(*blocks).
        4. Crear self.head = nn.Linear(prev_dim, out_features).
        """
        raise NotImplementedError("Completa FlexibleMLP.__init__() en src/models/mlp.py")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO: pasar x por self.feature_extractor y luego por self.head
        raise NotImplementedError("Completa FlexibleMLP.forward()")
