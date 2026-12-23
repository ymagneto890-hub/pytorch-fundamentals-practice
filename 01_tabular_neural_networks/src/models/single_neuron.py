"""
EJERCICIO 4 — Modelo de neurona simple (Baseline lineal: y = Wx + b) (Semana 1).

DÓNDE CONSULTAR EN EL CURSO:
- PyTorch-Fundamentals/Week1/Labs/Lab1/C1_M1_Lab_1_simple_nn.ipynb
"""

import torch
import torch.nn as nn


class SingleNeuronModel(nn.Module):
    def __init__(self, in_features: int, out_features: int = 1) -> None:
        super().__init__()
        # TODO: definir self.linear = nn.Linear(in_features, out_features)
        raise NotImplementedError("Completa SingleNeuronModel.__init__() en src/models/single_neuron.py")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO: retornar self.linear(x)
        raise NotImplementedError("Completa SingleNeuronModel.forward()")
