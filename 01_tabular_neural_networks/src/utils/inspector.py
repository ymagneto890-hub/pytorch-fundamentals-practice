"""
EJERCICIO 10 — Inspección y depuración de modelos PyTorch (Semana 4 - Lab 2).

DÓNDE CONSULTAR EN EL CURSO:
- PyTorch-Fundamentals/Week4/Labs/Lab2/C1_M4_Lab_2_debugging.ipynb
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """
    TODO: Retornar (total_params, trainable_params) usando p.numel() y p.requires_grad.
    """
    raise NotImplementedError("Completa count_parameters() en src/utils/inspector.py")


def inspect_layer_shapes(
    model: nn.Module,
    sample_input: torch.Tensor,
) -> List[Tuple[str, str, Tuple[int, ...]]]:
    """
    TODO:
    - Registrar forward hooks temporales en las capas hoja de `model`.
    - Ejecutar un forward pass con `sample_input` bajo torch.no_grad().
    - Retornar lista de tuplas (nombre_capa, tipo_capa, tuple(out.shape)) y eliminar los hooks.
    """
    raise NotImplementedError("Completa inspect_layer_shapes() en src/utils/inspector.py")


def check_gradient_flow(model: nn.Module) -> Dict[str, Dict[str, float]]:
    """
    TODO:
    - Recorrer model.named_parameters() (los que tengan requires_grad=True).
    - Por cada parámetro retornar {'has_grad': 0.0/1.0, 'abs_mean': float, 'is_finite': 0.0/1.0}.
    """
    raise NotImplementedError("Completa check_gradient_flow() en src/utils/inspector.py")
