"""
EJERCICIO 1 — Transformaciones y validación de datos tabulares (Semanas 1 y 3).

DÓNDE CONSULTAR EN EL CURSO:
- PyTorch-Fundamentals/Week1/Labs/Assignment/C1M1_Assignment.ipynb -> prepare_data (z-score)
- PyTorch-Fundamentals/Week3/Labs/Lab1/C1_M3_Lab_data_management.ipynb -> pipelines robustos
"""

from __future__ import annotations

from typing import Optional, Union

import numpy as np
import torch

ArrayLike = Union[np.ndarray, torch.Tensor]


def validate_tabular_arrays(X: np.ndarray, y: Optional[np.ndarray] = None) -> None:
    """
    Valida que X (y opcionalmente y) tengan dimensiones correctas y no contengan NaN/Inf.

    TODO:
    1. Comprobar que X.ndim == 2 y X.shape[0] > 0 (si no, lanzar ValueError).
    2. Comprobar que np.isfinite(X).all() sea True (si no, lanzar ValueError indicando 'NaN').
    3. Si y is not None: comprobar len(y) == len(X) y np.isfinite(y).all().
    """
    raise NotImplementedError("Completa validate_tabular_arrays() en src/data/transforms.py")


class DataNormalizer:
    """
    Normalizador z-score para datos numéricos: (x - mean) / (std + eps).
    Recuerda: fit() SOLO se llama con los datos de entrenamiento (evita data leakage).
    """

    def __init__(self, eps: float = 1e-8) -> None:
        self.eps = eps
        self.mean: Optional[np.ndarray] = None
        self.std: Optional[np.ndarray] = None

    def fit(self, X: ArrayLike) -> "DataNormalizer":
        
        """
        
        - Convertir X a numpy float32 (si es torch.Tensor usar X.detach().cpu().numpy()).
        - Calcular self.mean = np.mean(arr, axis=0) y self.std = np.std(arr, axis=0).
        - Retornar self.
        """
        raise NotImplementedError("Completa DataNormalizer.fit()")

    def transform(self, X: ArrayLike) -> ArrayLike:
        """
        TODO:
        - Si self.mean es None o self.std es None, lanzar RuntimeError.
        - Aplicar (X - mean) / (std + self.eps), soportando tanto np.ndarray como torch.Tensor.
        """
        raise NotImplementedError("Completa DataNormalizer.transform()")

    def fit_transform(self, X: ArrayLike) -> ArrayLike:
        return self.fit(X).transform(X)

    def inverse_transform(self, X_scaled: ArrayLike) -> ArrayLike:
        """
        TODO:
        - Operación inversa: X_scaled * (std + self.eps) + mean.
        """
        raise NotImplementedError("Completa DataNormalizer.inverse_transform()")
