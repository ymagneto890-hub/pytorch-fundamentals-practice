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
    Verifica que X sea 2D, no esté vacía y no contenga NaN/Inf.
    Si se pasa y, comprueba que tenga el mismo número de elementos que X y tampoco contenga NaN/Inf.
    """
    if X.ndim != 2:
        raise ValueError(f"Se esperaba X con 2 dimensiones (N, features), recibido shape={X.shape}.")
    if X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError(f"El conjunto de datos X está vacío (shape={X.shape}).")
    if not np.isfinite(X).all():
        n_bad = int(np.size(X) - np.isfinite(X).sum())
        raise ValueError(f"Se detectaron {n_bad} valores NaN o Inf en X. Límpialos antes de entrenar.")

    if y is not None:
        if len(y) != len(X):
            raise ValueError(f"Desajuste de muestras: len(X)={len(X)} != len(y)={len(y)}.")
        if not np.isfinite(y).all():
            n_bad = int(np.size(y) - np.isfinite(y).sum())
            raise ValueError(f"Se detectaron {n_bad} valores NaN o Inf en y.")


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
