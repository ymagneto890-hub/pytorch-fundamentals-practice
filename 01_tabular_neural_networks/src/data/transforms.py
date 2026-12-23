"""
Validación de datos tabulares (Semanas 1 y 3).
Para normalización z-score usamos directamente `sklearn.preprocessing.StandardScaler`.

DÓNDE CONSULTAR EN EL CURSO:
- PyTorch-Fundamentals/Week1/Labs/Assignment/C1M1_Assignment.ipynb -> prepare_data (z-score)
- PyTorch-Fundamentals/Week3/Labs/Lab1/C1_M3_Lab_data_management.ipynb -> pipelines robustos
"""

from __future__ import annotations

from typing import Optional

import numpy as np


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
