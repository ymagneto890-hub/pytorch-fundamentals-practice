"""
EJERCICIO 9 — Métricas cuantitativas de evaluación (Semanas 1 y 2).
"""

from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)


def calculate_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    TODO: Calcular y retornar dict con claves: 'mse', 'rmse', 'mae', 'r2'.
    """
    raise NotImplementedError("Completa calculate_regression_metrics() en src/evaluation/metrics.py")


def calculate_classification_metrics(
    y_true: np.ndarray,
    y_logits_or_preds: np.ndarray,
    task: str = "binary_classification",
    threshold: float = 0.5,
) -> Dict[str, float]:
    """
    TODO:
    - En 'binary_classification': aplicar sigmoide a los logits y umbral >= threshold.
    - En 'multiclass_classification': aplicar np.argmax(..., axis=1).
    - Retornar dict con claves: 'accuracy', 'precision', 'recall', 'f1'.
    """
    raise NotImplementedError("Completa calculate_classification_metrics() en src/evaluation/metrics.py")
