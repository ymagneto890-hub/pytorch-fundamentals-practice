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
    yt = np.asarray(y_true).reshape(-1)
    yp = np.asarray(y_pred).reshape(-1)
    mse = float(mean_squared_error(yt, yp))
    return {
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "mae": float(mean_absolute_error(yt, yp)),
        "r2": float(r2_score(yt, yp)),
    }


def calculate_classification_metrics(
    y_true: np.ndarray,
    y_logits_or_preds: np.ndarray,
    task: str = "binary_classification",
    threshold: float = 0.5,
) -> Dict[str, float]:
    yt = np.asarray(y_true).reshape(-1).astype(int)
    raw = np.asarray(y_logits_or_preds)

    if task == "binary_classification":
        probs = 1.0 / (1.0 + np.exp(-np.clip(raw.reshape(-1), -50.0, 50.0)))
        yp = (probs >= threshold).astype(int)
        average = "binary"
    else:
        yp = np.argmax(raw, axis=1) if raw.ndim > 1 else raw.reshape(-1).astype(int)
        average = "macro"

    return {
        "accuracy": float(accuracy_score(yt, yp)),
        "precision": float(precision_score(yt, yp, average=average, zero_division=0)),
        "recall": float(recall_score(yt, yp, average=average, zero_division=0)),
        "f1": float(f1_score(yt, yp, average=average, zero_division=0)),
    }
