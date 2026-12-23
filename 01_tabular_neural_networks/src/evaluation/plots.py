"""
Visualización gráfica de entrenamiento y evaluación (PyTorch Fundamentals).
"""

from __future__ import annotations

import os
from typing import List, Optional

import matplotlib.pyplot as plt
import numpy as np


def plot_loss_curves(
    train_losses: List[float],
    val_losses: List[float],
    title: str = "Curvas de Pérdida (Train vs Validation)",
    save_path: Optional[str] = None,
) -> None:
    """Dibuja y opcionalmente guarda las curvas de pérdida por época."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    epochs = range(1, len(train_losses) + 1)
    ax.plot(epochs, train_losses, label="Train Loss", linewidth=2)
    ax.plot(epochs, val_losses, label="Validation Loss", linewidth=2)
    ax.set_xlabel("Época")
    ax.set_ylabel("Loss")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    else:
        plt.show()


def plot_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str = "Valores Reales vs Predichos",
    save_path: Optional[str] = None,
) -> None:
    """Dibuja dispersión real vs predicho junto a la diagonal ideal y=x."""
    yt = np.asarray(y_true).reshape(-1)
    yp = np.asarray(y_pred).reshape(-1)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(yt, yp, alpha=0.35, s=14, label="Predicciones")
    low = float(min(yt.min(), yp.min()))
    high = float(max(yt.max(), yp.max()))
    ax.plot([low, high], [low, high], "r--", linewidth=2, label="Ideal (y = x)")
    ax.set_xlabel("Valor Real")
    ax.set_ylabel("Valor Predicho")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    else:
        plt.show()
