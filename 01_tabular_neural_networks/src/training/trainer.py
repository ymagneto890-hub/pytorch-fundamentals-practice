"""
EJERCICIO 8 — Clase Trainer para entrenamiento, validación y checkpoints (Semanas 2 y 4).

DÓNDE CONSULTAR EN EL CURSO:
- PyTorch-Fundamentals/Week2/Labs/Assignment/C1M2_Assignment.ipynb -> train_epoch, evaluate
- PyTorch-Fundamentals/Week4/Labs/Assignment/C1M4_Assignment.ipynb -> train_epoch, validate_epoch, training_loop
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        checkpoint_dir: str = "checkpoints",
        checkpoint_name: str = "best_model.pt",
    ) -> None:
        self.model = model.to(device)
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_path = os.path.join(checkpoint_dir, checkpoint_name)
        self.history: Dict[str, List[float]] = {"train_loss": [], "val_loss": []}

    def train_epoch(self, dataloader: DataLoader) -> float:
        """
        TODO:
        1. Poner self.model.train().
        2. Recorrer (x_batch, y_batch) en dataloader y moverlos a self.device.
        3. optimizer.zero_grad() -> outputs = model(x_batch) -> loss = criterion(outputs, y_batch)
           -> loss.backward() -> optimizer.step().
        4. Acumular pérdida ponderada por batch_size y devolver la media total.
        """
        raise NotImplementedError("Completa Trainer.train_epoch() en src/training/trainer.py")

    def validate_epoch(self, dataloader: DataLoader) -> float:
        """
        TODO:
        1. Poner self.model.eval() y usar `with torch.no_grad():`.
        2. Calcular la pérdida media sobre todo el dataloader.
        """
        raise NotImplementedError("Completa Trainer.validate_epoch()")

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 30,
        patience: int = 10,
        verbose: bool = True,
    ) -> Dict[str, List[float]]:
        """
        TODO:
        1. Por cada época llamar a train_epoch y validate_epoch y guardar en self.history.
        2. Si val_loss mejora best_val_loss: actualizar contador y llamar a self.save_checkpoint().
        3. Si no mejora durante `patience` épocas: detener (Early Stopping).
        4. Al terminar, cargar el mejor checkpoint con self.load_checkpoint() y retornar self.history.
        """
        raise NotImplementedError("Completa Trainer.fit()")

    def predict(self, dataloader: DataLoader) -> Tuple[np.ndarray, np.ndarray]:
        """
        TODO:
        - En modo eval() y con torch.no_grad(), acumular y concatenar (y_true, y_pred) como np.ndarray.
        """
        raise NotImplementedError("Completa Trainer.predict()")

    def save_checkpoint(self, path: Optional[str] = None) -> None:
        """TODO: crear directorio si no existe y guardar self.model.state_dict() con torch.save."""
        raise NotImplementedError("Completa Trainer.save_checkpoint()")

    def load_checkpoint(self, path: Optional[str] = None) -> None:
        """TODO: cargar pesos con torch.load(..., map_location=self.device, weights_only=True) y load_state_dict."""
        raise NotImplementedError("Completa Trainer.load_checkpoint()")
