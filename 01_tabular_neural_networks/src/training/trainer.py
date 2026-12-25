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
        self.model.train()
        running_loss = 0.0
        total_samples = 0

        for x_batch, y_batch in dataloader:
            x_batch = x_batch.to(self.device)
            y_batch = y_batch.to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(x_batch)
            loss = self.criterion(outputs, y_batch)
            loss.backward()
            self.optimizer.step()

            batch_size = x_batch.size(0)
            running_loss += loss.item() * batch_size
            total_samples += batch_size

        return running_loss / max(total_samples, 1)

    def validate_epoch(self, dataloader: DataLoader) -> float:
        self.model.eval()
        running_loss = 0.0
        total_samples = 0

        with torch.no_grad():
            for x_batch, y_batch in dataloader:
                x_batch = x_batch.to(self.device)
                y_batch = y_batch.to(self.device)

                outputs = self.model(x_batch)
                loss = self.criterion(outputs, y_batch)

                batch_size = x_batch.size(0)
                running_loss += loss.item() * batch_size
                total_samples += batch_size

        return running_loss / max(total_samples, 1)

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 30,
        patience: int = 10,
        verbose: bool = True,
    ) -> Dict[str, List[float]]:
        best_val_loss = float("inf")
        epochs_without_improvement = 0
        self.history = {"train_loss": [], "val_loss": []}

        for epoch in range(1, epochs + 1):
            train_loss = self.train_epoch(train_loader)
            val_loss = self.validate_epoch(val_loader)

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                epochs_without_improvement = 0
                self.save_checkpoint(self.checkpoint_path)
            else:
                epochs_without_improvement += 1

            if verbose and (epoch == 1 or epoch % 5 == 0 or epoch == epochs):
                print(
                    f"Epoch {epoch:03d}/{epochs:03d} | "
                    f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f}"
                )

            if patience > 0 and epochs_without_improvement >= patience:
                if verbose:
                    print(f"[Early Stopping] Sin mejora en {patience} épocas. Mejor val_loss={best_val_loss:.4f}")
                break

        if os.path.exists(self.checkpoint_path):
            self.load_checkpoint(self.checkpoint_path)

        return self.history

    def predict(self, dataloader: DataLoader) -> Tuple[np.ndarray, np.ndarray]:
        self.model.eval()
        all_targets = []
        all_outputs = []

        with torch.no_grad():
            for x_batch, y_batch in dataloader:
                x_batch = x_batch.to(self.device)
                outputs = self.model(x_batch)
                all_outputs.append(outputs.cpu().numpy())
                all_targets.append(y_batch.cpu().numpy())

        return np.concatenate(all_targets, axis=0), np.concatenate(all_outputs, axis=0)

    def save_checkpoint(self, path: Optional[str] = None) -> None:
        target_path = path or self.checkpoint_path
        os.makedirs(os.path.dirname(target_path) or ".", exist_ok=True)
        torch.save(self.model.state_dict(), target_path)

    def load_checkpoint(self, path: Optional[str] = None) -> None:
        target_path = path or self.checkpoint_path
        state_dict = torch.load(target_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state_dict)
