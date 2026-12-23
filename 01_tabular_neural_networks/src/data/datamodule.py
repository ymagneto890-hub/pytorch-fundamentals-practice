"""
EJERCICIO 3 — Splits reproducibles sin data leakage y DataLoaders (Semanas 2 y 3).

DÓNDE CONSULTAR EN EL CURSO:
- PyTorch-Fundamentals/Week2/Labs/Assignment/C1M2_Assignment.ipynb -> create_emnist_dataloaders
- PyTorch-Fundamentals/Week3/Labs/Assignment/C1M3_Assignment.ipynb -> get_data_loaders (random_split + Generator)
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, random_split

from sklearn.preprocessing import StandardScaler
from .dataset import TabularDataset
from .transforms import validate_tabular_arrays


class TabularDataModule:
    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        task: str = "regression",
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        batch_size: int = 64,
        seed: int = 42,
        normalize: bool = True,
    ) -> None:
        if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0, atol=1e-6):
            raise ValueError("train_ratio + val_ratio + test_ratio debe sumar 1.0.")

        self.X = np.asarray(X, dtype=np.float32)
        self.y = np.asarray(y)
        validate_tabular_arrays(self.X, self.y)

        self.task = task
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.batch_size = batch_size
        self.seed = seed
        self.normalize = normalize

        self.scaler: Optional[StandardScaler] = None
        self.train_dataset: Optional[Dataset] = None
        self.val_dataset: Optional[Dataset] = None
        self.test_dataset: Optional[Dataset] = None

    @classmethod
    def from_csv(
        cls,
        csv_path: str,
        target_column: str,
        task: str = "regression",
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        batch_size: int = 64,
        seed: int = 42,
        normalize: bool = True,
    ) -> "TabularDataModule":
        df = pd.read_csv(csv_path)
        if target_column not in df.columns:
            raise ValueError(f"Columna objetivo '{target_column}' no encontrada en {csv_path}.")
        X = df.drop(columns=[target_column]).to_numpy(dtype=np.float32)
        y = df[target_column].to_numpy()
        return cls(
            X=X,
            y=y,
            task=task,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            batch_size=batch_size,
            seed=seed,
            normalize=normalize,
        )

    @property
    def num_features(self) -> int:
        return int(self.X.shape[1])

    def setup(self) -> None:
        """
        TODO:
        1. Calcular n_train, n_val, n_test a partir de len(self.X).
        2. Usar random_split(range(n_total), [n_train, n_val, n_test], generator=torch.Generator().manual_seed(self.seed)).
        3. Separar X_train/y_train, X_val/y_val, X_test/y_test usando los índices.
        4. Si self.normalize es True:
           - Instanciar self.scaler = StandardScaler()
           - fit_transform SOLO en X_train, y transform en X_val y X_test.
        5. Guardar self.train_dataset, self.val_dataset y self.test_dataset como TabularDataset.
        """
        raise NotImplementedError("Completa TabularDataModule.setup() en src/data/datamodule.py")

    def get_dataloaders(self) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """
        TODO:
        1. Si self.train_dataset es None, llamar a self.setup().
        2. Crear DataLoaders con batch_size=self.batch_size y shuffle=True SOLO para train.
        3. Retornar (train_loader, val_loader, test_loader).
        """
        raise NotImplementedError("Completa TabularDataModule.get_dataloaders()")


DataModule = TabularDataModule
