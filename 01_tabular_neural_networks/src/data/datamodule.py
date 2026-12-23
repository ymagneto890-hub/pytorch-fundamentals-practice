"""Prepara los datos: valida, divide en train/val/test, escala solo con train y crea los DataLoaders."""

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, random_split

from .dataset import CustomDataset
from .validation import validate_tabular_arrays


class DataModule:
    def __init__(self, X, y, task="regression", train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, batch_size=64, seed=42, normalize=True):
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
        self.scaler = None
        self.train_dataset = self.val_dataset = self.test_dataset = None

    @classmethod
    def from_csv(cls, csv_path, target_column, **kwargs):
        df = pd.read_csv(csv_path)
        X = df.drop(columns=[target_column]).to_numpy(dtype=np.float32)
        y = df[target_column].to_numpy()
        return cls(X, y, **kwargs)

    @property
    def num_features(self):
        return self.X.shape[1]

    def setup(self):
        # TODO:
        # 1. Calcula n_train, n_val, n_test y divide range(len(self.X)) con random_split + Generator(seed).
        # 2. Separa X_tr/y_tr, X_va/y_va, X_te/y_te usando esos índices.
        # 3. Si self.normalize: ajusta StandardScaler SOLO en X_tr y transforma los tres.
        # 4. Crea self.train_dataset, self.val_dataset y self.test_dataset con CustomDataset.
        raise NotImplementedError("Completa DataModule.setup()")

    def get_dataloaders(self):
        # TODO:
        # 1. Si self.train_dataset es None, llama a self.setup().
        # 2. Crea los 3 DataLoader con batch_size=self.batch_size (shuffle=True SOLO en train).
        # 3. Retorna (train_loader, val_loader, test_loader).
        raise NotImplementedError("Completa DataModule.get_dataloaders()")
