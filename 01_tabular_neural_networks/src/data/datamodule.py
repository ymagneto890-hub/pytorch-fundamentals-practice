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
        n = len(self.X)
        n_train = int(n * self.train_ratio)
        n_val = int(n * self.val_ratio)
        n_test = n - n_train - n_val

        gen = torch.Generator().manual_seed(self.seed)
        tr_idx, va_idx, te_idx = random_split(range(n), [n_train, n_val, n_test], generator=gen)

        X_tr, y_tr = self.X[list(tr_idx)], self.y[list(tr_idx)]
        X_va, y_va = self.X[list(va_idx)], self.y[list(va_idx)]
        X_te, y_te = self.X[list(te_idx)], self.y[list(te_idx)]

        if self.normalize:
            self.scaler = StandardScaler()
            X_tr = self.scaler.fit_transform(X_tr)
            X_va = self.scaler.transform(X_va)
            X_te = self.scaler.transform(X_te)

        self.train_dataset = CustomDataset(X_tr, y_tr, task=self.task)
        self.val_dataset = CustomDataset(X_va, y_va, task=self.task)
        self.test_dataset = CustomDataset(X_te, y_te, task=self.task)

    def get_dataloaders(self):
        if self.train_dataset is None:
            self.setup()

        train_loader = DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True)
        val_loader = DataLoader(self.val_dataset, batch_size=self.batch_size, shuffle=False)
        test_loader = DataLoader(self.test_dataset, batch_size=self.batch_size, shuffle=False)
        return train_loader, val_loader, test_loader
