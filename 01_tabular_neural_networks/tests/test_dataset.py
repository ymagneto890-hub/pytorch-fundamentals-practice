"""
Pruebas unitarias para el pipeline de datos tabulares (PyTorch Fundamentals - Semanas 1, 2 y 3).
"""

import numpy as np
import pytest
import torch

from sklearn.preprocessing import StandardScaler

from src.data.datamodule import TabularDataModule
from src.data.dataset import TabularDataset
from src.data.transforms import validate_tabular_arrays


def test_dataset_len_and_item_regression():
    X = np.random.randn(20, 5).astype(np.float32)
    y = np.random.randn(20).astype(np.float32)

    ds = TabularDataset(X, y, task="regression")
    assert len(ds) == 20

    x0, y0 = ds[0]
    assert isinstance(x0, torch.Tensor)
    assert isinstance(y0, torch.Tensor)
    assert x0.dtype == torch.float32
    assert x0.shape == (5,)
    assert y0.shape == (1,)


def test_dataset_multiclass_target_dtype():
    X = np.random.randn(10, 4).astype(np.float32)
    y = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2, 0])

    ds = TabularDataset(X, y, task="multiclass_classification")
    _, y0 = ds[0]
    assert y0.dtype == torch.long
    assert y0.ndim == 0


def test_validate_tabular_arrays_rejects_nans():
    X = np.array([[1.0, 2.0], [np.nan, 4.0]], dtype=np.float32)
    y = np.array([0.0, 1.0], dtype=np.float32)

    with pytest.raises(ValueError, match="NaN"):
        validate_tabular_arrays(X, y)


def test_standard_scaler_fit_transform_and_inverse():
    X = np.array([[10.0, 100.0], [20.0, 200.0], [30.0, 300.0]], dtype=np.float32)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    assert np.allclose(X_scaled.mean(axis=0), 0.0, atol=1e-5)
    assert np.allclose(X_scaled.std(axis=0), 1.0, atol=1e-5)

    X_recovered = scaler.inverse_transform(X_scaled)
    assert np.allclose(X_recovered, X, atol=1e-4)


def test_datamodule_splits_and_no_data_leakage():
    rng = np.random.default_rng(0)
    X = rng.normal(loc=50.0, scale=10.0, size=(100, 4)).astype(np.float32)
    y = rng.normal(size=100).astype(np.float32)

    dm = TabularDataModule(X, y, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, batch_size=16, seed=42)
    train_loader, val_loader, test_loader = dm.get_dataloaders()

    assert len(dm.train_dataset) == 70
    assert len(dm.val_dataset) == 15
    assert len(dm.test_dataset) == 15

    bx, by = next(iter(train_loader))
    assert bx.shape == (16, 4)
    assert by.shape == (16, 1)

    # El normalizador se ajustó sobre train, por lo que train tiene media ~0
    train_mean = dm.train_dataset.features.mean(dim=0).numpy()
    assert np.allclose(train_mean, 0.0, atol=1e-5)
