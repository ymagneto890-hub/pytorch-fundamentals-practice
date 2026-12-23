"""
Pruebas unitarias para modelos, inspección, gradientes y entrenamiento
(PyTorch Fundamentals - Semanas 1, 2 y 4).
"""

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.dataset import TabularDataset
from src.models.blocks import LinearBlock
from src.models.mlp import FlexibleMLP
from src.models.single_neuron import SingleNeuronModel
from src.training.losses import get_loss_function, get_optimizer
from src.training.trainer import Trainer
from src.utils.inspector import check_gradient_flow, count_parameters, inspect_layer_shapes


def test_single_neuron_forward_shape():
    model = SingleNeuronModel(in_features=8, out_features=1)
    x = torch.randn(16, 8)
    out = model(x)
    assert out.shape == (16, 1)


def test_linear_block_and_mlp_forward_shape():
    block = LinearBlock(8, 16, activation="gelu", dropout_rate=0.1, use_batch_norm=True)
    x = torch.randn(12, 8)
    assert block(x).shape == (12, 16)

    mlp = FlexibleMLP(in_features=8, hidden_dims=[32, 16], out_features=1, activation="relu", dropout_rate=0.1, use_batch_norm=True)
    out = mlp(x)
    assert out.shape == (12, 1)


def test_inspector_shapes_params_and_gradients():
    mlp = FlexibleMLP(in_features=6, hidden_dims=[16, 8], out_features=1, use_batch_norm=False)
    total, trainable = count_parameters(mlp)
    assert total == trainable and total > 0

    x = torch.randn(4, 6)
    y = torch.randn(4, 1)

    shapes = inspect_layer_shapes(mlp, x)
    assert len(shapes) > 0
    assert shapes[-1][2] == (4, 1)

    loss = get_loss_function("mse")(mlp(x), y)
    loss.backward()
    grad_report = check_gradient_flow(mlp)
    assert all(info["has_grad"] == 1.0 and info["is_finite"] == 1.0 for info in grad_report.values())


def test_trainer_smoke_fit_and_checkpoint(tmp_path):
    torch.manual_seed(42)
    X = np.random.randn(64, 4).astype(np.float32)
    y = (2.0 * X[:, 0] - 1.5 * X[:, 1] + 0.5).astype(np.float32)

    ds = TabularDataset(X, y, task="regression")
    loader = DataLoader(ds, batch_size=16, shuffle=True)

    model = FlexibleMLP(in_features=4, hidden_dims=[16], out_features=1)
    criterion = get_loss_function("mse")
    optimizer = get_optimizer(model, name="adam", learning_rate=1e-2, weight_decay=1e-4)

    trainer = Trainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        device=torch.device("cpu"),
        checkpoint_dir=str(tmp_path),
        checkpoint_name="smoke.pt",
    )
    history = trainer.fit(loader, loader, epochs=5, patience=5, verbose=False)

    assert len(history["train_loss"]) == 5
    assert history["train_loss"][-1] < history["train_loss"][0]
    assert (tmp_path / "smoke.pt").exists()
