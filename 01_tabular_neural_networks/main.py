"""
EJERCICIO 11 (Integración final) — Punto de entrada CLI para ejecutar el pipeline completo.
Puedes consultar la solución completa en `../Proyecto_Solucion/main.py` si te atascaste.
"""

from __future__ import annotations

import argparse
import os

import torch
import yaml

from src.data.datamodule import TabularDataModule
from src.evaluation.metrics import (
    calculate_classification_metrics,
    calculate_regression_metrics,
)
from src.evaluation.plots import plot_loss_curves, plot_predictions
from src.models.mlp import FlexibleMLP
from src.models.single_neuron import SingleNeuronModel
from src.training.losses import get_loss_function, get_optimizer
from src.training.trainer import Trainer
from src.utils.device import get_device
from src.utils.inspector import count_parameters, inspect_layer_shapes
from src.utils.seed import set_seed


def build_model(model_cfg: dict, in_features: int) -> torch.nn.Module:
    """TODO: Instanciar SingleNeuronModel o FlexibleMLP según model_cfg['type']."""
    raise NotImplementedError("Completa build_model() en main.py")


def main() -> None:
    parser = argparse.ArgumentParser(description="Pipeline práctico de PyTorch Fundamentals (tabular)")
    parser.add_argument("--config", type=str, default="configs/baseline_config.yaml")
    args = parser.parse_args()

    # TODO:
    # 1. Leer YAML con yaml.safe_load
    # 2. Fijar semilla (set_seed) y obtener device (get_device)
    # 3. Cargar datos con TabularDataModule.from_csv(...) y obtener DataLoaders
    # 4. Construir el modelo con build_model(...) e inspeccionarlo con count_parameters / inspect_layer_shapes
    # 5. Instanciar loss, optimizer y Trainer; entrenar con trainer.fit(...)
    # 6. Evaluar en test_loader, imprimir métricas y guardar gráficas en results/figures/
    raise NotImplementedError("Completa main() en main.py")


if __name__ == "__main__":
    main()
