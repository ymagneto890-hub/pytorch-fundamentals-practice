"""
EJERCICIO 2 — Dataset tabular personalizado para PyTorch (Semana 3).

DÓNDE CONSULTAR EN EL CURSO:
- PyTorch-Fundamentals/Week3/Labs/Assignment/C1M3_Assignment.ipynb -> Exercise 1: PlantsDataset
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset


class TabularDataset(Dataset):
    """
    Dataset de PyTorch para datos tabulares (regresión o clasificación).
    """

    def __init__(
        self,
        features: Any,
        targets: Optional[Any] = None,
        task: str = "regression",
        transform: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ) -> None:
        """
        TODO:
        1. Convertir `features` a tensor torch.float32 (validar que sea 2D).
        2. Guardar self.task y self.transform.
        3. Si targets is None -> self.targets = None.
           Si no:
           - Validar que len(targets) == len(self.features).
           - Si task == 'multiclass_classification': dtype=torch.long y shape (N,) usando .view(-1).
           - En otro caso (regresión / clasificación binaria): dtype=torch.float32 y shape (N, 1) usando .view(-1, 1).
        """
        raise NotImplementedError("Completa TabularDataset.__init__() en src/data/dataset.py")

    def __len__(self) -> int:
        """TODO: retornar el número total de muestras."""
        raise NotImplementedError("Completa TabularDataset.__len__()")

    def __getitem__(self, idx: int) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        TODO:
        - Obtener x = self.features[idx]
        - Si self.transform is not None: x = self.transform(x)
        - Si self.targets is None: retornar x
        - En otro caso: retornar (x, self.targets[idx])
        """
        raise NotImplementedError("Completa TabularDataset.__getitem__()")


CustomDataset = TabularDataset
