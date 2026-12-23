"""Dataset tabular para PyTorch (Semana 3)."""

import numpy as np
import torch
from torch.utils.data import Dataset


class CustomDataset(Dataset):
    """
    Envuelve arrays tabulares en un Dataset de PyTorch respondiendo 3 preguntas:
    1. __init__: ¿cómo convierto X e y a tensores con el dtype y shape correctos según la tarea?
    2. __len__: ¿cuántas muestras hay?
    3. __getitem__: ¿cómo accedo a la muestra `idx`?
    """
    def __init__(self, features, targets=None, task="regression"):
        self.features = torch.as_tensor(np.asarray(features), dtype=torch.float32)

        if targets is None:
            self.targets = None
        elif task == "multiclass_classification":
            self.targets = torch.as_tensor(np.asarray(targets), dtype=torch.long).view(-1)
        else:
            self.targets = torch.as_tensor(np.asarray(targets), dtype=torch.float32).view(-1, 1)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        if self.targets is None:
            return self.features[idx]
        return self.features[idx], self.targets[idx]
