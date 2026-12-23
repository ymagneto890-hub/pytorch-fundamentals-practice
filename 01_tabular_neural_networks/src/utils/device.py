"""
Deteccion y configuracion de hardware (CPU / CUDA / MPS).

===================================================================================
DONDE CONSULTAR EN LOS CURSOS:
- PyTorch-Fundamentals/Week2/Labs/Assignment/C1M2_Assignment.ipynb
    -> Seccion: Device Management (device = torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
- PyTorch-Fundamentals/Week2/Labs/Lab1/C1_M2_Lab_1_mnist_classifier.ipynb
    -> Envio de modelos y tensores con .to(device)
===================================================================================
"""

import torch

def get_device(preference: str = "auto") -> torch.device:
    if preference == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    elif preference == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device("cpu")
