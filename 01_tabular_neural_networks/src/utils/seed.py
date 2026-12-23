"""
Fijacion de semillas para reproducibilidad matematica completa.

===================================================================================
DONDE CONSULTAR EN LOS CURSOS:
- PyTorch-Fundamentals/Week1/Labs/Assignment/helper_utils.py
- PyTorch-Fundamentals/Week3/Labs/Assignment/unittests_utils.py
    -> Funciones de fijacion de semillas: random.seed, np.random.seed, torch.manual_seed
===================================================================================
"""

import random
import os
import numpy as np
import torch

def set_seed(seed: int = 42):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
