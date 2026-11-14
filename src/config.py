"""Configuração central do projeto: caminhos, classes, seed e hiperparâmetros."""

import os
import random
from pathlib import Path

import numpy as np
import torch

# ---------------------------------------------------------------- caminhos
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
TRAIN_DIR = DATA_DIR / "train"
TEST_DIR = DATA_DIR / "test"
RESULTS_DIR = ROOT / "results"
INDICE_CSV = RESULTS_DIR / "indice_slices.csv"

# ---------------------------------------------------------------- classes
# Um modelo por fase. "normal+outros" é sempre o índice 0.
NORMAL = "normal+outros"
CLASSES_POR_FASE = {
    "parenquima": [NORMAL, "fibrose", "reabsorção"],
    "expiracao": [NORMAL, "vias aéreas"],
}
FASES = tuple(CLASSES_POR_FASE)

# ---------------------------------------------------------------- dados
SEED = 42
IMG_SIZE = 224
# Fração aproximada do treino que vai para validação. O split é agrupado por
# sessão do tomógrafo (ver src/dados.py), então a fração real varia um pouco.
VAL_FRACAO = 0.15
# Normalização ImageNet (os pesos pré-treinados da MobileNetV2 esperam isso).
MEDIA_IMAGENET = (0.485, 0.456, 0.406)
DP_IMAGENET = (0.229, 0.224, 0.225)

# ---------------------------------------------------------------- treino
BATCH_SIZE = 32
NUM_WORKERS = min(4, os.cpu_count() or 1)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int = SEED):
    """Fixa as seeds de random, numpy e torch para tornar os resultados reprodutíveis."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
