"""Constantes e funções compartilhadas pelos scripts do dataset.

Layout esperado em data/:
  train/<modalidade>/<classe>/<uid>.png
  test/<paciente>/<modalidade>/<classe>/<uid>.png
  excluded/<motivo>/...   (tudo que foi tirado do treino/teste, nada é apagado)
"""

import re
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent

IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
CLASS_TO_MODALITY = {
    "fibrose": "parenquima",
    "reabsorção": "parenquima",
    "vias aéreas": "expiracao",
}
MODALITIES = sorted(set(CLASS_TO_MODALITY.values()))
NORMAL_CLASS = "normal+outros"

AUG_PREFIX = re.compile(r"^aug_\d+_")


def data_dirs(root: Path):
    """(data, train, test, excluded) a partir da raiz do projeto."""
    data_dir = root.resolve() / "data"
    return data_dir, data_dir / "train", data_dir / "test", data_dir / "excluded"


def image_files(directory: Path):
    if not directory.is_dir():
        return
    for path in directory.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            yield path


def train_images(train_dir: Path):
    return [path for modality in MODALITIES for path in image_files(train_dir / modality)]


def slice_uid(name: str):
    """UID do slice: nome do arquivo sem o prefixo aug_N_ das cópias aumentadas."""
    return AUG_PREFIX.sub("", name)
