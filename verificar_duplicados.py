"""Procura dados repetidos em data/train e data/test (só relata, não move nada).

Dois critérios:
  - UID: nome do slice sem os prefixos aug_N_ e "<paciente>_".
  - Pixels: hash dos pixels decodificados (pega a mesma imagem salva com outro nome).

Grupos relatados:
  - treino x teste (vazamento)
  - treino, mesma modalidade, classes diferentes (rótulo conflitante)
  - treino, mesma classe (cópia repetida)
  - teste, pacientes diferentes
"""

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from organizar_dataset import image_files, slice_uid


def pixel_hash(path: Path):
    with Image.open(path) as image:
        array = np.asarray(image)
    digest = hashlib.md5(array.tobytes())
    digest.update(str(array.shape).encode())
    return digest.hexdigest()


def describe(path: Path, data_dir: Path):
    """(split, grupo) onde grupo é <modalidade>/<classe> no treino e <paciente> no teste."""
    parts = path.relative_to(data_dir).parts
    if parts[0] == "train":
        return "train", f"{parts[1]}/{parts[2]}"
    return "test", parts[1]


def classify(paths, data_dir: Path):
    places = [describe(path, data_dir) for path in paths]
    splits = {split for split, _ in places}
    train_groups = {group for split, group in places if split == "train"}
    test_groups = {group for split, group in places if split == "test"}
    kinds = []
    if splits == {"train", "test"}:
        kinds.append("treino x teste")
    by_modality = defaultdict(set)
    for group in train_groups:
        modality, class_name = group.split("/")
        by_modality[modality].add(class_name)
    if any(len(classes) > 1 for classes in by_modality.values()):
        kinds.append("treino, classes diferentes")
    if sum(1 for split, _ in places if split == "train") > len(train_groups):
        kinds.append("treino, mesma classe")
    if len(test_groups) > 1:
        kinds.append("teste, pacientes diferentes")
    return kinds


def main():
    parser = argparse.ArgumentParser(description="Procura imagens repetidas em treino e teste.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--report", type=Path, default=None,
                        help="Arquivo .txt do relatório (padrão: duplicados.txt na raiz).")
    parser.add_argument("--no-pixels", action="store_true", help="Só compara por UID (mais rápido).")
    args = parser.parse_args()

    data_dir = args.root.resolve() / "data"
    report_path = args.report or args.root.resolve() / "duplicados.txt"
    paths = [*image_files(data_dir / "train"), *image_files(data_dir / "test")]
    print(f"{len(paths)} imagens")

    criteria = {"UID": lambda path: slice_uid(path.name)}
    if not args.no_pixels:
        criteria["pixels"] = pixel_hash

    lines = []
    for criterion, key_of in criteria.items():
        groups = defaultdict(list)
        for index, path in enumerate(paths, 1):
            groups[key_of(path)].append(path)
            if index % 2000 == 0:
                print(f"  [{criterion}] {index}/{len(paths)}")
        by_kind = defaultdict(list)
        for members in groups.values():
            if len(members) > 1:
                for kind in classify(members, data_dir):
                    by_kind[kind].append(members)

        lines += ["", f"POR {criterion.upper()}"]
        if not by_kind:
            lines.append("  nenhuma repetição")
        for kind, duplicate_groups in by_kind.items():
            files = sum(len(members) for members in duplicate_groups)
            lines.append(f"  {kind}: {len(duplicate_groups)} grupos, {files} arquivos")
            for members in duplicate_groups:
                lines.append("    - " + " | ".join(str(p.relative_to(data_dir)) for p in members))

    summary = [line for line in lines if not line.startswith("    - ")]
    print("\n".join(summary))
    report_path.write_text("\n".join(["DADOS REPETIDOS", *lines]) + "\n", encoding="utf-8")
    print(f"\nRelatório salvo em {report_path}")


if __name__ == "__main__":
    main()
