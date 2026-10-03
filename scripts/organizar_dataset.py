"""Organiza data/train e data/test.

Etapas (todas idempotentes; nada é apagado, o que sai vai para data/excluded/<motivo>/):
  1. Reorganiza o treino em data/train/<modalidade>/<classe>/ e move `pines` para excluded.
     Pastas baixadas do Drive e jogadas em data/train/ no formato
     "<classe>-<data>-..._<modalidade>_<treino|teste>/<classe>/" (ex.: o normal+outros
     extra) também entram no treino, as duas metades juntas.
  2. Remove pacientes duplicados do teste (DUPLICATE_TEST_PATIENTS).
  3. Tira do treino as cópias aumentadas offline (aug_N_<uid>.png).
  4. Tira do treino qualquer slice cujo UID também esteja no teste (vazamento).
  5. Tira do treino slices que aparecem em mais de uma classe da mesma modalidade.

Os pacientes do teste cujos slices de doença também estavam no treino ficam inteiros no
teste; as cópias deles no treino saem na etapa 4.
"""

import argparse
import datetime
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from dataset import (
    CLASS_TO_MODALITY,
    AUG_PREFIX,
    MODALITIES,
    PROJECT_ROOT,
    data_dirs,
    image_files,
    slice_uid,
    train_images,
)


IGNORED_CLASSES = ("pines",)
# 2171028 está inteiro dentro de 2171029 (391 slices idênticos, mesmos rótulos).
DUPLICATE_TEST_PATIENTS = ("2171028",)
# Ex.: "normal+outros-20261001T143108Z-1-001_expiracao_treino"
DOWNLOAD_FOLDER = re.compile(r"^.+-\d{8}T\d{6}Z.*_(?P<modality>[^_]+)_(?:treino|teste)$")


# ---------------------------------------------------------------- movimentação

def check_moves(moves):
    destinations = {}
    for source, destination in moves:
        key = str(destination.resolve()).casefold()
        if key in destinations and destinations[key] != source:
            raise FileExistsError(f"Mais de um arquivo seria movido para {destination}")
        if destination.exists() and destination.resolve() != source.resolve():
            raise FileExistsError(f"O destino já existe: {destination}")
        destinations[key] = source


def apply_moves(moves, dry_run: bool, title: str):
    check_moves(moves)
    print(f"\n[{title}] {len(moves)} arquivos")
    if dry_run:
        for source, destination in moves[:5]:
            print(f"  {source} -> {destination}")
        if len(moves) > 5:
            print(f"  ... e mais {len(moves) - 5}")
    else:
        for source, destination in moves:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(source), str(destination))
    return title, len(moves)


def exclusion_moves(files, data_dir: Path, excluded_dir: Path, reason: str):
    """Destino em data/excluded/<motivo>/ preservando o caminho relativo a data/."""
    return [(path, excluded_dir / reason / path.relative_to(data_dir)) for path in files]


def remove_empty_directories(directory: Path):
    if not directory.is_dir():
        return
    for child in sorted(directory.rglob("*"), key=lambda path: len(path.parts), reverse=True):
        if child.is_dir():
            try:
                child.rmdir()
            except OSError:
                pass
    try:
        directory.rmdir()
    except OSError:
        pass


# ---------------------------------------------------------------- etapas

def download_folders(train_dir: Path):
    return [p for p in train_dir.iterdir() if p.is_dir() and DOWNLOAD_FOLDER.match(p.name)]


def layout_moves(train_dir: Path, excluded_dir: Path):
    """Etapa 1: tudo que não está em data/train/<modalidade>/<classe>/ vai para lá."""
    source_groups = [
        *((name, train_dir / name) for name in (*CLASS_TO_MODALITY, *IGNORED_CLASSES)),
        *((name, train_dir / split / name)
          for split in ("train", "test")
          for name in (*CLASS_TO_MODALITY, *IGNORED_CLASSES)),
    ]
    moves = []
    for class_name, source_dir in source_groups:
        if class_name in CLASS_TO_MODALITY:
            destination_dir = train_dir / CLASS_TO_MODALITY[class_name] / class_name
        else:
            destination_dir = excluded_dir / class_name
        moves += [(source, destination_dir / source.name) for source in image_files(source_dir)]

    for folder in download_folders(train_dir):
        modality = DOWNLOAD_FOLDER.match(folder.name)["modality"]
        if modality not in MODALITIES:
            raise ValueError(f"Modalidade desconhecida na pasta {folder}")
        for class_dir in (p for p in folder.iterdir() if p.is_dir()):
            moves += [(source, train_dir / modality / class_dir.name / source.name)
                      for source in image_files(class_dir)]
    return moves


def leaked_files(train_dir: Path, test_dir: Path):
    """Etapa 4: slices do treino cujo UID também aparece no teste."""
    test_uids = {path.name for path in image_files(test_dir)}
    return [path for path in train_images(train_dir) if slice_uid(path.name) in test_uids]


def conflicting_files(train_dir: Path):
    """Etapa 5: o mesmo slice em mais de uma classe da mesma modalidade."""
    files_by_uid = defaultdict(list)
    for path in train_images(train_dir):
        modality = path.parent.parent.name
        files_by_uid[(modality, slice_uid(path.name))].append(path)
    return [path for files in files_by_uid.values()
            if len({path.parent.name for path in files}) > 1
            for path in files]


# ---------------------------------------------------------------- relatório

def build_summary(train_dir: Path, test_dir: Path, excluded_dir: Path):
    lines = ["TREINO (data/train/)"]
    for modality_dir in sorted(p for p in train_dir.iterdir() if p.is_dir()):
        for class_dir in sorted(p for p in modality_dir.iterdir() if p.is_dir()):
            count = sum(1 for _ in image_files(class_dir))
            lines.append(f"  {modality_dir.name + '/' + class_dir.name:<28}{count:>5}")

    totals = Counter()
    for path in image_files(test_dir):
        _, modality, class_name = path.relative_to(test_dir).parts[:3]
        totals[f"{modality}/{class_name}"] += 1
    patients = [p for p in test_dir.iterdir() if p.is_dir()]
    lines += ["", f"TESTE (data/test/<paciente>/<modalidade>/<classe>/) - {len(patients)} pacientes"]
    lines += [f"  {name:<28}{count:>5}" for name, count in sorted(totals.items())]

    lines += ["", "EXCLUÍDOS (data/excluded/)"]
    excluded = [(p.name, sum(1 for _ in image_files(p))) for p in excluded_dir.iterdir() if p.is_dir()]
    lines += [f"  {name:<28}{count:>5}" for name, count in sorted(excluded, key=lambda item: -item[1])]
    return lines


def write_report(report_path: Path, steps, summary_lines, dry_run: bool):
    now = datetime.datetime.now().strftime("%d/%m/%Y %H:%M:%S")
    mode = "simulação (--dry-run), nada foi alterado" if dry_run else "execução normal"
    lines = [
        "DISTRIBUIÇÃO DAS CLASSES",
        f"Gerado em: {now}",
        f"Modo: {mode}",
        "",
        "ARQUIVOS MOVIDOS NESTA EXECUÇÃO",
        *(f"  [{title}] {count}" for title, count in steps),
        "",
        *summary_lines,
    ]
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(
        description="Organiza treino e teste por modalidade e classe, sem vazamento entre eles."
    )
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT,
                        help="Pasta do projeto que contém data/ (padrão: raiz do repositório).")
    parser.add_argument("--dry-run", action="store_true",
                        help="Mostra as movimentações planejadas sem alterar arquivos.")
    parser.add_argument("--report", type=Path, default=None,
                        help="Arquivo .txt da distribuição das classes "
                             "(padrão: distribuicao_classes.txt na raiz).")
    args = parser.parse_args()

    data_dir, train_dir, test_dir, excluded_dir = data_dirs(args.root)
    report_path = args.report or args.root.resolve() / "distribuicao_classes.txt"
    for directory in (train_dir, test_dir):
        if not directory.is_dir():
            parser.error(f"Pasta não encontrada: {directory}")

    def exclude(files, reason, title):
        moves = exclusion_moves(files, data_dir, excluded_dir, reason)
        return apply_moves(moves, args.dry_run, title)

    steps = [apply_moves(layout_moves(train_dir, excluded_dir), args.dry_run,
                         "1. reorganizar treino")]
    if not args.dry_run:
        for name in ("train", "test", *CLASS_TO_MODALITY, *IGNORED_CLASSES):
            remove_empty_directories(train_dir / name)
        for folder in download_folders(train_dir):
            remove_empty_directories(folder)

    duplicates = [path for patient in DUPLICATE_TEST_PATIENTS
                  for path in image_files(test_dir / patient)]
    steps.append(exclude(duplicates, "teste_duplicado", "2. remover pacientes duplicados do teste"))

    aug_files = [path for path in train_images(train_dir) if AUG_PREFIX.match(path.name)]
    steps.append(exclude(aug_files, "aug_offline", "3. remover cópias aug_ do treino"))

    steps.append(exclude(leaked_files(train_dir, test_dir), "vazamento_teste",
                         "4. remover do treino slices que estão no teste"))

    steps.append(exclude(conflicting_files(train_dir), "rotulo_conflitante",
                         "5. remover slices com rótulo conflitante"))

    if not args.dry_run:
        for patient in DUPLICATE_TEST_PATIENTS:
            remove_empty_directories(test_dir / patient)

    summary_lines = build_summary(train_dir, test_dir, excluded_dir)
    print("\n" + "\n".join(summary_lines))
    write_report(report_path, steps, summary_lines, args.dry_run)
    print(f"\nRelatório salvo em {report_path}")


if __name__ == "__main__":
    main()
