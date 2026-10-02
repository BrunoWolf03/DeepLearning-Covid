"""Organiza data/train e data/test.

Etapas (todas idempotentes; nada é apagado, o que sai vai para data/excluded/<motivo>/):
  1. Reorganiza o treino em data/train/<modalidade>/<classe>/ e move `pines` para excluded.
     Pastas baixadas do Drive e jogadas em data/train/ no formato
     "<classe>-<data>-..._<modalidade>_<treino|teste>/<classe>/" (ex.: o normal+outros
     extra) também entram no treino, as duas metades juntas.
  2. Remove pacientes duplicados do teste (DUPLICATE_TEST_PATIENTS).
  3. Move os slices de doença dos pacientes TEST_PATIENTS_TO_TRAIN (se houver algum) do
     teste para o treino. Os arquivos ganham o prefixo "<paciente>_" no nome. O
     `normal+outros` deles fica no teste (e volta para lá se uma execução antiga o tiver
     movido). Por padrão essa lista está vazia: nenhum paciente do teste vai para o treino.
  4. Tira do treino as cópias aumentadas offline (aug_N_<uid>.png).
  5. Tira do treino qualquer slice cujo UID também esteja no teste (vazamento).
  6. Tira do treino slices que aparecem em mais de uma classe da mesma modalidade.
"""

import argparse
import datetime
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path


IMAGE_EXTENSIONS = {
    ".bmp",
    ".jpeg",
    ".jpg",
    ".png",
    ".tif",
    ".tiff",
    ".webp",
}
CLASS_TO_MODALITY = {
    "fibrose": "parenquima",
    "reabsorção": "parenquima",
    "vias aéreas": "expiracao",
}
IGNORED_CLASSES = ("pines",)
NORMAL_CLASS = "normal+outros"

# 2171028 está inteiro dentro de 2171029 (391 slices idênticos, mesmos rótulos).
DUPLICATE_TEST_PATIENTS = ("2171028",)
# Pacientes do teste cujos slices de doença já estavam (duplicados) no treino.
# Decidimos manter esses pacientes inteiros no teste em vez de movê-los; as cópias
# antigas e duplicadas que sobram no treino são removidas na etapa 5 (vazamento),
# já que o paciente completo permanece no teste.
TEST_PATIENTS_TO_TRAIN = ()

# Ex.: "normal+outros-20261001T143108Z-1-001_expiracao_treino"
DOWNLOAD_FOLDER = re.compile(r"^.+-\d{8}T\d{6}Z.*_(?P<modality>[^_]+)_(?:treino|teste)$")
AUG_PREFIX = re.compile(r"^aug_\d+_")
PATIENT_PREFIX = re.compile(r"^\d+_(?=\d+\.)")


def image_files(directory: Path):
    if not directory.is_dir():
        return
    for path in directory.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            yield path


def slice_uid(name: str):
    """UID do slice, sem o prefixo aug_N_ nem o prefixo de paciente."""
    return PATIENT_PREFIX.sub("", AUG_PREFIX.sub("", name))


def build_plan(train_dir: Path, excluded_dir: Path):
    plan = []
    source_groups = [(class_name, train_dir / class_name) for class_name in CLASS_TO_MODALITY]
    source_groups.extend(
        (class_name, train_dir / split / class_name)
        for split in ("train", "test")
        for class_name in (*CLASS_TO_MODALITY, *IGNORED_CLASSES)
    )
    source_groups.extend(
        (class_name, train_dir / class_name)
        for class_name in IGNORED_CLASSES
    )

    for class_name, source_dir in source_groups:
        if class_name in CLASS_TO_MODALITY:
            destination_dir = train_dir / CLASS_TO_MODALITY[class_name] / class_name
        else:
            destination_dir = excluded_dir / class_name

        plan.extend(
            (source, destination_dir / source.name)
            for source in image_files(source_dir)
        )

    modalities = set(CLASS_TO_MODALITY.values())
    for folder in download_folders(train_dir):
        modality = DOWNLOAD_FOLDER.match(folder.name)["modality"]
        if modality not in modalities:
            raise ValueError(f"Modalidade desconhecida na pasta {folder}")
        for class_dir in (p for p in folder.iterdir() if p.is_dir()):
            plan.extend(
                (source, train_dir / modality / class_dir.name / source.name)
                for source in image_files(class_dir)
            )

    return plan


def download_folders(train_dir: Path):
    return [p for p in train_dir.iterdir() if p.is_dir() and DOWNLOAD_FOLDER.match(p.name)]


def exclusion_moves(files, data_dir: Path, excluded_dir: Path, reason: str):
    """Destino em data/excluded/<motivo>/ preservando o caminho relativo a data/."""
    return [(path, excluded_dir / reason / path.relative_to(data_dir)) for path in files]


def train_images(train_dir: Path):
    return [
        path
        for modality in set(CLASS_TO_MODALITY.values())
        for path in image_files(train_dir / modality)
    ]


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
        return title, len(moves)
    for source, destination in moves:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(destination))
    return title, len(moves)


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


def count_images(directory: Path):
    return sum(1 for _ in image_files(directory))


def build_summary(train_dir: Path, test_dir: Path, excluded_dir: Path):
    lines = ["TREINO (data/train/)"]
    origins = Counter()
    for modality_dir in sorted(p for p in train_dir.iterdir() if p.is_dir()):
        for class_dir in sorted(p for p in modality_dir.iterdir() if p.is_dir()):
            class_origins = Counter()
            for path in image_files(class_dir):
                prefix = PATIENT_PREFIX.match(path.name)
                class_origins[path.name.split("_")[0] if prefix else "sem ID"] += 1
            origins.update(class_origins)
            name = f"{modality_dir.name}/{class_dir.name}"
            lines.append(f"  {name:<28}{sum(class_origins.values()):>5}")
    from_patients = {k: v for k, v in sorted(origins.items()) if k != "sem ID"}
    lines.append(f"  Origem: {origins['sem ID']} do treino original (sem ID de paciente)")
    if from_patients:
        details = ", ".join(f"{patient} ({count})" for patient, count in from_patients.items())
        lines.append(f"          + {sum(from_patients.values())} dos pacientes {details}")

    totals = Counter()
    for path in image_files(test_dir):
        patient, modality, class_name = path.relative_to(test_dir).parts[:3]
        totals[f"{modality}/{class_name}"] += 1
    patients = sorted(p.name for p in test_dir.iterdir() if p.is_dir())
    lines += ["", f"TESTE (data/test/<paciente>/<modalidade>/<classe>/) - {len(patients)} pacientes"]
    for name, count in sorted(totals.items()):
        lines.append(f"  {name:<28}{count:>5}")

    lines += ["", "EXCLUÍDOS (data/excluded/)"]
    excluded = [(p.name, count_images(p)) for p in excluded_dir.iterdir() if p.is_dir()]
    for name, count in sorted(excluded, key=lambda item: -item[1]):
        lines.append(f"  {name:<28}{count:>5}")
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


def main():
    parser = argparse.ArgumentParser(
        description="Organiza treino e teste por modalidade e classe, sem vazamento entre eles."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Pasta do projeto que contém data/ (padrão: pasta deste script).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Mostra as movimentações planejadas sem alterar arquivos.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Arquivo .txt da distribuição das classes (padrão: distribuicao_classes.txt na raiz).",
    )
    args = parser.parse_args()

    data_dir = args.root.resolve() / "data"
    train_dir = data_dir / "train"
    test_dir = data_dir / "test"
    excluded_dir = data_dir / "excluded"
    report_path = args.report or args.root.resolve() / "distribuicao_classes.txt"
    steps = []
    if not train_dir.is_dir():
        parser.error(f"Pasta de treino não encontrada: {train_dir}")
    if not test_dir.is_dir():
        parser.error(f"Pasta de teste não encontrada: {test_dir}")

    # 1. Layout do treino
    steps.append(apply_moves(build_plan(train_dir, excluded_dir), args.dry_run, "1. reorganizar treino"))
    if not args.dry_run:
        for source_name in ("train", "test", *CLASS_TO_MODALITY, *IGNORED_CLASSES):
            remove_empty_directories(train_dir / source_name)
        for folder in download_folders(train_dir):
            remove_empty_directories(folder)

    # 2. Pacientes duplicados no teste
    moves = []
    for patient in DUPLICATE_TEST_PATIENTS:
        moves += exclusion_moves(image_files(test_dir / patient), data_dir, excluded_dir, "teste_duplicado")
    steps.append(apply_moves(moves, args.dry_run, "2. remover pacientes duplicados do teste"))

    # 3. Pacientes do teste -> treino. Cópias antigas desses slices no treino saem antes.
    moving = {
        path: patient
        for patient in TEST_PATIENTS_TO_TRAIN
        for path in image_files(test_dir / patient)
        if path.parent.name != NORMAL_CLASS
    }
    moving_uids = {path.name for path in moving}
    old_copies = [path for path in train_images(train_dir) if slice_uid(path.name) in moving_uids
                  and not PATIENT_PREFIX.match(path.name)]
    steps.append(apply_moves(exclusion_moves(old_copies, data_dir, excluded_dir, "vazamento_teste"),
                args.dry_run, "3a. remover do treino cópias antigas dos pacientes movidos"))
    moves = []
    for path, patient in moving.items():
        modality, class_name = path.relative_to(test_dir / patient).parts[:2]
        moves.append((path, train_dir / modality / class_name / f"{patient}_{path.name}"))
    steps.append(apply_moves(moves, args.dry_run, "3b. mover pacientes do teste para o treino"))
    moves = []
    for patient in TEST_PATIENTS_TO_TRAIN:
        for modality in set(CLASS_TO_MODALITY.values()):
            for path in image_files(train_dir / modality / NORMAL_CLASS):
                if path.name.startswith(f"{patient}_"):
                    original_name = path.name[len(patient) + 1:]
                    moves.append((path, test_dir / patient / modality / NORMAL_CLASS / original_name))
    steps.append(apply_moves(moves, args.dry_run, "3c. devolver normal+outros desses pacientes ao teste"))

    # 4. Cópias aumentadas offline
    aug_files = [path for path in train_images(train_dir) if AUG_PREFIX.match(path.name)]
    steps.append(apply_moves(exclusion_moves(aug_files, data_dir, excluded_dir, "aug_offline"),
                args.dry_run, "4. remover cópias aug_ do treino"))

    # 5. Vazamento treino x teste (o que restou)
    moving_set = set(moving)
    test_uids = {path.name for path in image_files(test_dir) if path not in moving_set}
    leaked = [path for path in train_images(train_dir) if slice_uid(path.name) in test_uids]
    steps.append(apply_moves(exclusion_moves(leaked, data_dir, excluded_dir, "vazamento_teste"),
                args.dry_run, "5. remover do treino slices que estão no teste"))

    # 6. Mesmo slice em mais de uma classe da mesma modalidade
    classes_by_uid = defaultdict(set)
    files_by_uid = defaultdict(list)
    for path in train_images(train_dir):
        modality = path.parent.parent.name
        uid = (modality, slice_uid(path.name))
        classes_by_uid[uid].add(path.parent.name)
        files_by_uid[uid].append(path)
    conflicting = [path for uid, classes in classes_by_uid.items() if len(classes) > 1
                   for path in files_by_uid[uid]]
    steps.append(apply_moves(exclusion_moves(conflicting, data_dir, excluded_dir, "rotulo_conflitante"),
                args.dry_run, "6. remover slices com rótulo conflitante"))

    if not args.dry_run:
        for patient in (*DUPLICATE_TEST_PATIENTS, *TEST_PATIENTS_TO_TRAIN):
            remove_empty_directories(test_dir / patient)
        for modality in set(CLASS_TO_MODALITY.values()):
            remove_empty_directories(train_dir / modality / NORMAL_CLASS)

    summary_lines = build_summary(train_dir, test_dir, excluded_dir)
    print("\n" + "\n".join(summary_lines))
    write_report(report_path, steps, summary_lines, args.dry_run)
    print(f"\nRelatório salvo em {report_path}")


if __name__ == "__main__":
    main()
