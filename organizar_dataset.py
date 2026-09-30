import argparse
import shutil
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


def image_files(directory: Path):
    if not directory.is_dir():
        return
    for path in directory.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            yield path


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

    destinations = {}
    for source, destination in plan:
        key = str(destination.resolve()).casefold()
        if key in destinations and destinations[key] != source:
            raise FileExistsError(f"Mais de um arquivo seria movido para {destination}")
        if destination.exists() and destination.resolve() != source.resolve():
            raise FileExistsError(f"O destino já existe: {destination}")
        destinations[key] = source

    return plan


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


def main():
    parser = argparse.ArgumentParser(
        description="Organiza as imagens de treino por modalidade e classe."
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
    args = parser.parse_args()

    data_dir = args.root.resolve() / "data"
    train_dir = data_dir / "train"
    excluded_dir = data_dir / "excluded"
    if not train_dir.is_dir():
        parser.error(f"Pasta de treino não encontrada: {train_dir}")

    plan = build_plan(train_dir, excluded_dir)
    if args.dry_run:
        print(f"Arquivos a mover: {len(plan)}")
        for source, destination in plan[:20]:
            print(f"{source} -> {destination}")
        if len(plan) > 20:
            print(f"... e mais {len(plan) - 20} arquivos")
        return

    for source, destination in plan:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(destination))

    for source_name in ("train", "test", *CLASS_TO_MODALITY, *IGNORED_CLASSES):
        remove_empty_directories(train_dir / source_name)

    print(f"Arquivos reorganizados: {len(plan)}")
    for class_name, modality in CLASS_TO_MODALITY.items():
        destination = train_dir / modality / class_name
        print(f"{modality}/{class_name}: {count_images(destination)} imagens")
    for class_name in IGNORED_CLASSES:
        print(f"excluded/{class_name}: {count_images(excluded_dir / class_name)} imagens")


if __name__ == "__main__":
    main()