"""Read Class labels from the official gesture and playing card datasets."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml

SplitName = Literal["train", "valid", "test"]
RpsSplitName = SplitName
Problem = Literal["rps", "cards"]
_DATASETS = {
    "rps": ("rock-paper-scissors", "Gesture", 3),
    "cards": ("playing-cards", "Playing card", 52),
}
_RPS_IMAGES_PER_CLASS = {"train": 161, "valid": 46, "test": 23}
_CARDS_IMAGES_PER_CLASS = {"train": 70, "valid": 20, "test": 10}
_IMAGE_EXTENSIONS = {".jpeg", ".jpg", ".png"}


@dataclass(frozen=True)
class LabeledImage:
    path: Path
    true_class: str


@dataclass(frozen=True)
class LabeledSplit:
    classes: tuple[str, ...]
    images: tuple[LabeledImage, ...]


RpsSplit = LabeledSplit


def read_rps_split(split: RpsSplitName, root: Path | None = None) -> RpsSplit:
    """Load one official split and check that all Classes are present in full."""
    if split not in _RPS_IMAGES_PER_CLASS:
        raise ValueError(f"Unsupported gesture split {split!r}. Use train, valid, or test.")
    data_yaml, classes = read_dataset_config("rps", root)
    return _read_split(data_yaml.parent / split, classes, _RPS_IMAGES_PER_CLASS[split])


def read_cards_split(split: SplitName, root: Path | None = None) -> LabeledSplit:
    """Load one official playing card split with its full set of 52 Classes."""
    if split not in _CARDS_IMAGES_PER_CLASS:
        raise ValueError(f"Unsupported playing card split {split!r}. Use train, valid, or test.")
    data_yaml, classes = read_dataset_config("cards", root)
    return _read_split(data_yaml.parent / split, classes, _CARDS_IMAGES_PER_CLASS[split])


def read_dataset_config(problem: Problem, root: Path | None = None) -> tuple[Path, tuple[str, ...]]:
    """Locate the official dataset YAML and validate its ordered Class names."""
    folder, description, class_count = _DATASETS[problem]
    data_yaml = _dataset_directory(root, folder, description) / "data.yaml"
    return data_yaml, _read_classes(data_yaml, class_count)


def _read_split(split_dir: Path, classes: tuple[str, ...], images_per_class: int) -> LabeledSplit:
    images = _read_images(split_dir, classes)
    counts = dict.fromkeys(classes, 0)
    for image in images:
        counts[image.true_class] += 1
    if any(count != images_per_class for count in counts.values()):
        raise ValueError(f"{split_dir}: expected {images_per_class} images per Class, found {counts}")
    return LabeledSplit(classes, images)


def _dataset_directory(root: Path | None, folder: str, description: str) -> Path:
    if root is None:
        root = Path(os.environ.get("CITRA4_DATA") or "data")
    if (root / "data.yaml").is_file():
        return root

    direct = root / folder / "data.yaml"
    if direct.is_file():
        return direct.parent

    wrapped = sorted(root.glob(f"*/{folder}/data.yaml"))
    if len(wrapped) == 1:
        return wrapped[0].parent
    if wrapped:
        raise ValueError(
            f"Multiple {description.lower()} datasets under {root}. Set CITRA4_DATA to one."
        )
    raise FileNotFoundError(
        f"{description} data.yaml was not found under {root}. Unpack the official archive "
        "into data/ or set CITRA4_DATA."
    )


def _read_classes(path: Path, class_count: int) -> tuple[str, ...]:
    try:
        config = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    except yaml.YAMLError as error:
        raise ValueError(f"{path}: invalid YAML") from error

    names = config.get("names") if isinstance(config, dict) else None
    if isinstance(names, dict) and names.keys() == set(range(class_count)):
        names = [names[class_id] for class_id in range(class_count)]
    if (
        not isinstance(names, list)
        or len(names) != class_count
        or any(not isinstance(name, str) or not name.strip() for name in names)
        or len(set(names)) != class_count
    ):
        raise ValueError(
            f"{path}: expected {class_count} distinct Class names with IDs 0 to {class_count - 1}"
        )
    return tuple(names)


def _read_images(split_dir: Path, classes: tuple[str, ...]) -> tuple[LabeledImage, ...]:
    images_dir = split_dir / "images"
    labels_dir = split_dir / "labels"
    if not images_dir.is_dir() or not labels_dir.is_dir():
        raise FileNotFoundError(f"{split_dir}: expected images/ and labels/ directories")

    image_paths = sorted(
        path
        for path in images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in _IMAGE_EXTENSIONS
    )
    label_paths = {path for path in labels_dir.glob("*.txt") if path.is_file()}
    images = []
    for image_path in image_paths:
        label_path = labels_dir / f"{image_path.stem}.txt"
        if label_path not in label_paths:
            raise ValueError(f"{image_path}: missing or shared YOLO label file {label_path}")
        label_paths.remove(label_path)
        images.append(LabeledImage(image_path, _read_label(label_path, classes)))

    if label_paths:
        raise ValueError(f"{min(label_paths)}: no matching image in {images_dir}")
    return tuple(images)


def _read_label(path: Path, classes: tuple[str, ...]) -> str:
    rows = path.read_text(encoding="utf-8-sig").splitlines()
    rows = [row.split() for row in rows if row.strip()]
    if len(rows) != 1 or len(rows[0]) != 5:
        raise ValueError(f"{path}: expected one YOLO bounding box row")
    try:
        class_id = int(rows[0][0])
    except ValueError as error:
        raise ValueError(f"{path}: invalid Class ID {rows[0][0]!r}") from error
    if not 0 <= class_id < len(classes):
        raise ValueError(f"{path}: unknown Class ID {class_id}")
    return classes[class_id]
