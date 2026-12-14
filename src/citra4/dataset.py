"""Read Class labels from the official rock-paper-scissors dataset."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml

RpsSplitName = Literal["train", "valid"]
_RPS_IMAGES_PER_CLASS = {"train": 161, "valid": 46}
_IMAGE_EXTENSIONS = {".jpeg", ".jpg", ".png"}


@dataclass(frozen=True)
class LabeledImage:
    path: Path
    true_class: str


@dataclass(frozen=True)
class RpsSplit:
    classes: tuple[str, ...]
    images: tuple[LabeledImage, ...]


def read_rps_split(split: RpsSplitName, root: Path | None = None) -> RpsSplit:
    """Load one official split and check that all Classes are present in full."""
    if split not in _RPS_IMAGES_PER_CLASS:
        raise ValueError(f"Unsupported gesture split {split!r}. Use train or valid.")

    if root is None:
        root = Path(os.environ.get("CITRA4_DATA") or "data")
    dataset_path = _rps_directory(root)
    classes = _read_classes(dataset_path / "data.yaml")
    images = _read_images(dataset_path / split, classes)

    expected = _RPS_IMAGES_PER_CLASS[split]
    counts = dict.fromkeys(classes, 0)
    for image in images:
        counts[image.true_class] += 1
    if any(count != expected for count in counts.values()):
        raise ValueError(
            f"{dataset_path / split}: expected {expected} images per Class, found {counts}"
        )
    return RpsSplit(classes, images)


def _rps_directory(root: Path) -> Path:
    if (root / "data.yaml").is_file():
        return root

    direct = root / "rock-paper-scissors" / "data.yaml"
    if direct.is_file():
        return direct.parent

    wrapped = sorted(root.glob("*/rock-paper-scissors/data.yaml"))
    if len(wrapped) == 1:
        return wrapped[0].parent
    if wrapped:
        raise ValueError(f"Multiple gesture datasets under {root}. Set CITRA4_DATA to one.")
    raise FileNotFoundError(
        f"Gesture data.yaml was not found under {root}. Unpack the official archive "
        "into data/ or set CITRA4_DATA."
    )


def _read_classes(path: Path) -> tuple[str, ...]:
    try:
        config = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    except yaml.YAMLError as error:
        raise ValueError(f"{path}: invalid YAML") from error

    names = config.get("names") if isinstance(config, dict) else None
    if isinstance(names, dict) and names.keys() == {0, 1, 2}:
        names = [names[class_id] for class_id in range(3)]
    if (
        not isinstance(names, list)
        or len(names) != 3
        or any(not isinstance(name, str) or not name.strip() for name in names)
        or len(set(names)) != 3
    ):
        raise ValueError(f"{path}: expected three distinct Class names with IDs 0, 1, and 2")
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
