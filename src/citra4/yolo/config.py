"""Paths and dataset descriptors shared by the YOLO commands."""

from pathlib import Path

import yaml

from citra4.dataset import Problem

IMAGE_SIZE = 640


def checkpoint_path(problem: Problem) -> Path:
    return Path("models") / f"{problem}-yolo.pt"


def write_dataset_yaml(
    path: Path, dataset: Path, classes: tuple[str, ...], *, include_test: bool = False
) -> None:
    config = {
        "path": dataset.resolve().as_posix(),
        "train": "train/images",
        "val": "valid/images",
        "names": list(classes),
    }
    if include_test:
        config["test"] = "test/images"
    path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
