"""Evaluate bounding-box detection using Ultralytics' standard metrics."""

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from citra4.dataset import LabeledSplit
from citra4.yolo.config import IMAGE_SIZE, write_dataset_yaml


def detection_metrics(
    weights: Path,
    dataset: Path,
    split: LabeledSplit,
    split_name: Literal["valid", "test"],
    *,
    device: str,
) -> dict[str, float]:
    from ultralytics import YOLO

    with TemporaryDirectory() as directory:
        work = Path(directory)
        data_yaml = work / "data.yaml"
        write_dataset_yaml(data_yaml, dataset, split.classes, include_test=split_name == "test")
        metrics = YOLO(weights.resolve()).val(
            data=str(data_yaml),
            split="val" if split_name == "valid" else "test",
            imgsz=IMAGE_SIZE,
            device=device,
            batch=1,
            workers=0,
            # Use the detection validator's confidence floor, independent of classification.
            conf=None,
            plots=False,
            project=str(work),
            name="validation",
        )
    targets = int(metrics.nt_per_class.sum())
    if targets != len(split.images):
        raise ValueError(f"Detection evaluation scored {targets} of {len(split.images)} labels")
    return {"map50": float(metrics.box.map50), "map50_95": float(metrics.box.map)}
