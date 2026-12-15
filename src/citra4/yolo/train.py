"""Fine-tune a YOLO detection checkpoint on the official training split."""

from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory, mkdtemp

from citra4.dataset import Problem, read_dataset_config
from citra4.yolo.config import IMAGE_SIZE, checkpoint_path, write_dataset_yaml

YOLO_STARTER = Path("data/pretrained/yolo26s.pt")
YOLO_RUNS = Path("data/runs")


def train_yolo(problem: Problem, *, epochs: int, batch: int, device: str) -> Path:
    """Train on the selected Problem and publish the best validation checkpoint."""
    source_yaml, classes = read_dataset_config(problem)
    dataset = source_yaml.parent.resolve()
    for split in ("train", "valid"):
        for folder in ("images", "labels"):
            split_path = dataset / split / folder
            if not split_path.is_dir():
                raise FileNotFoundError(f"YOLO dataset directory was not found: {split_path}")
    if not YOLO_STARTER.is_file():
        raise FileNotFoundError(f"YOLO starter checkpoint was not found: {YOLO_STARTER}")

    from ultralytics import YOLO

    YOLO_RUNS.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(prefix=f"{problem}-", dir=YOLO_RUNS.resolve()))
    # The run uses the fixed local splits and Class IDs from the official dataset.
    training_yaml = run / "data.yaml"
    write_dataset_yaml(training_yaml, dataset, classes)

    model = YOLO(YOLO_STARTER.resolve())
    model.train(
        data=str(training_yaml),
        epochs=epochs,
        batch=batch,
        device=device,
        imgsz=IMAGE_SIZE,
        workers=0,
        project=str(run.parent),
        name=run.name,
        exist_ok=True,
    )

    destination = checkpoint_path(problem)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as directory:
        staged_checkpoint = Path(directory) / destination.name
        copyfile(model.trainer.best, staged_checkpoint)
        staged_checkpoint.replace(destination)
    return destination
