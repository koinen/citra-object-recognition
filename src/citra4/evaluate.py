"""Evaluate recognition on the official validation or test split."""

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np
from matplotlib.figure import Figure
from numpy.typing import NDArray
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from citra4.cards.classic import CardsClassicRecognizer
from citra4.core import Recognition, Recognizer, read_image
from citra4.dataset import LabeledSplit, read_cards_split, read_dataset_config, read_rps_split
from citra4.rps.classic import RpsClassicRecognizer
from citra4.yolo.config import checkpoint_path
from citra4.yolo.evaluate import detection_metrics
from citra4.yolo.recognizer import YoloRecognizer


@dataclass(frozen=True)
class Prediction:
    image: str
    true_class: str
    pred_class: str | None
    confidence: float | None
    time_ms: float | None
    box: tuple[int, int, int, int] | None = None

    @property
    def correct(self) -> bool:
        return self.pred_class == self.true_class


@dataclass(frozen=True)
class Metrics:
    image_count: int
    accuracy: float
    macro_f1: float
    failure_count: int
    mean_time_ms: float | None
    timed_images: int


def _predict_split(split: LabeledSplit, recognizer: Recognizer) -> list[Prediction]:
    predictions = []
    warmed_up = False
    for sample in split.images:
        image = read_image(sample.path)
        recognition = Recognition()
        time_ms = None
        if image is not None:
            if not warmed_up:
                recognizer.recognize(image, with_steps=False)
                warmed_up = True
            start = perf_counter_ns()
            recognition = recognizer.recognize(image, with_steps=False)
            time_ms = (perf_counter_ns() - start) / 1_000_000

        if recognition.class_name is not None and recognition.class_name not in split.classes:
            raise ValueError(
                f"{sample.path}: model returned unknown Class {recognition.class_name!r}"
            )
        predictions.append(
            Prediction(
                sample.path.name,
                sample.true_class,
                recognition.class_name,
                recognition.confidence,
                time_ms,
                recognition.box,
            )
        )
    return predictions


def summarize_predictions(
    predictions: list[Prediction], classes: tuple[str, ...]
) -> tuple[Metrics, NDArray[np.intp]]:
    class_ids = {class_name: index for index, class_name in enumerate(classes)}
    failure_id = len(classes)
    actual = [class_ids[row.true_class] for row in predictions]
    predicted = [
        failure_id if row.pred_class is None else class_ids[row.pred_class] for row in predictions
    ]
    times = [row.time_ms for row in predictions if row.time_ms is not None]
    metrics = Metrics(
        image_count=len(predictions),
        accuracy=float(accuracy_score(actual, predicted)),
        macro_f1=float(
            f1_score(
                actual, predicted, labels=list(class_ids.values()), average="macro", zero_division=0
            )
        ),
        failure_count=predicted.count(failure_id),
        mean_time_ms=mean(times) if times else None,
        timed_images=len(times),
    )
    counts = confusion_matrix(actual, predicted, labels=list(range(failure_id + 1)))
    return metrics, counts[:-1]


def _save_confusion_matrix(
    path: Path, classes: tuple[str, ...], counts: NDArray[np.intp], title: str
) -> None:
    class_span = 0.27 * len(classes)
    many_classes = len(classes) > 10
    figure = Figure(figsize=(max(6, class_span), max(4, class_span)), layout="constrained")
    axes = figure.subplots()
    maximum = max(1, int(counts.max()))
    image = axes.imshow(counts, cmap="Blues", vmin=0, vmax=maximum)
    figure.colorbar(image, ax=axes, label="Images")
    axes.set(
        title=title,
        xlabel="Predicted Class",
        ylabel="True Class",
        xticks=range(len(classes) + 1),
        xticklabels=(*classes, "none"),
        yticks=range(len(classes)),
        yticklabels=classes,
    )
    if many_classes:
        axes.tick_params(axis="x", labelrotation=90)
    for row, column in np.ndindex(counts.shape):
        count = counts[row, column]
        if many_classes and count == 0:
            continue
        color = "white" if count > maximum / 2 else "black"
        axes.text(column, row, str(count), ha="center", va="center", color=color)
    figure.savefig(path, dpi=160)


def _write_results(
    output: Path,
    predictions: list[Prediction],
    metrics: Metrics,
    classes: tuple[str, ...],
    counts: NDArray[np.intp],
    title: str,
    yolo_metrics: dict[str, float | str] | None = None,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        staging = Path(directory)
        columns = ["image", "true_class", "pred_class", "confidence", "time_ms", "correct"]
        if yolo_metrics is not None:
            columns.append("box")
        with (staging / "predictions.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            for prediction in predictions:
                writer.writerow({**asdict(prediction), "correct": prediction.correct})

        report = {**asdict(metrics), **(yolo_metrics or {})}
        (staging / "metrics.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        _save_confusion_matrix(staging / "confusion.png", classes, counts, title)

        output.mkdir(exist_ok=True)
        for artifact in staging.iterdir():
            artifact.replace(output / artifact.name)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate a Citra4 Recognizer")
    parser.add_argument("--problem", choices=["rps", "cards"], required=True)
    parser.add_argument("--method", choices=["classic", "yolo"], required=True)
    parser.add_argument("--split", choices=["valid", "test"], required=True)
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        help="YOLO classification threshold (validation default: 0.25; required on test)",
    )
    parser.add_argument("--device", default="cpu", help="YOLO device (default: cpu)")
    args = parser.parse_args(argv)

    threshold = args.confidence_threshold
    if threshold is None:
        if args.method == "yolo" and args.split == "test":
            parser.error(
                "YOLO test evaluation requires --confidence-threshold selected on validation"
            )
        threshold = 0.25

    output = Path("results") / args.problem / args.method / args.split
    try:
        if args.problem == "cards":
            split = read_cards_split(args.split)
            problem_name = "Playing cards"
        else:
            split = read_rps_split(args.split)
            problem_name = "Rock-paper-scissors"

        recognizer: CardsClassicRecognizer | RpsClassicRecognizer | YoloRecognizer
        if args.method == "yolo":
            recognizer = YoloRecognizer.load(
                checkpoint_path(args.problem), confidence_threshold=threshold, device=args.device
            )
            classes_match = recognizer.classes == split.classes
        else:
            if args.problem == "cards":
                recognizer = CardsClassicRecognizer.load()
            else:
                recognizer = RpsClassicRecognizer.load()
            classes_match = set(recognizer.classes) == set(split.classes)
        if not classes_match:
            raise ValueError(
                "The model Classes do not match data.yaml. Train on this dataset first."
            )
        predictions = _predict_split(split, recognizer)
        metrics, counts = summarize_predictions(predictions, split.classes)
        yolo_metrics = None
        if args.method == "yolo":
            data_yaml, _ = read_dataset_config(args.problem)
            yolo_metrics = {
                **detection_metrics(
                    checkpoint_path(args.problem),
                    data_yaml.parent,
                    split,
                    args.split,
                    device=args.device,
                ),
                "confidence_threshold": threshold,
                "device": args.device,
            }
        split_label = "validation" if args.split == "valid" else "test"
        title = f"{problem_name} {split_label}"
        _write_results(output, predictions, metrics, split.classes, counts, title, yolo_metrics)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")

    print(f"Evaluated {metrics.image_count} images. Results saved to {output}.")
