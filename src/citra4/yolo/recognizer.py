"""Adapt a local YOLO detection checkpoint to the Recognizer interface."""

from __future__ import annotations

from math import ceil, floor
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from citra4.core import Image, Recognition
from citra4.yolo.config import IMAGE_SIZE

if TYPE_CHECKING:
    from ultralytics import YOLO


class YoloRecognizer:
    def __init__(self, model: YOLO, confidence_threshold: float, device: int | str | None) -> None:
        self._model = model
        self._confidence_threshold = confidence_threshold
        self._device = device

    @property
    def classes(self) -> tuple[str, ...]:
        names = self._model.names
        return tuple(names[class_id] for class_id in sorted(names))

    @classmethod
    def load(
        cls,
        weights: Path,
        *,
        confidence_threshold: float,
        device: int | str | None = None,
    ) -> YoloRecognizer:
        """Load a trusted local detection checkpoint for repeated inference."""
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("Confidence threshold must be between 0 and 1")
        if not weights.is_file():
            raise FileNotFoundError(f"YOLO checkpoint was not found: {weights}")
        if weights.suffix != ".pt":
            raise ValueError(f"{weights}: expected a PyTorch .pt checkpoint")

        from ultralytics import YOLO

        model = YOLO(weights.resolve())
        if model.task != "detect":
            raise ValueError(f"{weights}: expected a YOLO detection checkpoint")
        return cls(model, confidence_threshold, device)

    def recognize(self, image: Image, with_steps: bool = False) -> Recognition:
        """Return the strongest detection from an 8-bit BGR image, with no Steps."""
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or not image.size:
            return Recognition()

        result, = self._model.predict(
            source=image,
            imgsz=IMAGE_SIZE,
            conf=self._confidence_threshold,
            device=self._device,
            verbose=False,
        )
        if result.boxes is None or len(result.boxes) == 0:
            return Recognition()

        boxes = result.boxes.cpu()
        best = boxes.conf.argmax().item()
        class_id = int(boxes.cls[best].item())
        left, top, right, bottom = boxes.xyxy[best].tolist()
        height, width = image.shape[:2]
        return Recognition(
            class_name=result.names[class_id],
            confidence=boxes.conf[best].item(),
            box=(
                min(width, max(0, floor(left))),
                min(height, max(0, floor(top))),
                min(width, max(0, ceil(right))),
                min(height, max(0, ceil(bottom))),
            ),
        )
