"""Image and Recognition types shared by the recognition methods."""

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
from numpy.typing import NDArray

type Image = NDArray[np.uint8]


@dataclass(frozen=True)
class Step:
    name: str
    image: Image


@dataclass(frozen=True)
class Recognition:
    class_name: str | None = None
    confidence: float | None = None
    box: tuple[int, int, int, int] | None = None  # Left, top, right, bottom in pixels.
    steps: tuple[Step, ...] = ()


class Recognizer(Protocol):
    def recognize(self, image: Image, with_steps: bool = False) -> Recognition: ...


def read_image(path: Path) -> Image | None:
    """Decode a file as 8-bit BGR, including paths containing Unicode."""
    data = path.read_bytes()
    if not data:
        return None
    return cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
