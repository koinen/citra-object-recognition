"""Whole-card recognition using contour rectification, HOG and a linear SVM."""

from __future__ import annotations

from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import joblib
import numpy as np
from numpy.typing import NDArray
from skimage.feature import hog
from sklearn.svm import LinearSVC
from sklearn.utils.validation import check_is_fitted

from citra4.cards.geometry import CARD_HEIGHT, CARD_WIDTH, rectify_card
from citra4.core import Image, Recognition, read_image
from citra4.dataset import LabeledImage

CARDS_CLASSIC_MODEL = Path("models/cards-classic.joblib")
_CLASS_COUNT = 52
_CELL_SIZE = 16
_BLOCK_SIZE = 2
_ORIENTATIONS = 9
_BLOCKS_ACROSS = CARD_WIDTH // _CELL_SIZE - _BLOCK_SIZE + 1
_BLOCKS_DOWN = CARD_HEIGHT // _CELL_SIZE - _BLOCK_SIZE + 1
_FEATURE_COUNT = _BLOCKS_ACROSS * _BLOCKS_DOWN * _BLOCK_SIZE**2 * _ORIENTATIONS


class CardsClassicRecognizer:
    def __init__(self, model: LinearSVC) -> None:
        self._model = model

    @property
    def classes(self) -> tuple[str, ...]:
        return tuple(str(class_name) for class_name in self._model.classes_)

    @classmethod
    def load(cls, path: Path = CARDS_CLASSIC_MODEL) -> CardsClassicRecognizer:
        """Load a fitted model artifact from a trusted source."""
        model = joblib.load(path)
        if not isinstance(model, LinearSVC):
            raise ValueError(f"{path}: expected a fitted linear SVM")
        check_is_fitted(model)
        if model.n_features_in_ != _FEATURE_COUNT or len(model.classes_) != _CLASS_COUNT:
            raise ValueError(f"{path}: model does not match the card HOG baseline")
        return cls(model)

    def recognize(self, image: Image, with_steps: bool = False) -> Recognition:
        rectification = rectify_card(image, with_steps=with_steps)
        if rectification.card is None:
            return Recognition(steps=rectification.steps)

        features = _hog(rectification.card)
        class_name = self._model.predict(features.reshape(1, -1))[0]
        return Recognition(
            class_name=str(class_name), box=rectification.box, steps=rectification.steps
        )


def train_cards_classic(
    classes: tuple[str, ...],
    images: tuple[LabeledImage, ...],
    path: Path = CARDS_CLASSIC_MODEL,
) -> dict[str, int]:
    """Fit on the official train split and return contour failure counts by Class."""
    if len(classes) != _CLASS_COUNT or len(set(classes)) != _CLASS_COUNT:
        raise ValueError("Card training requires 52 distinct Class names")

    failures = dict.fromkeys(classes, 0)
    represented = set()
    features = []
    labels = []
    for sample in images:
        if sample.true_class not in failures:
            raise ValueError(f"{sample.path}: unknown card Class {sample.true_class!r}")
        image = read_image(sample.path)
        if image is None:
            raise ValueError(f"{sample.path}: cannot decode the training image")
        rectification = rectify_card(image)
        if rectification.card is None:
            failures[sample.true_class] += 1
            continue

        card = rectification.card
        features.append(_hog(card))
        features.append(_hog(cv2.rotate(card, cv2.ROTATE_180)))
        labels.extend((sample.true_class, sample.true_class))
        represented.add(sample.true_class)

    skipped = {class_name: count for class_name, count in failures.items() if count}
    missing = [class_name for class_name in classes if class_name not in represented]
    if missing:
        raise ValueError(
            f"No usable training cards for {', '.join(missing)}. "
            f"Contour failures by Class: {skipped}"
        )

    model = LinearSVC(C=1, random_state=0)
    model.fit(np.stack(features), labels)

    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".joblib", delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        joblib.dump(model, temporary_path)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return skipped


def _hog(card: Image) -> NDArray[np.float32]:
    gray = card if card.ndim == 2 else cv2.cvtColor(card, cv2.COLOR_BGR2GRAY)
    return hog(
        gray.astype(np.float32),
        orientations=_ORIENTATIONS,
        pixels_per_cell=(_CELL_SIZE, _CELL_SIZE),
        cells_per_block=(_BLOCK_SIZE, _BLOCK_SIZE),
        block_norm="L2-Hys",
    )
