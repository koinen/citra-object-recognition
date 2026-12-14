"""Full-frame HOG and linear SVM for rock-paper-scissors gestures."""

from __future__ import annotations

from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import joblib
import numpy as np
from skimage.feature import hog
from sklearn.svm import LinearSVC
from sklearn.utils.validation import check_is_fitted

from citra4.core import Image, Recognition, Step, read_image
from citra4.dataset import RpsSplit

RPS_CLASSIC_MODEL = Path("models/rps-classic.joblib")
_IMAGE_SIZE = 128
_CELL_SIZE = 8
_BLOCK_SIZE = 2
_ORIENTATIONS = 9
_BLOCKS_PER_SIDE = _IMAGE_SIZE // _CELL_SIZE - _BLOCK_SIZE + 1
_FEATURE_COUNT = _BLOCKS_PER_SIDE**2 * _BLOCK_SIZE**2 * _ORIENTATIONS


class RpsClassicRecognizer:
    def __init__(self, model: LinearSVC) -> None:
        self._model = model

    @property
    def classes(self) -> tuple[str, ...]:
        return tuple(str(class_name) for class_name in self._model.classes_)

    @classmethod
    def load(cls, path: Path = RPS_CLASSIC_MODEL) -> RpsClassicRecognizer:
        """Load a fitted model artifact from a trusted source."""
        model = joblib.load(path)
        if not isinstance(model, LinearSVC):
            raise ValueError(f"{path}: expected a fitted linear SVM")
        check_is_fitted(model)
        if model.n_features_in_ != _FEATURE_COUNT or len(model.classes_) != 3:
            raise ValueError(f"{path}: model does not match the gesture HOG baseline")
        return cls(model)

    def recognize(self, image: Image, with_steps: bool = False) -> Recognition:
        prepared = _prepare_image(image)
        if prepared is None:
            return Recognition()

        features = _hog(prepared, with_visualization=with_steps)
        steps = ()
        if isinstance(features, tuple):
            features, visualization = features
            display = cv2.normalize(visualization, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
            steps = (Step("HOG features", display),)

        class_name = self._model.predict(features.reshape(1, -1))[0]
        return Recognition(class_name=str(class_name), steps=steps)


def train_rps_classic(split: RpsSplit, path: Path = RPS_CLASSIC_MODEL) -> None:
    features = []
    labels = []
    for sample in split.images:
        image = read_image(sample.path)
        prepared = _prepare_image(image) if image is not None else None
        if prepared is None:
            raise ValueError(f"{sample.path}: cannot decode the training image")
        features.append(_hog(prepared))
        labels.append(sample.true_class)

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


def _prepare_image(image: Image) -> Image | None:
    if image.size == 0 or image.dtype != np.uint8:
        return None
    if image.ndim == 3 and image.shape[2] in (3, 4):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 2:
        gray = image
    else:
        return None

    height, width = gray.shape
    scale = _IMAGE_SIZE / max(height, width)
    resized_width = max(1, round(width * scale))
    resized_height = max(1, round(height * scale))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(gray, (resized_width, resized_height), interpolation=interpolation)
    top = (_IMAGE_SIZE - resized_height) // 2
    left = (_IMAGE_SIZE - resized_width) // 2
    canvas = np.zeros((_IMAGE_SIZE, _IMAGE_SIZE), dtype=np.uint8)
    canvas[top : top + resized_height, left : left + resized_width] = resized
    return canvas


def _hog(image: Image, *, with_visualization: bool = False):
    return hog(
        image,
        orientations=_ORIENTATIONS,
        pixels_per_cell=(_CELL_SIZE, _CELL_SIZE),
        cells_per_block=(_BLOCK_SIZE, _BLOCK_SIZE),
        block_norm="L2-Hys",
        visualize=with_visualization,
    )
