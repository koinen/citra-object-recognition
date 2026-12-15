"""Desktop window for the gesture and playing-card Recognizers."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter_ns
from typing import Literal

import cv2
import numpy as np
from PySide6.QtCore import QObject, QSize, Qt, Signal, Slot
from PySide6.QtGui import QImage, QIcon, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListView,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QPushButton,
    QSizePolicy,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from citra4.cards.classic import CARDS_CLASSIC_MODEL, CardsClassicRecognizer
from citra4.core import Image, Recognition, Recognizer, read_image
from citra4.dataset import Problem
from citra4.rps.classic import RPS_CLASSIC_MODEL, RpsClassicRecognizer
from citra4.yolo.config import checkpoint_path
from citra4.yolo.recognizer import YoloRecognizer

Method = Literal["classic", "yolo"]


def _load_recognizer(problem: Problem, method: Method) -> Recognizer:
    if method == "yolo":
        return YoloRecognizer.load(checkpoint_path(problem), confidence_threshold=0.25)
    if problem == "cards":
        if not CARDS_CLASSIC_MODEL.is_file():
            raise FileNotFoundError(f"Model file is missing: {CARDS_CLASSIC_MODEL}")
        return CardsClassicRecognizer.load()
    if not RPS_CLASSIC_MODEL.is_file():
        raise FileNotFoundError(f"Model file is missing: {RPS_CLASSIC_MODEL}")
    return RpsClassicRecognizer.load()


class RecognitionWorker(QObject):
    completed = Signal(str, object, float)
    failed = Signal(str, str)

    def __init__(self) -> None:
        super().__init__()
        self._recognizers: dict[tuple[Problem, Method], Recognizer] = {}

    def recognize(self, problem: Problem, method: Method, image: Image) -> None:
        key = (problem, method)
        try:
            if key not in self._recognizers:
                self._recognizers[key] = _load_recognizer(problem, method)
            recognizer = self._recognizers[key]
            start = perf_counter_ns()
            result = recognizer.recognize(image, with_steps=True)
            elapsed = (perf_counter_ns() - start) / 1_000_000
        except Exception as error:
            self.failed.emit(problem, str(error) or type(error).__name__)
            return
        self.completed.emit(problem, result, elapsed)


def _pixmap(image: Image) -> QPixmap:
    image = np.ascontiguousarray(image)
    if image.ndim == 2:
        pixel_format = QImage.Format.Format_Grayscale8
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA)
        pixel_format = QImage.Format.Format_RGBA8888
    else:
        pixel_format = QImage.Format.Format_BGR888
    height, width = image.shape[:2]
    return QPixmap.fromImage(QImage(image.data, width, height, image.strides[0], pixel_format).copy())


class ImagePreview(QLabel):
    def __init__(self, placeholder: str = "") -> None:
        super().__init__(placeholder)
        self._placeholder = placeholder
        self._image = QPixmap()
        self.setObjectName("imagePreview")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumHeight(180)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)

    def show_pixmap(self, image: QPixmap) -> None:
        self._image = image
        self._fit_image()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._fit_image()

    def _fit_image(self) -> None:
        if self._image.isNull():
            self.setText(self._placeholder)
        else:
            self.setPixmap(
                self._image.scaled(
                    self.contentsRect().size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )


class ProblemTab(QWidget):
    run_requested = Signal(str, str, object)

    def __init__(self, problem: Problem) -> None:
        super().__init__()
        self.problem = problem
        self.running = False
        self._image: Image | None = None
        self.setAcceptDrops(True)

        self.open_button = QPushButton("Open image…")
        self.open_button.clicked.connect(self._choose_image)
        self.filename = QLabel()
        self.filename.setTextFormat(Qt.TextFormat.PlainText)
        self.filename.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.method = QComboBox()
        self.method.addItem("Classic", "classic")
        self.method.addItem("YOLO", "yolo")
        self.method.currentIndexChanged.connect(self._method_changed)
        method_label = QLabel("&Method")
        method_label.setBuddy(self.method)
        self.run_button = QPushButton("Run")
        self.run_button.setObjectName("runButton")
        self.run_button.setEnabled(False)
        self.run_button.clicked.connect(self._run)

        controls = QHBoxLayout()
        controls.setSpacing(12)
        controls.addWidget(self.open_button)
        controls.addWidget(self.filename, 1)
        controls.addWidget(method_label)
        controls.addWidget(self.method)
        controls.addWidget(self.run_button)

        self.input_preview = ImagePreview("Open an image or drop it here")
        self.result_preview = ImagePreview("Run recognition to see the result")
        previews = QHBoxLayout()
        previews.setSpacing(16)
        for title, preview in (("Input image", self.input_preview), ("Result", self.result_preview)):
            caption = QLabel(title)
            caption.setObjectName("panelTitle")
            panel = QVBoxLayout()
            panel.addWidget(caption)
            panel.addWidget(preview, 1)
            previews.addLayout(panel, 1)

        self.summary = QLabel("Open an image to get started.")
        self.summary.setTextFormat(Qt.TextFormat.PlainText)
        self.summary.setWordWrap(True)
        self.summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.steps_label = QLabel("Processing steps")
        self.steps_label.setObjectName("panelTitle")
        self.steps = QListWidget()
        self.steps.setViewMode(QListView.ViewMode.IconMode)
        self.steps.setFlow(QListView.Flow.LeftToRight)
        self.steps.setWrapping(False)
        self.steps.setMovement(QListView.Movement.Static)
        self.steps.setIconSize(QSize(112, 68))
        self.steps.setGridSize(QSize(155, 98))
        self.steps.setFixedHeight(118)
        self.steps.itemClicked.connect(self._open_step)
        self.steps_label.hide()
        self.steps.hide()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(12)
        layout.addLayout(controls)
        layout.addLayout(previews, 1)
        layout.addWidget(self.summary)
        layout.addWidget(self.steps_label)
        layout.addWidget(self.steps)

    def _choose_image(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(
            self, "Open image", "", "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp);;All files (*)"
        )
        if filename:
            self.load_image(Path(filename))

    def load_image(self, path: Path) -> None:
        if self.running:
            return
        try:
            image = read_image(path)
        except OSError as error:
            self.summary.setText(f"Could not open {path.name}. {error.strerror or error}")
            return
        if image is None:
            self.summary.setText(f"Could not decode {path.name} as an image.")
            return
        self._image = image
        self.filename.setText(path.name)
        self.filename.setToolTip(str(path))
        self.input_preview.show_pixmap(_pixmap(image))
        self.run_button.setEnabled(True)
        self._method_changed()

    def dragEnterEvent(self, event) -> None:
        urls = event.mimeData().urls()
        if not self.running and len(urls) == 1 and urls[0].isLocalFile():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        urls = event.mimeData().urls()
        if not self.running and len(urls) == 1 and urls[0].isLocalFile():
            self.load_image(Path(urls[0].toLocalFile()))
            event.acceptProposedAction()

    def _clear_result(self) -> None:
        self.result_preview.show_pixmap(QPixmap())
        self.steps.clear()
        self.steps_label.hide()
        self.steps.hide()

    def _method_changed(self) -> None:
        self._clear_result()
        if self._image is not None:
            self.summary.setText("Ready to run.")

    def _set_running(self, running: bool) -> None:
        self.running = running
        self.open_button.setEnabled(not running)
        self.method.setEnabled(not running)
        self.run_button.setEnabled(not running and self._image is not None)

    def _run(self) -> None:
        if self._image is None or self.running:
            return
        self._clear_result()
        self._set_running(True)
        self.summary.setText("Running recognition…")
        self.run_requested.emit(self.problem, self.method.currentData(), self._image)

    def show_error(self, message: str) -> None:
        self._set_running(False)
        self.summary.setText(message)

    def show_result(self, result: Recognition, elapsed_ms: float) -> None:
        self._set_running(False)
        if self._image is not None:
            annotated = self._image.copy()
            if result.box is not None:
                left, top, right, bottom = result.box
                height, width = annotated.shape[:2]
                thickness = max(2, round(min(width, height) / 180))
                cv2.rectangle(
                    annotated, (left, top), (min(right, width - 1), min(bottom, height - 1)),
                    (255, 175, 35), thickness,
                )
            self.result_preview.show_pixmap(_pixmap(annotated))

        details = [result.class_name or "No recognition"]
        if result.confidence is not None:
            details.append(f"Confidence {result.confidence:.1%}")
        details.append(f"Processing time with steps {elapsed_ms:.1f} ms")
        self.summary.setText("   ·   ".join(details))

        for step in result.steps:
            pixmap = _pixmap(step.image)
            item = QListWidgetItem(QIcon(pixmap), step.name)
            item.setToolTip(step.name)
            item.setData(Qt.ItemDataRole.UserRole, pixmap)
            self.steps.addItem(item)
        self.steps_label.setVisible(bool(result.steps))
        self.steps.setVisible(bool(result.steps))

    def _open_step(self, item: QListWidgetItem) -> None:
        dialog = QDialog(self)
        dialog.setWindowTitle(item.text())
        dialog.resize(760, 520)
        preview = ImagePreview()
        preview.show_pixmap(item.data(Qt.ItemDataRole.UserRole))
        layout = QVBoxLayout(dialog)
        layout.addWidget(preview)
        dialog.exec()


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Citra4 · Image Recognition")
        self.setMinimumSize(720, 440)
        self.resize(1080, 680)
        self._closing = False
        self._worker = RecognitionWorker()
        # PyTorch uses Python thread state while loading checkpoints on Windows.
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="citra4-recognition")
        self._worker.completed.connect(self._show_result, Qt.ConnectionType.QueuedConnection)
        self._worker.failed.connect(self._show_error, Qt.ConnectionType.QueuedConnection)

        self.tabs = QTabWidget()
        self._panes = {"rps": ProblemTab("rps"), "cards": ProblemTab("cards")}
        self.tabs.addTab(self._panes["rps"], "Rock–paper–scissors")
        self.tabs.addTab(self._panes["cards"], "Playing cards")
        for pane in self._panes.values():
            pane.run_requested.connect(self._queue_recognition)
        self.setCentralWidget(self.tabs)

    @Slot(str, str, object)
    def _queue_recognition(self, problem: Problem, method: Method, image: Image) -> None:
        self._executor.submit(self._worker.recognize, problem, method, image)

    @Slot(str, object, float)
    def _show_result(self, problem: str, result: Recognition, elapsed_ms: float) -> None:
        self._panes[problem].show_result(result, elapsed_ms)
        self._finish_close()

    @Slot(str, str)
    def _show_error(self, problem: str, message: str) -> None:
        self._panes[problem].show_error(message)
        self._finish_close()

    def _finish_close(self) -> None:
        if self._closing and not any(pane.running for pane in self._panes.values()):
            self.close()

    def closeEvent(self, event) -> None:
        if any(pane.running for pane in self._panes.values()):
            self._closing = True
            self.tabs.setEnabled(False)
            self.statusBar().showMessage("Finishing recognition…")
            event.ignore()
            return
        self._executor.shutdown()
        super().closeEvent(event)


_STYLE = """
QMainWindow, QTabWidget::pane { background: #f4f6fa; }
QTabWidget::pane { border: 1px solid #d7dfe9; }
QTabBar::tab { padding: 10px 18px; background: #e8edf4; color: #2c3b50; }
QTabBar::tab:selected { background: #f4f6fa; border-bottom: 2px solid #174eb1; }
QLabel { color: #23344a; }
QLabel#panelTitle { font-weight: 600; }
QLabel#imagePreview { background: #e9eef5; border: 1px solid #d7dfe9; border-radius: 6px; }
QPushButton { padding: 7px 14px; }
QPushButton#runButton { background: #174eb1; color: white; border: 0; border-radius: 5px; }
QPushButton#runButton:hover { background: #123e8d; }
QPushButton#runButton:disabled { background: #d7dfe9; color: #4c5f75; }
QComboBox { min-width: 92px; padding: 5px 8px; }
"""


def main() -> None:
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(_STYLE)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
