# Plan — IF4073 Tugas 4

Spec: `resources/spec.pdf`. Deadline: Sat 19 Dec 2026, 23:59 WIB. Vocabulary: `GLOSSARY.md`. Earlier summary of the spec and implementation order: `project-brief.md` (its setup check used Tkinter; this plan supersedes that with PySide6). Official dataset ZIP is 4.17 GB.

## Settled decisions

- Solo work; README keeps both names (David 13523083, Lutfi 13523084); report named `NIM1_NIM2_Tugas4_IF4073.pdf`.
- Develop natively on Windows (webcam, 16 GB RAM, native Qt). Train YOLO locally on the RTX 3060 6 GB with CUDA torch from uv's PyTorch index. Python 3.13.
- GUI: PySide6.
- Four Recognizers (rps/cards × classic/yolo), one contract: `recognize(image, with_steps=False) -> Recognition` (class | None, confidence | None, box | None, steps). GUI and harness only talk to Recognizers.
- Failure (class None) counts as wrong. Macro F1 over the real classes only (3 / 52); confusion matrix gets an extra "none" column for display.
- Timing wraps `recognize(..., with_steps=False)` from outside, identical for all four; excludes model loading. GUI shows its own with-steps time, labelled as such.
- Layout: `src/citra4/` organised by problem — `core.py`, `dataset.py`, `rps/classic.py`, `cards/classic.py`, `yolo/recognizer.py`, `yolo/train.py`, `evaluate.py`, `gui/`. Plus `models/`, `results/`, `data/` (gitignored), `docs/adr/`.
- Dataset unzipped into gitignored `data/`; override with `CITRA4_DATA`.
- Trained artifacts committed to `models/` (download link only if a file exceeds ~50 MB).
- `results/<problem>/<method>/` committed: `predictions.csv`, `metrics.json`, `confusion.png`.
- Entry points: `uv run citra4` (GUI), `uv run citra4-eval --problem … --method …`, `uv run citra4-train`. ruff for lint; pytest for the metrics code only.

## Proposed, awaiting confirmation

- Q13: `data.yaml` `names` is the single source of Class names; classic Recognizers emit those exact strings.
- Q14: Same YOLO `s` variant for both Problems (newest Ultralytics family at install time, e.g. YOLO26s, else YOLO11s), `imgsz=640`.
- Q15: `predictions.csv` columns: `image, true_class, pred_class, confidence, time_ms, correct` (+ `box, n_detections` for yolo).
- Q16: GUI — sidebar (Problem, Method, Open image + drag-drop, Random test image showing true Class for display only, Run); main area (input | annotated Recognition, Step thumbnail strip, status line). Models cached; recognition on a worker thread. No side-by-side mode.

## Still open (later rounds)

- Webcam tab for the bonus: in scope? where in the GUI?
- uv/torch CUDA index setup on Windows.

## Not yet possible (dataset not downloaded)

YOLO training, classic classifier/template building, val tuning, all evaluation numbers.
