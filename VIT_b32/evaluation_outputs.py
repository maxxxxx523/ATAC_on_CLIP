#!/usr/bin/env python3
"""Persistence helpers for evaluation logs, metric curves, and confusion matrices."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np


def ensure_plotting_available() -> None:
    """Fail before expensive evaluation if PNG curve dependencies are missing."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib import pyplot as _pyplot  # noqa: F401
    except ImportError as error:
        raise RuntimeError(
            "Matplotlib is required to save curves and confusion-matrix PNGs. "
            "Install the dependencies with 'pip install -r requirements.txt'."
        ) from error


def _json_default(value: Any) -> str:
    if isinstance(value, Path):
        return str(value)
    return str(value)


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default),
        encoding="utf-8",
    )


def create_run_directory(root: Path, prefix: str) -> Path:
    """Create a timestamped, non-overwriting directory for one evaluation run."""
    root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = root / f"{prefix}_{timestamp}"
    candidate = base
    suffix = 2
    while candidate.exists():
        candidate = Path(f"{base}_{suffix}")
        suffix += 1
    candidate.mkdir(parents=False)
    return candidate.resolve()


class EvaluationRun:
    """Write a readable log and machine-readable JSONL history for one run."""

    def __init__(self, output_dir: Path, config: dict[str, Any]) -> None:
        self.output_dir = output_dir.resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.output_dir / "run.log"
        self.history_path = self.output_dir / "history.jsonl"
        self.config_path = self.output_dir / "config.json"
        self.metrics_path = self.output_dir / "metrics.json"
        self.history: list[dict[str, Any]] = []
        self.started_at = datetime.now().astimezone()

        stored_config = {
            "created_at": self.started_at.isoformat(timespec="seconds"),
            **config,
        }
        _write_json(self.config_path, stored_config)
        self._append_log("Run started")
        self._append_log(
            "Config: "
            + json.dumps(stored_config, ensure_ascii=False, default=_json_default)
        )

    def _append_log(self, message: str) -> None:
        timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(f"{timestamp} | {message}\n")

    def log(self, message: str) -> None:
        """Append one human-readable message."""
        self._append_log(message)

    def record(self, record: dict[str, Any]) -> None:
        """Append one batch record to both the JSONL history and readable log."""
        payload = {
            "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
            **record,
        }
        self.history.append(payload)
        with self.history_path.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(payload, ensure_ascii=False, default=_json_default)
                + "\n"
            )

        fields = []
        for key, value in payload.items():
            if key == "timestamp":
                continue
            if isinstance(value, float):
                fields.append(f"{key}={value:.6g}")
            else:
                fields.append(f"{key}={value}")
        self._append_log(" | ".join(fields))

    def finalize(self, metrics: dict[str, Any]) -> None:
        """Save final metrics and write a final human-readable summary."""
        _write_json(self.metrics_path, metrics)
        self._append_log(
            "Run finished | "
            + json.dumps(metrics, ensure_ascii=False, default=_json_default)
        )


class ConfusionMatrixAccumulator:
    """Accumulate true-label rows and predicted-label columns."""

    def __init__(self, num_classes: int) -> None:
        if num_classes <= 0:
            raise ValueError("num_classes must be positive.")
        self.num_classes = num_classes
        self._matrix = np.zeros((num_classes, num_classes), dtype=np.int64)

    @staticmethod
    def _as_list(values: Any) -> list[int]:
        if hasattr(values, "detach"):
            values = values.detach().cpu().reshape(-1).tolist()
        elif hasattr(values, "reshape"):
            values = values.reshape(-1).tolist()
        else:
            values = list(values)
        return [int(value) for value in values]

    def update(self, predictions: Any, targets: Any) -> None:
        predicted = np.asarray(self._as_list(predictions), dtype=np.int64)
        expected = np.asarray(self._as_list(targets), dtype=np.int64)
        if predicted.size != expected.size:
            raise ValueError("predictions and targets must have the same length.")
        if predicted.size == 0:
            return
        if (
            predicted.min() < 0
            or predicted.max() >= self.num_classes
            or expected.min() < 0
            or expected.max() >= self.num_classes
        ):
            raise ValueError("A predicted or target class is outside the matrix.")
        np.add.at(self._matrix, (expected, predicted), 1)

    def to_numpy(self) -> np.ndarray:
        return self._matrix.copy()


def _write_confusion_csv(
    path: Path,
    matrix: np.ndarray,
    class_names: Sequence[str],
    value_format: str | None = None,
) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true/predicted", *class_names])
        for class_name, row in zip(class_names, matrix):
            if value_format is None:
                values = [int(value) for value in row]
            else:
                values = [format(float(value), value_format) for value in row]
            writer.writerow([class_name, *values])


def save_confusion_matrix(
    accumulator: ConfusionMatrixAccumulator,
    output_dir: Path,
    stem: str,
    class_names: Sequence[str],
    title: str,
) -> dict[str, Path]:
    """Save raw counts, row-normalized values, and a readable PNG heatmap."""
    matrix = accumulator.to_numpy()
    if matrix.shape != (len(class_names), len(class_names)):
        raise ValueError("class_names must match the confusion-matrix dimensions.")
    output_dir.mkdir(parents=True, exist_ok=True)

    counts_path = output_dir / f"{stem}.csv"
    normalized_path = output_dir / f"{stem}_normalized.csv"
    image_path = output_dir / f"{stem}.png"
    _write_confusion_csv(counts_path, matrix, class_names)

    row_totals = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(
        matrix.astype(np.float64),
        row_totals,
        out=np.zeros_like(matrix, dtype=np.float64),
        where=row_totals != 0,
    )
    _write_confusion_csv(
        normalized_path, normalized, class_names, value_format=".8f"
    )

    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot
    from matplotlib.colors import PowerNorm

    class_count = len(class_names)
    figure_size = (16, 14) if class_count > 20 else (8, 7)
    _, axis = pyplot.subplots(figsize=figure_size)
    maximum = max(1, int(matrix.max()))
    image = axis.imshow(
        matrix,
        interpolation="nearest",
        cmap="Blues",
        norm=PowerNorm(gamma=0.5, vmin=0, vmax=maximum),
        aspect="auto",
    )

    tick_step = max(1, math.ceil(class_count / 20))
    ticks = np.arange(0, class_count, tick_step)
    axis.set_xticks(ticks, [class_names[index] for index in ticks], rotation=90)
    axis.set_yticks(ticks, [class_names[index] for index in ticks])
    axis.tick_params(axis="both", labelsize=7 if class_count > 20 else 9)
    axis.set_xlabel("Predicted class")
    axis.set_ylabel("True class")
    axis.set_title(title)

    if class_count <= 20:
        text_threshold = matrix.max() / 2.0
        for row_index, row in enumerate(matrix):
            for column_index, value in enumerate(row):
                axis.text(
                    column_index,
                    row_index,
                    str(int(value)),
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if value > text_threshold else "black",
                )

    colorbar = pyplot.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    colorbar.set_label("Samples (square-root color scale)")
    pyplot.tight_layout()
    pyplot.savefig(image_path, dpi=180, bbox_inches="tight")
    pyplot.close()
    return {
        "counts_csv": counts_path,
        "normalized_csv": normalized_path,
        "image": image_path,
    }


@dataclass(frozen=True)
class CurveSpec:
    """Describe one cumulative metric line on an evaluation curve figure."""

    key: str
    label: str
    panel: str
    percent: bool = False


def save_metric_curves(
    history: Sequence[dict[str, Any]],
    output_path: Path,
    title: str,
    curves: Sequence[CurveSpec],
) -> None:
    """Plot cumulative metrics against the number of evaluated samples."""
    if not history:
        raise ValueError("Cannot plot an empty evaluation history.")

    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot
    from matplotlib.ticker import PercentFormatter

    panels: dict[str, list[CurveSpec]] = {}
    for curve in curves:
        panels.setdefault(curve.panel, []).append(curve)

    _, axes = pyplot.subplots(
        len(panels),
        1,
        figsize=(11, 3.8 * len(panels)),
        squeeze=False,
    )
    for axis, (panel_name, panel_curves) in zip(axes[:, 0], panels.items()):
        for curve in panel_curves:
            points = [
                (int(record["samples_seen"]), float(record[curve.key]))
                for record in history
                if record.get("samples_seen") is not None
                and record.get(curve.key) is not None
            ]
            if points:
                x_values, y_values = zip(*points)
                axis.plot(
                    x_values,
                    y_values,
                    marker="o",
                    linewidth=1.8,
                    label=curve.label,
                )
        axis.set_title(panel_name)
        axis.set_xlabel("Evaluated samples")
        axis.grid(True, alpha=0.25)
        if panel_curves and panel_curves[0].percent:
            axis.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
        if axis.lines:
            axis.legend()

    figure = axes[0, 0].figure
    figure.suptitle(title)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    pyplot.close(figure)
