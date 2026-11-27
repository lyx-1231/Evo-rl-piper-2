#!/usr/bin/env python
"""Plot scalar history metrics from local offline W&B runs.

Examples:
    python scripts/plot_wandb_history.py \
        --wandb-path outputs/train/my_run/wandb

    python scripts/plot_wandb_history.py \
        --wandb-path outputs/train/my_run/wandb \
        --metrics train/loss train/grad_norm train/lr \
        --smooth 5 \
        --output outputs/train/my_run/metrics.png
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from wandb.proto.wandb_internal_pb2 import Record
from wandb.sdk.internal.datastore import DataStore
from wandb.sdk.lib.proto_util import dict_from_proto_list


METRIC_HINTS = (
    "loss",
    "grad",
    "lr",
    "learning_rate",
    "mae",
    "mse",
    "acc",
    "value",
    "reward",
    "success",
)
TECHNICAL_KEYS = {
    "_step",
    "_timestamp",
    "_runtime",
    "train/steps",
    "train/samples",
    "train/episodes",
    "train/epochs",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--wandb-path",
        type=Path,
        required=True,
        help="A .wandb file, a run directory, a wandb directory, or a training output directory.",
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        help="History keys to plot. By default, loss/grad/lr/value/accuracy-like metrics are selected.",
    )
    parser.add_argument(
        "--all-metrics",
        action="store_true",
        help="Plot every scalar history metric instead of only the default metric groups.",
    )
    parser.add_argument(
        "--list-metrics",
        action="store_true",
        help="Print all available metrics and exit without creating a plot.",
    )
    parser.add_argument(
        "--x",
        default="step",
        help="X-axis: step, runtime, timestamp, or an exact history key. Default: step.",
    )
    parser.add_argument("--smooth", type=int, default=1, help="Rolling-average window. Default: 1.")
    parser.add_argument("--output", type=Path, help="Output image path. Default: <run>_metrics.png.")
    parser.add_argument("--dpi", type=int, default=160, help="Output image DPI. Default: 160.")
    return parser.parse_args()


def resolve_wandb_file(path: Path) -> Path:
    path = path.expanduser()
    if path.is_file():
        if path.suffix != ".wandb":
            raise ValueError(f"Expected a .wandb file, got: {path}")
        return path
    if not path.exists():
        raise FileNotFoundError(f"Path does not exist: {path}")

    if (path / "wandb").is_dir():
        path = path / "wandb"
    latest = path / "latest-run"
    if latest.exists():
        run_files = sorted(latest.resolve().glob("*.wandb"))
        if run_files:
            return run_files[0]

    run_files = [candidate for candidate in path.rglob("*.wandb") if candidate.is_file()]
    if not run_files:
        raise FileNotFoundError(f"No .wandb files found under: {path}")
    return max(run_files, key=lambda candidate: candidate.stat().st_mtime)


def read_history(wandb_file: Path) -> list[dict[str, Any]]:
    datastore = DataStore()
    datastore.open_for_scan(str(wandb_file))
    rows: list[dict[str, Any]] = []
    while True:
        data = datastore.scan_data()
        if data is None:
            break
        record = Record()
        record.ParseFromString(data)
        if record.WhichOneof("record_type") == "history":
            rows.append(dict_from_proto_list(record.history.item))
    return rows


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def numeric_keys(rows: list[dict[str, Any]]) -> list[str]:
    keys = {key for row in rows for key, value in row.items() if is_number(value)}
    return sorted(keys - TECHNICAL_KEYS)


def rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or values.size < window:
        return values
    kernel = np.ones(window, dtype=np.float64) / window
    return np.convolve(values, kernel, mode="valid")


def main() -> None:
    args = parse_args()
    if args.metrics and args.all_metrics:
        raise ValueError("--metrics and --all-metrics cannot be used together.")
    if args.smooth < 1:
        raise ValueError("--smooth must be >= 1.")

    wandb_file = resolve_wandb_file(args.wandb_path)
    rows = read_history(wandb_file)
    if not rows:
        raise RuntimeError(f"No history records found in: {wandb_file}")

    available = numeric_keys(rows)
    if args.list_metrics:
        print(f"Read {len(rows)} history rows from {wandb_file}")
        print("Available numeric metrics:")
        for key in available:
            print(f"  {key}")
        return

    if args.metrics:
        metrics = args.metrics
        missing = sorted(set(metrics) - set(available))
        if missing:
            raise ValueError(f"Unknown metrics: {missing}. Available: {available}")
    elif args.all_metrics:
        metrics = available
    else:
        metrics = [
            key
            for key in available
            if any(hint in key.lower() for hint in METRIC_HINTS)
        ]
        if not metrics:
            metrics = available

    metrics = list(dict.fromkeys(metrics))
    if not metrics:
        raise RuntimeError(f"No numeric metrics found in: {wandb_file}")

    aliases = {"step": "_step", "runtime": "_runtime", "timestamp": "_timestamp"}
    x_key = aliases.get(args.x, args.x)
    x_values = np.asarray(
        [
            row.get(x_key, index + 1)
            if is_number(row.get(x_key, index + 1))
            else np.nan
            for index, row in enumerate(rows)
        ],
        dtype=np.float64,
    )

    count = len(metrics)
    columns = 1 if count == 1 else 2
    rows_count = math.ceil(count / columns)
    fig, axes = plt.subplots(
        rows_count,
        columns,
        figsize=(7.2 * columns, 3.8 * rows_count),
        squeeze=False,
    )

    for axis, metric in zip(axes.flat, metrics, strict=False):
        valid = np.asarray(
            [is_number(row.get(metric)) and math.isfinite(x_values[index]) for index, row in enumerate(rows)]
        )
        x_metric = x_values[valid]
        y_metric = np.asarray([row[metric] for row in rows], dtype=np.float64)[valid]
        if x_metric.size == 0:
            axis.set_visible(False)
            continue
        if args.smooth > 1:
            y_metric = rolling_mean(y_metric, args.smooth)
            x_metric = x_metric[-len(y_metric) :]
        axis.plot(x_metric, y_metric, linewidth=1.6, color="#1677c8")
        axis.set_title(metric)
        axis.set_xlabel(x_key)
        axis.grid(True, alpha=0.25)
        axis.ticklabel_format(axis="y", style="sci", scilimits=(-3, 4))

    for axis in list(axes.flat)[count:]:
        axis.set_visible(False)

    fig.suptitle(wandb_file.stem, fontsize=14)
    fig.tight_layout()
    output = args.output or wandb_file.with_name(f"{wandb_file.stem}_metrics.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=args.dpi, bbox_inches="tight")
    print(f"Read {len(rows)} history rows from {wandb_file}")
    print("Plotted metrics: " + ", ".join(metrics))
    print(f"Saved {len(metrics)} metric curves to {output}")


if __name__ == "__main__":
    main()
