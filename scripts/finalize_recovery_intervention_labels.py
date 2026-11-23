#!/usr/bin/env python
"""Finalize the frame-level intervention mask for RECAP/ACP training.

During recording:
    is_intervention=1     only for manual teleop takeover
    is_recoverypolicy=1   only while the recovery policy emits actions
    is_recovery_success=1/0/-1 for success/failure/uncertain

This post-processing script computes:
    final is_intervention = manual_intervention OR successful_recovery_action

Failed and uncertain recovery actions therefore remain non-intervention unless
they overlap a manual takeover. Stats metadata is updated to match the new mask.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from lerobot.scripts.lerobot_validate_dataset import DatasetValidator

INTERVENTION_FIELD = "complementary_info.is_intervention"
RECOVERY_FIELD = "complementary_info.is_recoverypolicy"
RECOVERY_SUCCESS_FIELD = "complementary_info.is_recovery_success"
STAT_NAMES = ("min", "max", "mean", "std", "count", "q01", "q10", "q50", "q90", "q99")


def _indicator_stats(values: np.ndarray) -> dict[str, list[float]]:
    values = np.asarray(values, dtype=np.float32)
    if values.size == 0:
        raise ValueError("Cannot compute stats for an empty indicator column.")
    quantiles = np.quantile(values, [0.01, 0.1, 0.5, 0.9, 0.99])
    return {
        "min": [float(values.min())],
        "max": [float(values.max())],
        "mean": [float(values.mean())],
        "std": [float(values.std())],
        "count": [int(values.size)],
        "q01": [float(quantiles[0])],
        "q10": [float(quantiles[1])],
        "q50": [float(quantiles[2])],
        "q90": [float(quantiles[3])],
        "q99": [float(quantiles[4])],
    }


def _write_parquet_atomic(table, path: Path) -> None:
    temporary_path = path.with_name(f".{path.name}.tmp")
    pq.write_table(table, temporary_path, compression="snappy")
    os.replace(temporary_path, path)


def finalize_dataset(dataset_root: Path) -> dict:
    data_paths = sorted((dataset_root / "data").rglob("*.parquet"))
    episode_paths = sorted((dataset_root / "meta" / "episodes").rglob("*.parquet"))
    if not data_paths:
        raise FileNotFoundError(f"No data parquet files found under {dataset_root}")
    if not episode_paths:
        raise FileNotFoundError(f"No episode parquet files found under {dataset_root}")

    all_indices: list[np.ndarray] = []
    all_episode_indices: list[np.ndarray] = []
    all_interventions: list[np.ndarray] = []
    total_manual = 0
    total_recovery = 0
    total_success = 0

    for path in data_paths:
        table = pq.read_table(path)
        missing = {
            INTERVENTION_FIELD,
            RECOVERY_FIELD,
            RECOVERY_SUCCESS_FIELD,
            "episode_index",
            "index",
        } - set(table.column_names)
        if missing:
            raise KeyError(f"{path} is missing required columns: {sorted(missing)}")
        manual = table[INTERVENTION_FIELD].to_numpy(zero_copy_only=False).astype(np.float32)
        recovery = table[RECOVERY_FIELD].to_numpy(zero_copy_only=False).astype(np.float32)
        recovery_success = (
            table[RECOVERY_SUCCESS_FIELD].to_numpy(zero_copy_only=False).astype(np.int64)
        )
        completed_recovery = (recovery > 0.5) & (recovery_success == 1)
        final_intervention = ((manual > 0.5) | completed_recovery).astype(np.float32)

        total_manual += int(np.sum(manual > 0.5))
        total_recovery += int(np.sum(recovery > 0.5))
        total_success += int(np.sum(completed_recovery))

        column_index = table.schema.get_field_index(INTERVENTION_FIELD)
        table = table.set_column(
            column_index,
            INTERVENTION_FIELD,
            pa.array(final_intervention, type=pa.float32()),
        )
        _write_parquet_atomic(table, path)

        all_indices.append(table["index"].to_numpy(zero_copy_only=False).astype(np.int64))
        all_episode_indices.append(
            table["episode_index"].to_numpy(zero_copy_only=False).astype(np.int64)
        )
        all_interventions.append(final_intervention)

    all_indices_np = np.concatenate(all_indices)
    all_episode_indices_np = np.concatenate(all_episode_indices)
    all_interventions_np = np.concatenate(all_interventions)

    stats_path = dataset_root / "meta" / "stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    stats[INTERVENTION_FIELD] = _indicator_stats(all_interventions_np)
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=4) + "\n", encoding="utf-8")

    for path in episode_paths:
        table = pq.read_table(path)
        episode_indices = table["episode_index"].to_numpy(zero_copy_only=False).astype(np.int64)
        for stat_name in STAT_NAMES:
            column_name = f"stats/{INTERVENTION_FIELD}/{stat_name}"
            values = []
            for episode_index in episode_indices:
                episode_values = all_interventions_np[all_episode_indices_np == episode_index]
                values.append(_indicator_stats(episode_values)[stat_name])
            column_index = table.schema.get_field_index(column_name)
            if column_index < 0:
                raise KeyError(f"Episode metadata is missing column {column_name!r}")
            table = table.set_column(
                column_index,
                column_name,
                pa.array(values, type=table.schema.field(column_index).type),
            )
        _write_parquet_atomic(table, path)

    return {
        "frames": int(all_interventions_np.size),
        "manual_frames": total_manual,
        "recovery_action_frames": total_recovery,
        "successful_recovery_frames": total_success,
        "final_intervention_frames": int(np.sum(all_interventions_np > 0.5)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="LeRobot dataset root")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    root = args.dataset.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")
    if args.dry_run:
        logging.info("Would finalize intervention labels in %s", root)
        return 0
    result = finalize_dataset(root)
    report = DatasetValidator(root).validate()
    if not report["valid"]:
        details = "\n".join(
            f"  - {issue['code']}: {issue['message']}" for issue in report["errors"]
        )
        raise RuntimeError(f"Dataset validation failed after relabeling:\n{details}")
    logging.info(
        "Finalized intervention labels: frames=%d manual=%d recovery_actions=%d "
        "successful_recovery=%d final_intervention=%d; validation=PASS",
        result["frames"],
        result["manual_frames"],
        result["recovery_action_frames"],
        result["successful_recovery_frames"],
        result["final_intervention_frames"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
