#!/usr/bin/env python
"""Clone a LeRobot dataset and remove features from every metadata layer.

This is stricter than `lerobot-edit-dataset remove_feature`: it also removes
stale `meta/episodes/**/*.parquet` columns named
`stats/<feature>/<statistic>`.

By default the source dataset is preserved and the result is written to:
    <source-parent>/<source-name>_clean

Example:
    python scripts/remove_lerobot_features_safely.py \
      --dataset datas/eval_kettle_auto_rollout1_merge_vla_unified
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import uuid
from pathlib import Path

import pyarrow.parquet as pq

from lerobot.scripts.lerobot_validate_dataset import DatasetValidator


DEFAULT_FEATURES = (
    "complementary_info.is_recoverypolicy",
    "complementary_info.recovery_attempt_id",
    "complementary_info.is_recovery_success",
    "complementary_info.recovery_language_id",
    "complementary_info.recovery_language",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clone a LeRobot dataset and remove selected features completely."
    )
    parser.add_argument("--dataset", type=Path, required=True, help="Source dataset root")
    parser.add_argument(
        "--output-dataset",
        type=Path,
        default=None,
        help="Output dataset root. Default: <source-parent>/<source-name>_clean",
    )
    parser.add_argument(
        "--features",
        nargs="+",
        default=list(DEFAULT_FEATURES),
        help="Feature names to remove. Defaults to the five recovery metadata fields.",
    )
    return parser.parse_args()


def atomic_write_parquet(table, path: Path) -> None:
    temporary_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        pq.write_table(table, temporary_path)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def remove_data_columns(root: Path, features: list[str]) -> tuple[int, int]:
    paths = sorted((root / "data").glob("**/*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No data parquet files found under {root / 'data'}")
    removed_count = 0
    for path in paths:
        table = pq.read_table(path)
        columns_to_drop = [name for name in features if name in table.column_names]
        if not columns_to_drop:
            print(f"No matching data columns in {path.relative_to(root)}")
            continue
        table = table.drop_columns(columns_to_drop)
        atomic_write_parquet(table, path)
        removed_count += len(columns_to_drop)
        print(
            f"Removed data columns from {path.relative_to(root)}: "
            + ", ".join(columns_to_drop)
        )
    return len(paths), removed_count


def remove_episode_stat_columns(root: Path, features: list[str]) -> tuple[int, int]:
    paths = sorted((root / "meta" / "episodes").glob("**/*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No episode metadata found under {root / 'meta/episodes'}")
    stat_prefixes = tuple(f"stats/{feature}/" for feature in features)
    removed_count = 0
    for path in paths:
        table = pq.read_table(path)
        columns_to_drop = [
            name for name in table.column_names if name.startswith(stat_prefixes)
        ]
        if not columns_to_drop:
            print(f"No matching episode statistics in {path.relative_to(root)}")
            continue
        table = table.drop_columns(columns_to_drop)
        atomic_write_parquet(table, path)
        removed_count += len(columns_to_drop)
        print(
            f"Removed {len(columns_to_drop)} episode statistics from "
            f"{path.relative_to(root)}"
        )
    return len(paths), removed_count


def patch_info(root: Path, features: list[str]) -> list[str]:
    path = root / "meta" / "info.json"
    info = json.loads(path.read_text(encoding="utf-8"))
    feature_defs = info.get("features")
    if not isinstance(feature_defs, dict):
        raise KeyError(f"Missing features object in {path}")
    removed = [name for name in features if name in feature_defs]
    for name in removed:
        del feature_defs[name]
    info["total_tasks"] = len(
        pq.read_table(root / "meta" / "tasks.parquet", columns=["task_index"])
    )
    path.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    return removed


def patch_global_stats(root: Path, features: list[str]) -> list[str]:
    path = root / "meta" / "stats.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing global stats: {path}")
    stats = json.loads(path.read_text(encoding="utf-8"))
    removed = [
        key
        for key in list(stats)
        if key in features or any(key.startswith(f"{feature}/") for feature in features)
    ]
    for key in removed:
        del stats[key]
    path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    return removed


def verify_removed(root: Path, features: list[str]) -> None:
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    for feature in features:
        if feature in info["features"]:
            raise RuntimeError(f"Feature still present in info.json: {feature}")

    stats = json.loads((root / "meta" / "stats.json").read_text(encoding="utf-8"))
    for feature in features:
        if feature in stats or any(key.startswith(f"{feature}/") for key in stats):
            raise RuntimeError(f"Feature statistics still present in stats.json: {feature}")

    data_paths = sorted((root / "data").glob("**/*.parquet"))
    episode_paths = sorted((root / "meta" / "episodes").glob("**/*.parquet"))
    for path in data_paths:
        remaining = set(pq.read_schema(path).names).intersection(features)
        if remaining:
            raise RuntimeError(f"Features still present in {path}: {sorted(remaining)}")
    stat_prefixes = tuple(f"stats/{feature}/" for feature in features)
    for path in episode_paths:
        remaining = [
            name for name in pq.read_schema(path).names if name.startswith(stat_prefixes)
        ]
        if remaining:
            raise RuntimeError(
                f"Stale episode statistics still present in {path}: {remaining}"
            )


def validate_dataset(root: Path) -> None:
    report = DatasetValidator(root).validate()
    if not report["valid"]:
        errors = "\n".join(
            f"- {issue['code']}: {issue['message']}" for issue in report["errors"]
        )
        raise RuntimeError(f"Dataset validation failed for {root}:\n{errors}")


def main() -> int:
    args = parse_args()
    source = args.dataset.expanduser().resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"Source dataset does not exist: {source}")
    if not (source / "meta" / "info.json").is_file():
        raise FileNotFoundError(f"Not a LeRobot dataset: {source}")

    features = list(dict.fromkeys(name.strip() for name in args.features if name.strip()))
    if not features:
        raise ValueError("At least one feature name is required.")

    output = (
        args.output_dataset.expanduser().resolve()
        if args.output_dataset is not None
        else source.parent / f"{source.name}_clean"
    )
    if output == source or source in output.parents:
        raise ValueError("Output dataset must be outside the source dataset directory.")
    if output.exists():
        raise FileExistsError(f"Output dataset already exists: {output}")

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_root = output.parent / f".{output.name}.tmp-{uuid.uuid4().hex}"
    try:
        print(f"Copying source dataset: {source}")
        shutil.copytree(
            source,
            temporary_root,
            ignore=shutil.ignore_patterns("visualizations", "*.tmp"),
        )
        print("Features to remove:")
        for feature in features:
            print(f"  - {feature}")

        info_removed = patch_info(temporary_root, features)
        global_stats_removed = patch_global_stats(temporary_root, features)
        _, data_columns_removed = remove_data_columns(temporary_root, features)
        _, episode_stats_removed = remove_episode_stat_columns(temporary_root, features)

        verify_removed(temporary_root, features)
        validate_dataset(temporary_root)
        os.replace(temporary_root, output)
    except Exception:
        shutil.rmtree(temporary_root, ignore_errors=True)
        raise

    report = DatasetValidator(output).validate()
    remaining_features = sorted(
        json.loads((output / "meta" / "info.json").read_text(encoding="utf-8"))[
            "features"
        ]
    )
    print("")
    print("Feature removal completed successfully.")
    print(f"Source dataset: {source}")
    print(f"Output dataset: {output}")
    print(f"Removed from info.json: {len(info_removed)}")
    print(f"Removed from global stats: {len(global_stats_removed)}")
    print(f"Removed data column instances: {data_columns_removed}")
    print(f"Removed episode statistic columns: {episode_stats_removed}")
    print(f"Remaining features: {remaining_features}")
    print("Dataset validation: PASS")
    print(f"Validation errors={len(report['errors'])} warnings={len(report['warnings'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
