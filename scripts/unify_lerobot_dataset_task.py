#!/usr/bin/env python
"""Clone a LeRobot dataset and assign one task string to every frame.

The source dataset is never modified. The copied dataset gets:
- one row in meta/tasks.parquet with task_index=0
- task_index=0 on every data frame
- a one-element tasks list on every episode
- updated global and per-episode task_index statistics

Example:
    python scripts/unify_lerobot_dataset_task.py \
      --dataset datas/eval_kettle_auto_rollout1_merge \
      --task "Put the kettle in the center of the green plate."
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import uuid
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from lerobot.scripts.lerobot_validate_dataset import DatasetValidator


TASK_STAT_FIELDS = (
    "stats/task_index/min",
    "stats/task_index/max",
    "stats/task_index/mean",
    "stats/task_index/std",
    "stats/task_index/count",
    "stats/task_index/q01",
    "stats/task_index/q10",
    "stats/task_index/q50",
    "stats/task_index/q90",
    "stats/task_index/q99",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clone a LeRobot dataset and replace every frame task with one language string."
    )
    parser.add_argument("--dataset", type=Path, required=True, help="Source LeRobot dataset root")
    parser.add_argument("--task", required=True, help="Task language assigned to every frame")
    parser.add_argument(
        "--output-dataset",
        type=Path,
        default=None,
        help=(
            "New dataset root. Default: "
            "<source-parent>/<source-name>_unified_task"
        ),
    )
    return parser.parse_args()


def atomic_write_parquet(table: pa.Table, path: Path) -> None:
    temporary_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        pq.write_table(table, temporary_path)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def replace_column(
    table: pa.Table,
    column_name: str,
    values: pa.Array | pa.ChunkedArray,
) -> pa.Table:
    index = table.schema.get_field_index(column_name)
    if index < 0:
        raise KeyError(f"Column {column_name!r} is missing.")
    return table.set_column(index, column_name, values)


def patch_data_files(root: Path) -> tuple[int, int]:
    paths = sorted((root / "data").glob("**/*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No data parquet files found under {root / 'data'}")
    total_frames = 0
    for path in paths:
        table = pq.read_table(path)
        if "task_index" not in table.column_names:
            raise KeyError(f"Missing task_index column in {path}")
        task_field = table.schema.field("task_index")
        task_values = pa.array([0] * table.num_rows, type=task_field.type)
        table = replace_column(table, "task_index", task_values)
        atomic_write_parquet(table, path)
        total_frames += table.num_rows
        print(f"Updated data task_index: {path.relative_to(root)} ({table.num_rows} rows)")
    return len(paths), total_frames


def episode_task_stat_values(field_type: pa.DataType, lengths: list[int], *, count: bool):
    values = []
    for length in lengths:
        element = length if count else 0
        values.append([element])
    return pa.array(values, type=field_type)


def patch_episode_files(root: Path, task: str) -> tuple[int, int]:
    paths = sorted((root / "meta" / "episodes").glob("**/*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No episode metadata found under {root / 'meta/episodes'}")
    total_episodes = 0
    for path in paths:
        table = pq.read_table(path)
        if "tasks" not in table.column_names or "length" not in table.column_names:
            raise KeyError(f"Missing tasks or length column in {path}")

        tasks_field = table.schema.field("tasks")
        table = replace_column(
            table,
            "tasks",
            pa.array([[task] for _ in range(table.num_rows)], type=tasks_field.type),
        )

        lengths = [int(value) for value in table["length"].to_pylist()]
        for column_name in TASK_STAT_FIELDS:
            if column_name not in table.column_names:
                continue
            field = table.schema.field(column_name)
            table = replace_column(
                table,
                column_name,
                episode_task_stat_values(
                    field.type,
                    lengths,
                    count=column_name.endswith("/count"),
                ),
            )

        atomic_write_parquet(table, path)
        total_episodes += table.num_rows
        print(f"Updated episode tasks: {path.relative_to(root)} ({table.num_rows} episodes)")
    return len(paths), total_episodes


def write_single_task_file(root: Path, task: str) -> None:
    path = root / "meta" / "tasks.parquet"
    temporary_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    tasks = pd.DataFrame({"task_index": [0]}, index=pd.Index([task]))
    try:
        tasks.to_parquet(temporary_path)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def patch_global_task_stats(root: Path, total_frames: int) -> None:
    path = root / "meta" / "stats.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing global stats file: {path}")
    stats = json.loads(path.read_text(encoding="utf-8"))
    task_stats = stats.get("task_index")
    if not isinstance(task_stats, dict):
        raise KeyError("Global meta/stats.json has no task_index statistics.")
    for key in ("min", "max", "mean", "std", "q01", "q10", "q50", "q90", "q99"):
        if key in task_stats:
            task_stats[key] = [0]
    if "count" in task_stats:
        task_stats["count"] = [total_frames]
    path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")


def patch_info(root: Path) -> None:
    path = root / "meta" / "info.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing dataset info: {path}")
    info = json.loads(path.read_text(encoding="utf-8"))
    info["total_tasks"] = 1
    path.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")


def verify_task_unification(root: Path, task: str, expected_frames: int) -> None:
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    if int(info.get("total_tasks", -1)) != 1:
        raise RuntimeError(f"Expected total_tasks=1, got {info.get('total_tasks')}")

    tasks = pd.read_parquet(root / "meta" / "tasks.parquet")
    if len(tasks) != 1 or int(tasks.iloc[0]["task_index"]) != 0:
        raise RuntimeError(f"Unexpected tasks table: {tasks}")
    if tasks.index[0] != task:
        raise RuntimeError(f"Unexpected task string: {tasks.index[0]!r} != {task!r}")

    data_paths = sorted((root / "data").glob("**/*.parquet"))
    frames_seen = 0
    for path in data_paths:
        values = pq.read_table(path, columns=["task_index"])["task_index"].to_numpy()
        if len(values):
            if not (values == 0).all():
                raise RuntimeError(f"Non-zero task_index remains in {path}")
        frames_seen += len(values)
    if frames_seen != expected_frames:
        raise RuntimeError(f"Verified {frames_seen} frames, expected {expected_frames}")

    episode_paths = sorted((root / "meta" / "episodes").glob("**/*.parquet"))
    for path in episode_paths:
        values = pq.read_table(path, columns=["tasks"])["tasks"].to_pylist()
        if any(value != [task] for value in values):
            raise RuntimeError(f"Episode task mismatch remains in {path}")


def validate_output(root: Path) -> None:
    report = DatasetValidator(root).validate()
    if not report["valid"]:
        messages = "\n".join(
            f"- {issue['code']}: {issue['message']}" for issue in report["errors"]
        )
        raise RuntimeError(f"Dataset validation failed for {root}:\n{messages}")


def main() -> int:
    args = parse_args()
    source = args.dataset.expanduser().resolve()
    task = args.task.strip()
    if not task:
        raise ValueError("--task cannot be empty.")
    if not source.is_dir():
        raise FileNotFoundError(f"Source dataset does not exist: {source}")
    if not (source / "meta" / "info.json").is_file():
        raise FileNotFoundError(f"Not a LeRobot dataset: {source}")

    output = (
        args.output_dataset.expanduser().resolve()
        if args.output_dataset is not None
        else source.parent / f"{source.name}_unified_task"
    )
    if output == source or source in output.parents:
        raise ValueError("Output dataset must be outside the source dataset directory.")
    if output.exists():
        raise FileExistsError(f"Output dataset already exists: {output}")

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_root = output.parent / f".{output.name}.tmp-{uuid.uuid4().hex}"
    try:
        print(f"Copying source dataset: {source}")
        print(f"Temporary output: {temporary_root}")
        shutil.copytree(
            source,
            temporary_root,
            ignore=shutil.ignore_patterns("visualizations", "*.tmp"),
        )

        write_single_task_file(temporary_root, task)
        print(f"Assigned task: {task}")
        _, total_frames = patch_data_files(temporary_root)
        _, total_episodes = patch_episode_files(temporary_root, task)
        patch_global_task_stats(temporary_root, total_frames)
        patch_info(temporary_root)

        verify_task_unification(temporary_root, task, total_frames)
        validate_output(temporary_root)
        os.replace(temporary_root, output)
    except Exception:
        shutil.rmtree(temporary_root, ignore_errors=True)
        raise

    report = DatasetValidator(output).validate()
    print("")
    print("Task unification completed successfully.")
    print(f"Source dataset: {source}")
    print(f"Output dataset: {output}")
    print(f"Task: {task}")
    print(f"Episodes: {total_episodes}")
    print(f"Frames: {total_frames}")
    print("Dataset validation: PASS")
    print(f"Validation errors={len(report['errors'])} warnings={len(report['warnings'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
