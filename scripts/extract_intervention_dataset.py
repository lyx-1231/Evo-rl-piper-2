#!/usr/bin/env python
"""Extract continuous human-intervention runs into a LeRobot v3.0 dataset.

The source dataset is never modified. Every contiguous run of
``complementary_info.is_intervention`` frames becomes one episode in the output
dataset. The output task is an English recovery task of the form::

    Original task: ... Recovery task: ...

Examples:
    python scripts/extract_intervention_dataset.py \
        --source-root datas/eval_test \
        --output-root datas/eval_test_recovery \
        --output-repo-id local/eval_test_recovery \
        --original-task "Put the kettle in the center of the green plate."

Use ``--dry-run`` first to inspect the detected runs without decoding videos.
By default, missing or conflicting recovery labels stop the conversion. Use
``--on-invalid skip`` only when those runs should be excluded explicitly.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.utils import DEFAULT_FEATURES
from lerobot.utils.recovery_language import RECOVERY_LANGUAGES, build_recovery_task

LEGACY_RECOVERY_IDS = {
    "REGRASP_KETTLE_FROM_ABOVE": "GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE",
    "UPRIGHT_KETTLE_THEN_REGRASP": "UPRIGHT_KETTLE_THEN_GRASP_AND_PLACE",
    "REGRASP_KETTLE_AND_REPLACE_ON_PLATE": "REGRASP_KETTLE_AND_CENTER_ON_PLATE",
}
LEGACY_RECOVERY_TEXT = {
    "Move the gripper above the kettle, align it with the kettle, and grasp the kettle again.": (
        "GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE"
    ),
    "Upright the kettle first, then grasp the kettle again.": "UPRIGHT_KETTLE_THEN_GRASP_AND_PLACE",
    "Regrasp the kettle, align it with the green plate, and place it at the center of the green plate.": (
        "REGRASP_KETTLE_AND_CENTER_ON_PLATE"
    ),
}


@dataclass
class InterventionRun:
    source_episode_index: int
    source_start_frame: int
    source_end_frame: int
    source_indices: list[int]
    recovery_language_id: str | None = None
    original_task: str | None = None
    task: str | None = None

    @property
    def frame_count(self) -> int:
        return len(self.source_indices)


def scalar(value: Any) -> Any:
    """Convert a parquet cell containing a scalar array/tensor to a Python value."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        if value.size == 0:
            return None
        value = value.reshape(-1)[0]
    if isinstance(value, (list, tuple)):
        if not value:
            return None
        value = value[0]
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def text_value(value: Any) -> str:
    value = scalar(value)
    if value is None:
        return ""
    try:
        if bool(pd.isna(value)):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def is_intervention(value: Any) -> bool:
    value = scalar(value)
    if value is None:
        return False
    try:
        return math.isfinite(float(value)) and float(value) > 0.5
    except (TypeError, ValueError):
        return text_value(value).lower() in {"true", "1", "yes"}


def normalize_recovery_id(value: Any) -> str:
    """Accept the stored ID and, for compatibility, the stored English text."""
    value = text_value(value)
    if value in LEGACY_RECOVERY_IDS:
        return LEGACY_RECOVERY_IDS[value]
    if value in LEGACY_RECOVERY_TEXT:
        return LEGACY_RECOVERY_TEXT[value]
    if value in RECOVERY_LANGUAGES:
        return value
    for recovery_id, language in RECOVERY_LANGUAGES.items():
        if value == language:
            return recovery_id
    return ""


def parquet_files(root: Path, relative_dir: str) -> list[Path]:
    files = sorted((root / relative_dir).rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files found under {root / relative_dir}")
    return files


def load_frame_table(root: Path) -> pd.DataFrame:
    frames = pd.concat([pd.read_parquet(path) for path in parquet_files(root, "data")], ignore_index=True)
    required = {
        "episode_index",
        "frame_index",
        "index",
        "task_index",
        "complementary_info.is_intervention",
        "complementary_info.recovery_language_id",
    }
    missing = required - set(frames.columns)
    if missing:
        raise ValueError(f"Source dataset is missing required columns: {sorted(missing)}")
    return frames.sort_values(["episode_index", "frame_index"], kind="stable").reset_index(drop=True)


def load_task_names(root: Path) -> dict[int, str]:
    paths = sorted((root / "meta").glob("tasks*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No task parquet found under {root / 'meta'}")
    tasks = pd.concat([pd.read_parquet(path) for path in paths])
    names: dict[int, str] = {}
    for index, row in tasks.iterrows():
        task_index = row.get("task_index", index)
        names[int(task_index)] = str(index)
    return names


def detect_runs(frames: pd.DataFrame, task_names: dict[int, str]) -> list[InterventionRun]:
    runs: list[InterventionRun] = []
    current: list[dict[str, Any]] = []
    previous_episode: int | None = None
    previous_frame: int | None = None

    def flush() -> None:
        nonlocal current
        if current:
            first, last = current[0], current[-1]
            labels = {
                normalize_recovery_id(item["complementary_info.recovery_language_id"]) for item in current
            }
            labels.discard("")
            task_values = {task_names.get(int(scalar(item["task_index"])), "") for item in current}
            runs.append(
                InterventionRun(
                    source_episode_index=int(first["episode_index"]),
                    source_start_frame=int(first["frame_index"]),
                    source_end_frame=int(last["frame_index"]) + 1,
                    source_indices=[int(item["index"]) for item in current],
                    recovery_language_id=(next(iter(labels)) if len(labels) == 1 else None),
                    original_task=(next(iter(task_values)) if len(task_values) == 1 else None),
                )
            )
        current = []

    for row in frames.to_dict(orient="records"):
        episode = int(row["episode_index"])
        frame = int(row["frame_index"])
        contiguous = previous_episode == episode and previous_frame is not None and frame == previous_frame + 1
        if not is_intervention(row["complementary_info.is_intervention"]):
            flush()
        elif not contiguous:
            flush()
            current.append(row)
        else:
            current.append(row)
        previous_episode, previous_frame = episode, frame
    flush()
    return runs


def infer_original_task(task: str | None, source_task: str | None) -> str:
    if task:
        return task.strip()
    source_task = (source_task or "").strip()
    if source_task.startswith("Original task:"):
        source_task = source_task[len("Original task:") :].strip()
        if " Recovery task:" in source_task:
            source_task = source_task.split(" Recovery task:", 1)[0].strip()
    if source_task and source_task not in RECOVERY_LANGUAGES and source_task not in RECOVERY_LANGUAGES.values():
        return source_task
    raise ValueError("Cannot infer the original task; provide --original-task.")


def validate_runs(runs: list[InterventionRun], on_invalid: str) -> tuple[list[InterventionRun], list[dict[str, Any]]]:
    valid: list[InterventionRun] = []
    skipped: list[dict[str, Any]] = []
    for run in runs:
        problem = None
        if not run.recovery_language_id:
            problem = "missing or unsupported recovery_language_id"
        elif run.original_task is None:
            problem = "multiple source task values in one intervention run"
        if problem is None:
            valid.append(run)
            continue
        entry = {**run_manifest(run), "reason": problem}
        if on_invalid == "error":
            raise ValueError(f"Invalid intervention run: {json.dumps(entry, ensure_ascii=False)}")
        skipped.append(entry)
    return valid, skipped


def print_runs(runs: list[InterventionRun], skipped: list[dict[str, Any]]) -> None:
    print(f"检测到连续人工干预片段：{len(runs)} 个")
    for number, run in enumerate(runs):
        print(
            f"  [{number}] source_episode={run.source_episode_index} "
            f"frames=[{run.source_start_frame},{run.source_end_frame}) "
            f"length={run.frame_count} recovery_id={run.recovery_language_id}"
        )
    if skipped:
        print(f"跳过无效片段：{len(skipped)} 个")


def run_manifest(run: InterventionRun) -> dict[str, Any]:
    return {
        "source_episode_index": run.source_episode_index,
        "source_start_frame": run.source_start_frame,
        "source_end_frame": run.source_end_frame,
        "frame_count": run.frame_count,
        "recovery_language_id": run.recovery_language_id,
        "original_task": run.original_task,
        "task": run.task,
    }


def prepare_frame_value(value: Any, feature: dict[str, Any]) -> Any:
    """Match source scalar/image values to the v3 feature shape expected by add_frame."""
    if isinstance(value, str):
        return value
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    array = np.asarray(value)
    expected_shape = tuple(feature.get("shape", ()))
    if feature["dtype"] in {"image", "video"}:
        if array.ndim != 3 or len(expected_shape) != 3:
            raise ValueError(
                f"Expected one image frame with shape (channels, height, width) or "
                f"(height, width, channels), got {array.shape}: {feature}"
            )
        names = list(feature.get("names") or [])
        if {"height", "width", "channels"}.issubset(names):
            height = expected_shape[names.index("height")]
            width = expected_shape[names.index("width")]
            channels = expected_shape[names.index("channels")]
        else:
            channels, height, width = expected_shape
        expected_hwc = (height, width, channels)
        expected_chw = (channels, height, width)
        if array.shape == expected_chw:
            array = np.moveaxis(array, 0, -1)
        if array.shape != expected_hwc:
            raise ValueError(
                f"Cannot convert image frame from {array.shape} to {expected_hwc}: {feature}"
            )
        return np.ascontiguousarray(array)
    if expected_shape and array.shape != expected_shape:
        try:
            return array.reshape(expected_shape)
        except ValueError as exc:
            raise ValueError(
                f"Cannot reshape source feature from {array.shape} to {expected_shape}: {feature}"
            ) from exc
    return array


def select_video_frame(
    video_batch: Any,
    batch_offset: int,
    batch_size: int,
    video_key: str,
) -> np.ndarray:
    """Select one frame while preserving a squeezed single-frame batch.

    ``LeRobotDataset._query_videos`` squeezes the leading batch dimension. A
    one-frame batch therefore arrives as a single HWC/CHW image rather than a
    one-element NHWC/NCHW batch.
    """
    if batch_size < 1 or not 0 <= batch_offset < batch_size:
        raise ValueError(
            f"Invalid video batch offset {batch_offset} for batch size {batch_size} ({video_key})"
        )
    if hasattr(video_batch, "detach"):
        video_batch = video_batch.detach().cpu().numpy()
    array = np.asarray(video_batch)

    if array.ndim == 4:
        if array.shape[0] != batch_size:
            raise ValueError(
                f"Video batch for {video_key!r} contains {array.shape[0]} frames, "
                f"expected {batch_size}: shape={array.shape}"
            )
        return array[batch_offset]
    if batch_size == 1 and array.ndim == 3:
        return array
    raise ValueError(
        f"Expected a frame batch with shape (frames, height, width, channels) or a "
        f"squeezed single frame for {video_key!r}, got shape {array.shape}"
    )


def extract(args: argparse.Namespace) -> dict[str, Any]:
    source_root = args.source_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    if not source_root.is_dir():
        raise FileNotFoundError(f"Source root does not exist: {source_root}")
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output_root}; choose a new path")

    frames = load_frame_table(source_root)
    task_names = load_task_names(source_root)
    runs, skipped = [], []
    detected = detect_runs(frames, task_names)
    for run in detected:
        run.original_task = infer_original_task(args.original_task, run.original_task)
    runs, skipped = validate_runs(detected, args.on_invalid)
    for run in runs:
        run.task = build_recovery_task(run.original_task or "", run.recovery_language_id or "")
    if args.max_segments is not None:
        runs = runs[: args.max_segments]
    print_runs(runs, skipped)

    manifest: dict[str, Any] = {
        "format": "lerobot_v3.0",
        "source_root": str(source_root),
        "output_root": str(output_root),
        "output_repo_id": args.output_repo_id,
        "runs": [run_manifest(run) for run in runs],
        "skipped": skipped,
    }
    if args.dry_run:
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return manifest

    source = LeRobotDataset(
        args.source_repo_id,
        root=source_root,
        download_videos=False,
        video_backend=args.video_backend,
    )
    features = copy.deepcopy({key: value for key, value in source.features.items() if key not in DEFAULT_FEATURES})
    output = LeRobotDataset.create(
        args.output_repo_id,
        fps=source.fps,
        features=features,
        root=output_root,
        robot_type=source.meta.robot_type,
        use_videos=bool(source.meta.video_keys),
        image_writer_processes=0,
        image_writer_threads=0,
        video_backend=args.video_backend,
        batch_encoding_size=1,
        vcodec=args.vcodec,
    )
    index_to_relative = {
        int(scalar(value)): relative for relative, value in enumerate(source.hf_dataset["index"])
    }
    video_keys = list(source.meta.video_keys)
    custom_keys = list(features)
    manifest_path = output_root / "intervention_manifest.json"
    try:
        for output_episode, run in enumerate(runs):
            relative_indices = [index_to_relative[index] for index in run.source_indices]
            for offset in range(0, len(relative_indices), args.decode_batch_size):
                batch_relative = relative_indices[offset : offset + args.decode_batch_size]
                raw_rows = [source.hf_dataset[index] for index in batch_relative]
                timestamps = [float(scalar(row["timestamp"])) for row in raw_rows]
                episode_index = int(scalar(raw_rows[0]["episode_index"]))
                videos = source._query_videos({key: timestamps for key in video_keys}, episode_index)
                for batch_offset, row in enumerate(raw_rows):
                    frame: dict[str, Any] = {
                        key: prepare_frame_value(row[key], features[key])
                        for key in custom_keys
                        if key not in video_keys
                    }
                    frame.update(
                        {
                            key: prepare_frame_value(
                                select_video_frame(
                                    videos[key],
                                    batch_offset,
                                    len(batch_relative),
                                    key,
                                ),
                                features[key],
                            )
                            for key in video_keys
                        }
                    )
                    frame["task"] = run.task
                    output.add_frame(frame)
            output.save_episode(
                parallel_encoding=False,
                extra_episode_metadata={
                    "source_episode_index": run.source_episode_index,
                    "source_start_frame": run.source_start_frame,
                    "source_end_frame": run.source_end_frame,
                    "recovery_language_id": run.recovery_language_id,
                },
            )
            print(f"已写入 output episode {output_episode}: {run.task}")
        output.finalize()
    except Exception:
        output.finalize()
        raise

    manifest["output_num_episodes"] = len(runs)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"转换完成：{output_root}")
    print(f"清单：{manifest_path}")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--source-repo-id", default="local/source")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--output-repo-id", required=True)
    parser.add_argument("--original-task", help="English original task; required when it cannot be inferred")
    parser.add_argument("--on-invalid", choices=("error", "skip"), default="error")
    parser.add_argument("--decode-batch-size", type=int, default=64)
    parser.add_argument("--max-segments", type=int, help="Optional limit, useful for validating a small output")
    parser.add_argument("--video-backend", choices=("pyav", "torchcodec"), default="pyav")
    parser.add_argument("--vcodec", choices=("h264", "hevc", "libsvtav1"), default="h264")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.decode_batch_size < 1:
        parser.error("--decode-batch-size must be >= 1")
    if args.max_segments is not None and args.max_segments < 1:
        parser.error("--max-segments must be >= 1")
    extract(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
