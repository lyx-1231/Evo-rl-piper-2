#!/usr/bin/env python
"""Extract manual interventions and successful recovery-policy attempts.

Every source segment becomes one episode in a new LeRobot v3 dataset:

- manual intervention: a contiguous ``complementary_info.is_intervention=1`` run;
- recovery policy success: a contiguous ``complementary_info.is_recoverypolicy=1``
  run with ``complementary_info.is_recovery_success=1`` and one attempt id.

The source dataset is opened read-only and is never modified. Segments without a
valid, unique recovery language use ``--fallback-language`` and are marked in the
output episode metadata and extraction reports.

Example:
    python scripts/extract_recovery_segments.py \
        --source-root datas/eval_kettle_auto_rollout1_merge \
        --output-root datas/kettle_recovery_segments
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from extract_intervention_dataset import (  # noqa: E402
    infer_original_task,
    load_frame_table,
    load_task_names,
    normalize_recovery_id,
    prepare_frame_value,
    scalar,
    select_video_frame,
    text_value,
)
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402
from lerobot.datasets.utils import DEFAULT_FEATURES  # noqa: E402
from lerobot.utils.recovery_language import RECOVERY_LANGUAGES  # noqa: E402


DEFAULT_FALLBACK_LANGUAGE = "Put the kettle in the center of the green plate."
MANUAL_SOURCE = "manual_intervention"
RECOVERY_SOURCE = "recovery_policy_success"
INTERVENTION_FIELD = "complementary_info.is_intervention"
RECOVERY_FIELD = "complementary_info.is_recoverypolicy"
RECOVERY_SUCCESS_FIELD = "complementary_info.is_recovery_success"
RECOVERY_ATTEMPT_FIELD = "complementary_info.recovery_attempt_id"
RECOVERY_LANGUAGE_ID_FIELD = "complementary_info.recovery_language_id"
RECOVERY_LANGUAGE_FIELD = "complementary_info.recovery_language"


@dataclass
class RecoverySegment:
    source_episode_index: int
    source_start_frame: int
    source_end_frame: int
    source_indices: list[int]
    source_kind: str
    source_recovery_attempt_id: int | None
    source_recovery_language_ids: list[str]
    source_task: str | None
    original_task: str | None = None
    recovery_language_id: str | None = None
    recovery_language: str | None = None
    task: str | None = None
    language_source: str | None = None
    fallback_reason: str | None = None

    @property
    def frame_count(self) -> int:
        return len(self.source_indices)


def _flag(value: Any) -> bool:
    value = scalar(value)
    try:
        return math.isfinite(float(value)) and float(value) > 0.5
    except (TypeError, ValueError):
        return text_value(value).lower() in {"true", "1", "yes"}


def _recovery_success(value: Any) -> bool:
    value = scalar(value)
    try:
        return int(float(value)) == 1
    except (TypeError, ValueError):
        return False


def _attempt_id(value: Any) -> int:
    value = scalar(value)
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def _source_predicate(source_kind: str, row: dict[str, Any]) -> bool:
    if source_kind == MANUAL_SOURCE:
        return _flag(row[INTERVENTION_FIELD])
    if source_kind == RECOVERY_SOURCE:
        return _flag(row[RECOVERY_FIELD]) and _recovery_success(row[RECOVERY_SUCCESS_FIELD])
    raise ValueError(f"Unsupported source kind: {source_kind}")


def _task_names_for_rows(
    rows: list[dict[str, Any]],
    task_names: dict[int, str],
) -> list[str]:
    return [
        text_value(task_names.get(int(scalar(row["task_index"])), ""))
        for row in rows
    ]


def detect_source_segments(
    frames: Any,
    task_names: dict[int, str],
    *,
    source_kind: str,
) -> list[RecoverySegment]:
    """Find contiguous source runs, splitting recovery attempts at attempt boundaries."""
    segments: list[RecoverySegment] = []
    current: list[dict[str, Any]] = []
    previous_episode: int | None = None
    previous_frame: int | None = None
    current_attempt_id: int | None = None

    def flush() -> None:
        nonlocal current, current_attempt_id
        if not current:
            return
        first, last = current[0], current[-1]
        language_ids = sorted(
            {
                text_value(row[RECOVERY_LANGUAGE_ID_FIELD])
                for row in current
                if text_value(row[RECOVERY_LANGUAGE_ID_FIELD])
            }
        )
        tasks = sorted(set(_task_names_for_rows(current, task_names)))
        segments.append(
            RecoverySegment(
                source_episode_index=int(first["episode_index"]),
                source_start_frame=int(first["frame_index"]),
                source_end_frame=int(last["frame_index"]) + 1,
                source_indices=[int(row["index"]) for row in current],
                source_kind=source_kind,
                source_recovery_attempt_id=current_attempt_id,
                source_recovery_language_ids=language_ids,
                source_task=tasks[0] if len(tasks) == 1 else None,
            )
        )
        current = []
        current_attempt_id = None

    for row in frames.to_dict(orient="records"):
        episode_index = int(row["episode_index"])
        frame_index = int(row["frame_index"])
        attempt_id = (
            _attempt_id(row[RECOVERY_ATTEMPT_FIELD])
            if source_kind == RECOVERY_SOURCE
            else None
        )
        active = _source_predicate(source_kind, row)
        contiguous = (
            previous_episode == episode_index
            and previous_frame is not None
            and frame_index == previous_frame + 1
        )
        same_attempt = source_kind != RECOVERY_SOURCE or attempt_id == current_attempt_id
        if not active:
            flush()
        elif not current:
            current.append(row)
            current_attempt_id = attempt_id
        elif not contiguous or not same_attempt:
            flush()
            current.append(row)
            current_attempt_id = attempt_id
        else:
            current.append(row)
        previous_episode, previous_frame = episode_index, frame_index
    flush()
    return segments


def _resolve_language(
    segment: RecoverySegment,
    *,
    original_task_override: str | None,
    fallback_language: str,
) -> None:
    segment.original_task = infer_original_task(original_task_override, segment.source_task)
    normalized_ids = {
        normalize_recovery_id(value)
        for value in segment.source_recovery_language_ids
    }
    normalized_ids.discard("")

    if not segment.source_recovery_language_ids:
        fallback_reason = "missing_recovery_language_id"
    elif not normalized_ids:
        fallback_reason = "unsupported_recovery_language_id"
    elif len(normalized_ids) > 1:
        fallback_reason = "conflicting_recovery_language_ids"
    else:
        fallback_reason = None

    if fallback_reason is None:
        recovery_id = next(iter(normalized_ids))
        segment.recovery_language_id = recovery_id
        segment.recovery_language = RECOVERY_LANGUAGES[recovery_id]
        segment.task = (
            f"Original task: {segment.original_task} "
            f"Recovery task: {segment.recovery_language}"
        )
        segment.language_source = "source"
        segment.fallback_reason = None
        return

    segment.recovery_language_id = fallback_language
    segment.recovery_language = fallback_language
    segment.task = (
        f"Original task: {segment.original_task} "
        f"Recovery task: {fallback_language}"
    )
    segment.language_source = "fallback"
    segment.fallback_reason = fallback_reason


def prepare_segments(
    frames: Any,
    task_names: dict[int, str],
    *,
    original_task: str | None,
    fallback_language: str,
) -> list[RecoverySegment]:
    manual = detect_source_segments(frames, task_names, source_kind=MANUAL_SOURCE)
    recovery = detect_source_segments(frames, task_names, source_kind=RECOVERY_SOURCE)

    manual_indices = {index for segment in manual for index in segment.source_indices}
    recovery_indices = {index for segment in recovery for index in segment.source_indices}
    overlap = manual_indices & recovery_indices
    if overlap:
        examples = sorted(overlap)[:10]
        raise ValueError(
            "Manual-intervention and successful-recovery frames overlap; "
            f"cannot assign each frame to one source kind. Source indices: {examples}"
        )

    segments = sorted(
        [*manual, *recovery],
        key=lambda segment: (
            segment.source_episode_index,
            segment.source_start_frame,
            segment.source_kind,
        ),
    )
    for segment in segments:
        _resolve_language(
            segment,
            original_task_override=original_task,
            fallback_language=fallback_language,
        )
    return segments


def segment_manifest_entry(
    output_episode_index: int,
    segment: RecoverySegment,
) -> dict[str, Any]:
    return {
        "output_episode_index": output_episode_index,
        "source_kind": segment.source_kind,
        "source_episode_index": segment.source_episode_index,
        "source_start_frame": segment.source_start_frame,
        "source_end_frame": segment.source_end_frame,
        "frame_count": segment.frame_count,
        "source_recovery_attempt_id": segment.source_recovery_attempt_id,
        "source_recovery_language_ids": segment.source_recovery_language_ids,
        "recovery_language_id": segment.recovery_language_id,
        "recovery_language": segment.recovery_language,
        "language_source": segment.language_source,
        "fallback_reason": segment.fallback_reason,
        "task": segment.task,
    }


def _markdown_escape(value: Any) -> str:
    return str(value if value is not None else "-").replace("|", "\\|").replace("\n", " ")


def render_markdown_report(manifest: dict[str, Any]) -> str:
    lines = [
        "# Recovery segment extraction",
        "",
        f"- Source dataset: `{manifest['source_root']}`",
        f"- Output dataset: `{manifest['output_root']}`",
        f"- Output episodes: {manifest['output_episode_count']}",
        f"- Output frames: {manifest['output_frame_count']}",
        f"- Manual-intervention episodes: {len(manifest['manual_episode_indices'])}",
        f"- Successful-recovery episodes: {len(manifest['recovery_policy_episode_indices'])}",
        f"- Fallback-language episodes: {len(manifest['fallback_episode_indices'])}",
        "",
        "Every row corresponds to one separately saved output episode.",
        "",
        "| Output episode | Source kind | Source episode | Source frames | Attempt | Recovery language | Fallback |",
        "| ---: | --- | ---: | --- | ---: | --- | --- |",
    ]
    for entry in manifest["segments"]:
        lines.append(
            "| {output_episode_index} | {source_kind} | {source_episode_index} | "
            "[{source_start_frame}, {source_end_frame}) | {attempt} | {language} | {fallback} |".format(
                output_episode_index=entry["output_episode_index"],
                source_kind=_markdown_escape(entry["source_kind"]),
                source_episode_index=entry["source_episode_index"],
                source_start_frame=entry["source_start_frame"],
                source_end_frame=entry["source_end_frame"],
                attempt=_markdown_escape(entry["source_recovery_attempt_id"]),
                language=_markdown_escape(entry["recovery_language_id"]),
                fallback="yes" if entry["language_source"] == "fallback" else "no",
            )
        )
    lines.append("")
    return "\n".join(lines)


def _ensure_safe_paths(source_root: Path, output_root: Path) -> None:
    if output_root == source_root:
        raise ValueError("Output root must differ from the source dataset root.")
    if output_root.is_relative_to(source_root):
        raise ValueError("Output root cannot be inside the source dataset root.")
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {output_root}; choose a new output path"
        )


def extract(args: argparse.Namespace) -> dict[str, Any]:
    source_root = args.source_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    if not source_root.is_dir():
        raise FileNotFoundError(f"Source root does not exist: {source_root}")
    _ensure_safe_paths(source_root, output_root)

    frames = load_frame_table(source_root)
    missing = {
        RECOVERY_FIELD,
        RECOVERY_SUCCESS_FIELD,
        RECOVERY_ATTEMPT_FIELD,
        RECOVERY_LANGUAGE_ID_FIELD,
    } - set(frames.columns)
    if missing:
        raise ValueError(f"Source dataset is missing required columns: {sorted(missing)}")

    segments = prepare_segments(
        frames,
        load_task_names(source_root),
        original_task=args.original_task,
        fallback_language=args.fallback_language,
    )
    if args.max_segments is not None:
        segments = segments[: args.max_segments]

    manifest: dict[str, Any] = {
        "format": "lerobot_v3.0",
        "source_root": str(source_root),
        "output_root": str(output_root),
        "output_repo_id": args.output_repo_id,
        "fallback_language": args.fallback_language,
        "output_episode_count": len(segments),
        "output_frame_count": sum(segment.frame_count for segment in segments),
        "manual_episode_indices": [
            index for index, segment in enumerate(segments)
            if segment.source_kind == MANUAL_SOURCE
        ],
        "recovery_policy_episode_indices": [
            index for index, segment in enumerate(segments)
            if segment.source_kind == RECOVERY_SOURCE
        ],
        "fallback_episode_indices": [
            index for index, segment in enumerate(segments)
            if segment.language_source == "fallback"
        ],
        "segments": [
            segment_manifest_entry(index, segment)
            for index, segment in enumerate(segments)
        ],
    }

    print(
        f"Detected {len(segments)} segments: "
        f"manual={len(manifest['manual_episode_indices'])}, "
        f"successful_recovery={len(manifest['recovery_policy_episode_indices'])}, "
        f"fallback={len(manifest['fallback_episode_indices'])}, "
        f"frames={manifest['output_frame_count']}"
    )
    if args.dry_run:
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return manifest

    source = LeRobotDataset(
        args.source_repo_id,
        root=source_root,
        download_videos=False,
        video_backend=args.video_backend,
    )
    features = copy.deepcopy(
        {
            key: value
            for key, value in source.features.items()
            if key not in DEFAULT_FEATURES
        }
    )
    required_features = {
        INTERVENTION_FIELD,
        RECOVERY_FIELD,
        RECOVERY_SUCCESS_FIELD,
        RECOVERY_ATTEMPT_FIELD,
        RECOVERY_LANGUAGE_ID_FIELD,
    } - set(features)
    if required_features:
        raise ValueError(
            "Source dataset features are missing required columns: "
            f"{sorted(required_features)}"
        )
    if RECOVERY_LANGUAGE_FIELD not in features:
        features[RECOVERY_LANGUAGE_FIELD] = {
            "dtype": "string",
            "shape": (1,),
            "names": ["recovery_language"],
        }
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
        int(scalar(value)): relative
        for relative, value in enumerate(source.hf_dataset["index"])
    }
    video_keys = list(source.meta.video_keys)
    custom_keys = list(features)

    try:
        for output_episode_index, segment in enumerate(segments):
            relative_indices = [
                index_to_relative[index]
                for index in segment.source_indices
            ]
            for offset in range(0, len(relative_indices), args.decode_batch_size):
                batch_relative = relative_indices[offset : offset + args.decode_batch_size]
                raw_rows = [source.hf_dataset[index] for index in batch_relative]
                timestamps = [float(scalar(row["timestamp"])) for row in raw_rows]
                episode_index = int(scalar(raw_rows[0]["episode_index"]))
                videos = source._query_videos(
                    {key: timestamps for key in video_keys},
                    episode_index,
                )
                for batch_offset, row in enumerate(raw_rows):
                    frame = {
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
                    frame["task"] = segment.task
                    frame[RECOVERY_LANGUAGE_ID_FIELD] = segment.recovery_language_id
                    frame[RECOVERY_LANGUAGE_FIELD] = segment.recovery_language
                    output.add_frame(frame)

            output.save_episode(
                parallel_encoding=False,
                extra_episode_metadata={
                    "source_kind": segment.source_kind,
                    "source_episode_index": segment.source_episode_index,
                    "source_start_frame": segment.source_start_frame,
                    "source_end_frame": segment.source_end_frame,
                    "source_recovery_attempt_id": (
                        segment.source_recovery_attempt_id
                        if segment.source_recovery_attempt_id is not None
                        else -1
                    ),
                    "recovery_language_id": segment.recovery_language_id,
                    "language_source": segment.language_source,
                    "language_fallback": segment.language_source == "fallback",
                    "fallback_reason": segment.fallback_reason or "",
                },
            )
            print(
                f"Saved output episode {output_episode_index}: "
                f"{segment.source_kind} source_episode={segment.source_episode_index} "
                f"frames=[{segment.source_start_frame},{segment.source_end_frame}) "
                f"language={segment.recovery_language_id} "
                f"fallback={segment.language_source == 'fallback'}"
            )
        output.finalize()
    except Exception:
        output.finalize()
        raise

    manifest_path = output_root / "recovery_segments_manifest.json"
    report_path = output_root / "RECOVERY_SEGMENTS.md"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    report_path.write_text(render_markdown_report(manifest), encoding="utf-8")
    print(f"Extraction complete: {output_root}")
    print(f"Manifest: {manifest_path}")
    print(f"Episode report: {report_path}")
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--source-repo-id", default="local/source")
    parser.add_argument("--output-repo-id")
    parser.add_argument(
        "--original-task",
        help="Original task language; inferred from source task metadata when omitted.",
    )
    parser.add_argument(
        "--fallback-language",
        default=DEFAULT_FALLBACK_LANGUAGE,
        help="Language stored for segments without a valid unique recovery_language_id.",
    )
    parser.add_argument("--decode-batch-size", type=int, default=64)
    parser.add_argument("--max-segments", type=int)
    parser.add_argument("--video-backend", choices=("pyav", "torchcodec"), default="pyav")
    parser.add_argument("--vcodec", choices=("h264", "hevc", "libsvtav1"), default="h264")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if not args.fallback_language.strip():
        parser.error("--fallback-language must be non-empty.")
    args.fallback_language = args.fallback_language.strip()
    if args.decode_batch_size < 1:
        parser.error("--decode-batch-size must be >= 1")
    if args.max_segments is not None and args.max_segments < 1:
        parser.error("--max-segments must be >= 1")
    if args.output_repo_id is None:
        args.output_repo_id = f"local/{args.output_root.expanduser().resolve().name}"
    return args


def main(argv: list[str] | None = None) -> int:
    extract(parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
