#!/usr/bin/env python
"""Render LeRobot v2.1/v3 head footage with dataset label segment boundaries.

The visualization is intentionally label-driven. It does not infer action sources
from action deltas, task text, or visual motion.

Primary dataset fields:

- ``complementary_info.is_intervention``: manual teleoperation takeover.
- ``complementary_info.is_recoverypolicy``: grasp/recovery-policy execution.
- ``complementary_info.recovery_attempt_id`` and recovery metadata.
- ``complementary_info.collector_policy_id``: recorded action-source identifier.

After ``scripts/finalize_recovery_intervention_labels.py`` has been run,
``is_intervention=1`` can also mean a successful recovery action. Such overlaps
are rendered as grasp-policy frames and explicitly reported, not mislabeled as
manual intervention.

Examples:

    python scripts/visualize_head_label_segments.py datas/eval_test
    python scripts/visualize_head_label_segments.py datas/eval_test --episode 0 --preview
    python scripts/visualize_head_label_segments.py datas/eval_test --list-only
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import av
import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont


INTERVENTION_FIELD = "complementary_info.is_intervention"
RECOVERY_FIELD = "complementary_info.is_recoverypolicy"
ATTEMPT_FIELD = "complementary_info.recovery_attempt_id"
SUCCESS_FIELD = "complementary_info.is_recovery_success"
LANGUAGE_ID_FIELD = "complementary_info.recovery_language_id"
LANGUAGE_FIELD = "complementary_info.recovery_language"
COLLECTOR_FIELD = "complementary_info.collector_policy_id"
STATE_FIELD = "complementary_info.state"
GRASP_COLLECTOR_ID = "grasp_recovery"
HUMAN_COLLECTOR_ID = "human"
PANEL_HEIGHT = 190


@dataclass(frozen=True)
class Category:
    key: str
    label_cn: str
    label_short: str
    color_rgb: tuple[int, int, int]

    @property
    def color_bgr(self) -> tuple[int, int, int]:
        return self.color_rgb[2], self.color_rgb[1], self.color_rgb[0]


CATEGORIES = {
    "original": Category("original", "原始策略执行", "ORIGINAL POLICY", (52, 168, 83)),
    "grasp": Category("grasp", "抓取/恢复策略执行", "GRASP POLICY", (255, 152, 0)),
    "human": Category("human", "人工干预", "HUMAN INTERVENTION", (156, 39, 176)),
    "hold": Category("hold", "恢复流程/姿态保持", "RECOVERY HOLD", (0, 172, 193)),
    "conflict": Category("conflict", "标注冲突或非法", "LABEL CONFLICT", (220, 53, 69)),
}
CATEGORY_ORDER = (
    CATEGORIES["original"],
    CATEGORIES["grasp"],
    CATEGORIES["human"],
    CATEGORIES["hold"],
    CATEGORIES["conflict"],
)


@dataclass(frozen=True)
class FrameLabels:
    category: Category
    is_intervention: float
    is_recoverypolicy: float
    attempt_id: int
    recovery_success: int
    collector_policy_id: str
    recovery_language_id: str
    recovery_language: str
    state: float
    issues: tuple[str, ...]


@dataclass
class EpisodeLabels:
    episode_index: int
    frame_index: np.ndarray
    timestamp: np.ndarray
    labels: list[FrameLabels]


@dataclass
class Segment:
    episode_index: int
    start_local: int
    end_local: int
    start_frame: int
    end_frame_exclusive: int
    start_time_s: float
    end_time_s: float
    labels: FrameLabels
    issues: tuple[str, ...]

    @property
    def frame_count(self) -> int:
        return self.end_local - self.start_local


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset",
        nargs="?",
        default="datas/eval_test",
        type=Path,
        help="LeRobot dataset root (default: datas/eval_test)",
    )
    parser.add_argument(
        "--camera-key",
        default="observation.images.head",
        help="Video observation key to annotate (default: observation.images.head)",
    )
    parser.add_argument(
        "--episode",
        action="append",
        type=int,
        default=[],
        help="Render only this episode index; repeat to select several episodes.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Output directory (default: <dataset>/visualizations/head_label_segments).",
    )
    parser.add_argument(
        "--list-only",
        action="store_true",
        help="Print/write label segments without rendering videos.",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Open the rendered video in an OpenCV window (q/Esc quits).",
    )
    return parser.parse_args()


def read_parquet_tables(paths: list[Path], columns: list[str] | None = None) -> pa.Table:
    if not paths:
        raise FileNotFoundError("No parquet files found.")
    tables = [pq.read_table(path, columns=columns) for path in paths]
    table = pa.concat_tables(tables, promote_options="default")
    if "index" in table.column_names:
        order = np.argsort(table["index"].to_numpy(zero_copy_only=False))
        table = table.take(order)
    return table


def numeric_column(table: pa.Table, name: str, default: float) -> np.ndarray:
    if name not in table.column_names:
        return np.full(table.num_rows, default, dtype=np.float64)
    values = table[name].to_pylist()
    return np.asarray(
        [default if value is None else float(value) for value in values],
        dtype=np.float64,
    )


def integer_column(table: pa.Table, name: str, default: int) -> np.ndarray:
    if name not in table.column_names:
        return np.full(table.num_rows, default, dtype=np.int64)
    values = table[name].to_pylist()
    return np.asarray(
        [default if value is None else int(value) for value in values],
        dtype=np.int64,
    )


def text_column(table: pa.Table, name: str) -> list[str]:
    if name not in table.column_names:
        return [""] * table.num_rows
    return ["" if value is None else str(value) for value in table[name].to_pylist()]


def validate_binary(value: float, field_name: str, issues: list[str]) -> bool:
    if not math.isfinite(value):
        issues.append(f"{field_name} is not finite")
        return False
    if value not in (0.0, 1.0):
        issues.append(f"{field_name}={value:g} is not 0 or 1")
    return value >= 0.5


def classify_frame(
    *,
    is_intervention: float,
    is_recoverypolicy: float,
    attempt_id: int,
    recovery_success: int,
    collector_policy_id: str,
    recovery_language_id: str,
    recovery_language: str,
    state: float,
) -> FrameLabels:
    """Classify one frame using stored labels only."""
    issues: list[str] = []
    intervention = validate_binary(is_intervention, INTERVENTION_FIELD, issues)
    recovery = validate_binary(is_recoverypolicy, RECOVERY_FIELD, issues)
    collector = collector_policy_id.strip()
    recovery_language_id = recovery_language_id.strip()
    recovery_language = recovery_language.strip()

    if recovery_success not in (-1, 0, 1):
        issues.append(f"{SUCCESS_FIELD}={recovery_success} is not -1, 0, or 1")

    if issues:
        category = CATEGORIES["conflict"]
    elif recovery:
        if attempt_id <= 0:
            issues.append(f"{RECOVERY_FIELD}=1 but recovery_attempt_id is 0")
        if collector == HUMAN_COLLECTOR_ID:
            issues.append(
                "is_recoverypolicy=1 conflicts with collector_policy_id='human'"
            )
            category = CATEGORIES["conflict"]
        elif intervention and recovery_success != 1:
            issues.append(
                "is_recoverypolicy and is_intervention overlap without a successful "
                "post-processing outcome"
            )
            category = CATEGORIES["conflict"]
        else:
            category = CATEGORIES["grasp"]
            if intervention:
                issues.append(
                    "is_intervention=1 overlaps grasp policy; this is expected only "
                    "after successful-recovery post-processing"
                )
            if collector and collector != GRASP_COLLECTOR_ID:
                issues.append(
                    f"collector_policy_id={collector!r} differs from "
                    f"{GRASP_COLLECTOR_ID!r} during recovery"
                )
    elif intervention:
        category = CATEGORIES["human"]
        if collector and collector != HUMAN_COLLECTOR_ID:
            issues.append(
                f"collector_policy_id={collector!r} differs from "
                f"{HUMAN_COLLECTOR_ID!r} during manual intervention"
            )
    elif collector == HUMAN_COLLECTOR_ID:
        category = CATEGORIES["human"]
        issues.append(
            "collector_policy_id='human' but is_intervention=0; classified as human"
        )
    elif collector == GRASP_COLLECTOR_ID:
        category = CATEGORIES["conflict"]
        issues.append(
            "collector_policy_id='grasp_recovery' but is_recoverypolicy=0"
        )
    elif state > 0.5 or attempt_id > 0 or recovery_language_id or recovery_language:
        category = CATEGORIES["hold"]
        if recovery_success != -1:
            issues.append(
                f"{SUCCESS_FIELD}={recovery_success} outside recovery-policy frames"
            )
    else:
        category = CATEGORIES["original"]
        if recovery_success != -1:
            issues.append(
                f"{SUCCESS_FIELD}={recovery_success} outside recovery-policy frames"
            )
        if not collector:
            issues.append("collector_policy_id is empty")

    return FrameLabels(
        category=category,
        is_intervention=is_intervention,
        is_recoverypolicy=is_recoverypolicy,
        attempt_id=attempt_id,
        recovery_success=recovery_success,
        collector_policy_id=collector,
        recovery_language_id=recovery_language_id,
        recovery_language=recovery_language,
        state=state,
        issues=tuple(dict.fromkeys(issues)),
    )


def build_episode_labels_from_table(
    table: pa.Table, episode_index: int
) -> EpisodeLabels:
    if table.num_rows == 0:
        raise ValueError(f"Episode {episode_index} has no data rows")
    episode_indices = integer_column(table, "episode_index", -1)
    if not np.all(episode_indices == episode_index):
        raise ValueError(f"Data rows for episode {episode_index} have wrong episode_index")

    frame_index = integer_column(table, "frame_index", -1)
    expected_frames = np.arange(len(frame_index), dtype=np.int64)
    if not np.array_equal(frame_index, expected_frames):
        raise ValueError(
            f"Episode {episode_index} frame_index must be contiguous from 0; "
            f"got {frame_index[:10].tolist()}..."
        )

    label_columns = {
        "is_intervention": numeric_column(table, INTERVENTION_FIELD, math.nan),
        "is_recoverypolicy": numeric_column(table, RECOVERY_FIELD, math.nan),
        "attempt_id": integer_column(table, ATTEMPT_FIELD, 0),
        "recovery_success": integer_column(table, SUCCESS_FIELD, -1),
        "collector_policy_id": text_column(table, COLLECTOR_FIELD),
        "recovery_language_id": text_column(table, LANGUAGE_ID_FIELD),
        "recovery_language": text_column(table, LANGUAGE_FIELD),
        "state": numeric_column(table, STATE_FIELD, 0.0),
    }
    timestamp = numeric_column(table, "timestamp", math.nan)
    if not np.all(np.isfinite(timestamp)):
        raise ValueError(f"Episode {episode_index} has non-finite timestamps")

    labels = [
        classify_frame(
            is_intervention=float(label_columns["is_intervention"][index]),
            is_recoverypolicy=float(label_columns["is_recoverypolicy"][index]),
            attempt_id=int(label_columns["attempt_id"][index]),
            recovery_success=int(label_columns["recovery_success"][index]),
            collector_policy_id=label_columns["collector_policy_id"][index],
            recovery_language_id=label_columns["recovery_language_id"][index],
            recovery_language=label_columns["recovery_language"][index],
            state=float(label_columns["state"][index]),
        )
        for index in range(len(frame_index))
    ]
    return EpisodeLabels(
        episode_index=episode_index,
        frame_index=frame_index,
        timestamp=timestamp,
        labels=labels,
    )


def build_episode_labels(table: pa.Table, episode_row: dict[str, Any]) -> EpisodeLabels:
    start = int(episode_row["dataset_from_index"])
    end = int(episode_row["dataset_to_index"])
    if start < 0 or end > table.num_rows or end <= start:
        raise ValueError(
            f"Invalid data range [{start}, {end}) for {table.num_rows} rows"
        )
    return build_episode_labels_from_table(
        table.slice(start, end - start),
        int(episode_row["episode_index"]),
    )


def segment_key(labels: FrameLabels) -> tuple[Any, ...]:
    return (
        labels.category.key,
        labels.is_intervention,
        labels.is_recoverypolicy,
        labels.attempt_id,
        labels.recovery_success,
        labels.collector_policy_id,
    )


def build_segments(episode: EpisodeLabels, fps: float) -> list[Segment]:
    if not episode.labels:
        return []

    segments: list[Segment] = []
    start = 0
    for end in range(1, len(episode.labels) + 1):
        if end < len(episode.labels) and segment_key(
            episode.labels[end]
        ) == segment_key(episode.labels[start]):
            continue

        issues = tuple(
            dict.fromkeys(
                issue
                for position in range(start, end)
                for issue in episode.labels[position].issues
            )
        )
        end_time_s = (
            float(episode.timestamp[end])
            if end < len(episode.timestamp)
            else float(episode.timestamp[-1]) + 1.0 / fps
        )
        segments.append(
            Segment(
                episode_index=episode.episode_index,
                start_local=start,
                end_local=end,
                start_frame=int(episode.frame_index[start]),
                end_frame_exclusive=int(episode.frame_index[end - 1]) + 1,
                start_time_s=float(episode.timestamp[start]),
                end_time_s=end_time_s,
                labels=episode.labels[start],
                issues=issues,
            )
        )
        start = end
    return segments


def decode_episode_frames(
    video_path: Path,
    *,
    video_start_s: float,
    episode_timestamps: np.ndarray,
    fps: float,
    sequential: bool = False,
) -> Iterator[np.ndarray]:
    """Decode the frame at each dataset row timestamp, without label inference."""
    if len(episode_timestamps) == 0:
        return

    with av.open(str(video_path)) as container:
        if not container.streams.video:
            raise ValueError(f"No video stream in {video_path}")
        stream = container.streams.video[0]
        if sequential:
            decoded = 0
            for frame in container.decode(stream):
                rgb = frame.to_ndarray(format="rgb24")
                yield cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                decoded += 1
                if decoded >= len(episode_timestamps):
                    return
            raise ValueError(
                f"Decoded {decoded}/{len(episode_timestamps)} required frames "
                f"from {video_path}"
            )

        tolerance_s = 0.5 / fps
        query_times = video_start_s + episode_timestamps
        first_query = float(query_times[0])
        if first_query > tolerance_s:
            container.seek(
                int((first_query - tolerance_s) / float(stream.time_base)),
                stream=stream,
                backward=True,
            )

        query_index = 0
        for frame in container.decode(stream):
            if frame.time is None:
                continue
            frame_time = float(frame.time)
            query_time = float(query_times[query_index])
            if frame_time + tolerance_s < query_time:
                continue
            if frame_time > query_time + tolerance_s:
                raise ValueError(
                    f"{video_path} has no frame within {tolerance_s:.3f}s of "
                    f"dataset timestamp {query_time:.6f}s (decoded {frame_time:.6f}s)"
                )
            rgb = frame.to_ndarray(format="rgb24")
            yield cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            query_index += 1
            if query_index >= len(query_times):
                return

    raise ValueError(
        f"Decoded {query_index}/{len(query_times)} required frames from {video_path}"
    )


def resolve_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
        if bold
        else "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    ]
    for candidate in candidates:
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


class VideoRenderer:
    def __init__(
        self,
        width: int,
        height: int,
        fps: float,
        segments: list[Segment],
        frame_labels: list[FrameLabels],
    ):
        self.width = width
        self.height = height
        self.fps = fps
        self.segments = segments
        self.frame_labels = frame_labels
        segment_frame_count = sum(
            segment.end_local - segment.start_local for segment in segments
        )
        if len(self.frame_labels) != segment_frame_count:
            raise ValueError("Frame labels and segment ranges do not describe the same episode")
        self.segment_index_by_frame: list[int] = []
        for segment_index, segment in enumerate(segments):
            self.segment_index_by_frame.extend(
                [segment_index] * (segment.end_local - segment.start_local)
            )
        self.panel = self._make_panel()
        self.badge_font = resolve_font(20, bold=True)
        self.badge_cache: dict[str, np.ndarray] = {}

    def _make_panel(self) -> np.ndarray:
        panel = np.full((PANEL_HEIGHT, self.width, 3), 28, dtype=np.uint8)
        cv2.line(panel, (0, 0), (self.width, 0), (95, 95, 95), 1)
        for row, categories in enumerate((CATEGORY_ORDER[:3], CATEGORY_ORDER[3:])):
            x = 14
            y = 131 + row * 22
            for category in categories:
                cv2.rectangle(panel, (x, y - 10), (x + 11, y + 1), category.color_bgr, -1)
                cv2.putText(
                    panel,
                    category.label_short,
                    (x + 17, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.39,
                    (230, 230, 230),
                    1,
                    cv2.LINE_AA,
                )
                text_width = cv2.getTextSize(
                    category.label_short,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.39,
                    1,
                )[0][0]
                x += text_width + 38
        cv2.putText(
            panel,
            "Boundaries and colors come only from dataset annotations",
            (14, 180),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (185, 185, 185),
            1,
            cv2.LINE_AA,
        )
        return panel

    def _category_badge(self, labels: FrameLabels) -> np.ndarray:
        text = labels.category.label_cn
        if labels.attempt_id > 0:
            text += f"  attempt={labels.attempt_id}"
        cached = self.badge_cache.get(text)
        if cached is not None:
            return cached

        probe = Image.new("RGBA", (1, 1), (0, 0, 0, 0))
        draw = ImageDraw.Draw(probe)
        bbox = draw.textbbox((0, 0), text, font=self.badge_font)
        badge_width = bbox[2] - bbox[0] + 24
        badge_height = bbox[3] - bbox[1] + 16
        image = Image.new(
            "RGBA",
            (badge_width, badge_height),
            (*labels.category.color_rgb, 220),
        )
        draw = ImageDraw.Draw(image)
        draw.text(
            (12, 7),
            text,
            fill=(255, 255, 255, 255),
            font=self.badge_font,
            stroke_width=1,
            stroke_fill=(0, 0, 0, 255),
        )
        rgba = np.asarray(image)
        badge = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
        self.badge_cache[text] = badge
        return badge

    @staticmethod
    def _paste_badge(frame: np.ndarray, badge: np.ndarray) -> None:
        height, width = badge.shape[:2]
        roi = frame[10 : 10 + height, 10 : 10 + width]
        alpha = badge[:, :, 3:4].astype(np.float32) / 255.0
        roi[:] = (
            roi.astype(np.float32) * (1.0 - alpha)
            + badge[:, :, :3].astype(np.float32) * alpha
        ).astype(np.uint8)

    @staticmethod
    def _text_with_shadow(
        image: np.ndarray,
        text: str,
        origin: tuple[int, int],
        *,
        scale: float = 0.44,
        color: tuple[int, int, int] = (245, 245, 245),
    ) -> None:
        cv2.putText(
            image,
            text,
            origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            image,
            text,
            origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            color,
            1,
            cv2.LINE_AA,
        )

    def render(self, frame_bgr: np.ndarray, local_frame: int, total_frames: int) -> np.ndarray:
        segment = self.segments[self.segment_index_by_frame[local_frame]]
        labels = self.frame_labels[local_frame]
        canvas = np.vstack([frame_bgr, self.panel.copy()])
        self._paste_badge(canvas, self._category_badge(labels))
        self._text_with_shadow(
            canvas,
            (
                f"episode={segment.episode_index:03d}  frame={local_frame}/{total_frames - 1}  "
                f"segment_frames=[{segment.start_frame}, {segment.end_frame_exclusive})"
            ),
            (12, 61),
            scale=0.43,
        )
        self._text_with_shadow(
            canvas,
            (
                f"INT={labels.is_intervention:g}  RECOVERY={labels.is_recoverypolicy:g}  "
                f"SUCCESS={labels.recovery_success}  ATTEMPT={labels.attempt_id}"
            ),
            (12, 81),
            scale=0.42,
            color=(215, 235, 255),
        )
        self._text_with_shadow(
            canvas,
            (
                f"collector={labels.collector_policy_id or '-'}  "
                f"language={labels.recovery_language_id or '-'}"
            ),
            (12, 101),
            scale=0.40,
            color=(235, 235, 235),
        )

        timeline_x0 = 14
        timeline_x1 = self.width - 14
        timeline_y = self.height + 111
        timeline_width = timeline_x1 - timeline_x0
        cv2.rectangle(
            canvas,
            (timeline_x0, timeline_y),
            (timeline_x1, timeline_y + 14),
            (65, 65, 65),
            -1,
        )
        for timeline_segment in self.segments:
            x0 = timeline_x0 + int(
                timeline_segment.start_local / total_frames * timeline_width
            )
            x1 = timeline_x0 + int(
                timeline_segment.end_local / total_frames * timeline_width
            )
            cv2.rectangle(
                canvas,
                (x0, timeline_y),
                (max(x0 + 1, x1), timeline_y + 14),
                timeline_segment.labels.category.color_bgr,
                -1,
            )
            cv2.line(
                canvas,
                (x0, timeline_y - 3),
                (x0, timeline_y + 17),
                (245, 245, 245),
                1,
            )
        cursor_x = timeline_x0 + int(local_frame / total_frames * timeline_width)
        cv2.line(
            canvas,
            (cursor_x, timeline_y - 4),
            (cursor_x, timeline_y + 18),
            (255, 255, 255),
            2,
        )
        return canvas


def video_path_for_episode(
    *,
    root: Path,
    info: dict[str, Any],
    camera_key: str,
    episode_row: dict[str, Any],
    layout: str,
) -> Path:
    if layout == "v2.1":
        episode_index = int(episode_row["episode_index"])
        episode_chunk = episode_index // int(info["chunks_size"])
        return root / info["video_path"].format(
            video_key=camera_key,
            episode_chunk=episode_chunk,
            episode_index=episode_index,
        )
    prefix = f"videos/{camera_key}"
    return root / info["video_path"].format(
        video_key=camera_key,
        chunk_index=int(episode_row[f"{prefix}/chunk_index"]),
        file_index=int(episode_row[f"{prefix}/file_index"]),
    )


def data_path_for_v21_episode(
    *,
    root: Path,
    info: dict[str, Any],
    episode_index: int,
) -> Path:
    episode_chunk = episode_index // int(info["chunks_size"])
    return root / info["data_path"].format(
        episode_chunk=episode_chunk,
        episode_index=episode_index,
    )


def video_duration_s(path: Path) -> float:
    with av.open(str(path)) as container:
        if container.duration is not None:
            return float(container.duration) / av.time_base
        if not container.streams.video or container.streams.video[0].duration is None:
            raise ValueError(f"Cannot determine video duration for {path}")
        stream = container.streams.video[0]
        return float(stream.duration) * float(stream.time_base)


def video_frame_count(path: Path) -> int:
    with av.open(str(path)) as container:
        if not container.streams.video or container.streams.video[0].frames is None:
            raise ValueError(f"Cannot determine video frame count for {path}")
        return int(container.streams.video[0].frames)


def load_episode_rows(
    root: Path,
    info: dict[str, Any],
) -> tuple[str, list[dict[str, Any]]]:
    episode_dir = root / "meta" / "episodes"
    if episode_dir.is_dir():
        episode_paths = sorted(episode_dir.glob("**/*.parquet"))
        if not episode_paths:
            raise FileNotFoundError(f"No episode metadata under {episode_dir}")
        rows = read_parquet_tables(episode_paths).to_pylist()
        return "v3", sorted(rows, key=lambda row: int(row["episode_index"]))

    episodes_jsonl = root / "meta" / "episodes.jsonl"
    if episodes_jsonl.is_file():
        rows = [
            json.loads(line)
            for line in episodes_jsonl.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        version = str(info.get("codebase_version", ""))
        if version != "v2.1":
            raise ValueError(
                f"Unsupported LeRobot metadata layout: codebase_version={version!r}"
            )
        return version, sorted(rows, key=lambda row: int(row["episode_index"]))

    raise FileNotFoundError(
        f"Could not find LeRobot episodes metadata under {root / 'meta'}"
    )


def render_episode(
    *,
    video_path: Path,
    video_start_s: float,
    video_end_s: float,
    fps: float,
    episode: EpisodeLabels,
    segments: list[Segment],
    output_dir: Path,
    preview: bool,
    sequential_decode: bool,
) -> tuple[Path, dict[str, Any]]:
    expected_duration_s = episode.timestamp[-1] + 1 / fps
    metadata_duration_s = video_end_s - video_start_s
    frame_iter = decode_episode_frames(
        video_path,
        video_start_s=video_start_s,
        episode_timestamps=episode.timestamp,
        fps=fps,
        sequential=sequential_decode,
    )
    first_frame = next(frame_iter, None)
    if first_frame is None:
        raise RuntimeError(f"Episode {episode.episode_index} has no video frames")
    height, width = first_frame.shape[:2]
    renderer = VideoRenderer(width, height, fps, segments, episode.labels)

    output_path = output_dir / f"episode_{episode.episode_index:06d}_head_labels.mp4"
    temporary_path = output_dir / f".episode_{episode.episode_index:06d}.tmp.mp4"
    writer = cv2.VideoWriter(
        str(temporary_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height + PANEL_HEIGHT),
    )
    if not writer.isOpened():
        raise RuntimeError("OpenCV could not create the output MP4 writer")

    preview_enabled = preview
    succeeded = False
    try:
        rendered = renderer.render(first_frame, 0, len(episode.labels))
        writer.write(rendered)
        if preview_enabled:
            cv2.imshow(output_path.name, rendered)
        frames_written = 1
        for local_frame, source_frame in enumerate(frame_iter, start=1):
            rendered = renderer.render(source_frame, local_frame, len(episode.labels))
            writer.write(rendered)
            if preview_enabled:
                cv2.imshow(output_path.name, rendered)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    preview_enabled = False
                    cv2.destroyWindow(output_path.name)
            frames_written += 1
        if frames_written != len(episode.labels):
            raise RuntimeError(
                f"Episode {episode.episode_index}: wrote "
                f"{frames_written}/{len(episode.labels)} frames"
            )
        succeeded = True
    finally:
        writer.release()
        if preview:
            cv2.destroyAllWindows()
        if not succeeded and temporary_path.exists():
            temporary_path.unlink()

    if not temporary_path.is_file():
        raise RuntimeError(f"Video writer did not create {temporary_path}")
    os.replace(temporary_path, output_path)
    return output_path, {
        "video_path": str(video_path),
        "video_start_s": video_start_s,
        "video_frame_count": video_frame_count(video_path),
        "dataset_frame_count": len(episode.labels),
        "metadata_duration_s": metadata_duration_s,
        "dataset_duration_s": expected_duration_s,
        "duration_mismatch": bool(
            abs(metadata_duration_s - expected_duration_s) > 1.0 / fps
        ),
    }


def write_segments_csv(path: Path, segments: list[Segment]) -> None:
    fields = [
        "episode_index",
        "category",
        "category_key",
        "start_frame",
        "end_frame_inclusive",
        "end_frame_exclusive",
        "start_time_s",
        "end_time_s_exclusive",
        "frame_count",
        "is_intervention",
        "is_recoverypolicy",
        "recovery_attempt_id",
        "is_recovery_success",
        "collector_policy_id",
        "recovery_language_id",
        "issues",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for segment in segments:
            labels = segment.labels
            writer.writerow(
                {
                    "episode_index": segment.episode_index,
                    "category": labels.category.label_cn,
                    "category_key": labels.category.key,
                    "start_frame": segment.start_frame,
                    "end_frame_inclusive": segment.end_frame_exclusive - 1,
                    "end_frame_exclusive": segment.end_frame_exclusive,
                    "start_time_s": f"{segment.start_time_s:.6f}",
                    "end_time_s_exclusive": f"{segment.end_time_s:.6f}",
                    "frame_count": segment.frame_count,
                    "is_intervention": labels.is_intervention,
                    "is_recoverypolicy": labels.is_recoverypolicy,
                    "recovery_attempt_id": labels.attempt_id,
                    "is_recovery_success": labels.recovery_success,
                    "collector_policy_id": labels.collector_policy_id,
                    "recovery_language_id": labels.recovery_language_id,
                    "issues": " | ".join(segment.issues),
                }
            )


def segment_to_dict(segment: Segment) -> dict[str, Any]:
    labels = segment.labels
    return {
        "episode_index": segment.episode_index,
        "category": labels.category.label_cn,
        "category_key": labels.category.key,
        "start_frame": segment.start_frame,
        "end_frame_inclusive": segment.end_frame_exclusive - 1,
        "end_frame_exclusive": segment.end_frame_exclusive,
        "start_time_s": segment.start_time_s,
        "end_time_s_exclusive": segment.end_time_s,
        "frame_count": segment.frame_count,
        "is_intervention": labels.is_intervention,
        "is_recoverypolicy": labels.is_recoverypolicy,
        "recovery_attempt_id": labels.attempt_id,
        "is_recovery_success": labels.recovery_success,
        "collector_policy_id": labels.collector_policy_id,
        "recovery_language_id": labels.recovery_language_id,
        "issues": list(segment.issues),
    }


def print_segments(episode_index: int, segments: list[Segment]) -> None:
    print(f"[episode {episode_index:03d}]")
    for segment in segments:
        labels = segment.labels
        print(
            f"  [{segment.start_frame:4d}, {segment.end_frame_exclusive:4d})  "
            f"{labels.category.label_cn:<12}  "
            f"INT={labels.is_intervention:g} RECOVERY={labels.is_recoverypolicy:g} "
            f"SUCCESS={labels.recovery_success} ATTEMPT={labels.attempt_id} "
            f"collector={labels.collector_policy_id or '-'}"
        )
        for issue in segment.issues:
            print(f"    WARNING: {issue}")


def main() -> int:
    args = parse_args()
    root = args.dataset.expanduser().resolve()
    info_path = root / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"Missing dataset metadata: {info_path}")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    camera_key = args.camera_key
    feature = info.get("features", {}).get(camera_key)
    if not feature or feature.get("dtype") != "video":
        raise ValueError(f"Dataset does not contain video feature {camera_key!r}")
    fps = float(info["fps"])

    required_columns = [
        "index",
        "episode_index",
        "frame_index",
        "timestamp",
        INTERVENTION_FIELD,
        RECOVERY_FIELD,
    ]
    optional_columns = [
        ATTEMPT_FIELD,
        SUCCESS_FIELD,
        LANGUAGE_ID_FIELD,
        LANGUAGE_FIELD,
        COLLECTOR_FIELD,
        STATE_FIELD,
    ]
    layout, all_episode_rows = load_episode_rows(root, info)
    episode_rows = all_episode_rows
    requested_episodes = set(args.episode)
    if requested_episodes:
        episode_rows = [
            row for row in episode_rows if int(row["episode_index"]) in requested_episodes
        ]
        missing_episodes = requested_episodes - {
            int(row["episode_index"]) for row in episode_rows
        }
        if missing_episodes:
            raise ValueError(f"Requested episodes do not exist: {sorted(missing_episodes)}")

    if layout == "v3":
        data_paths = sorted((root / "data").glob("**/*.parquet"))
        if not data_paths:
            raise FileNotFoundError(f"No data parquet files under {root / 'data'}")
        data_schema = pq.read_schema(data_paths[0])
    else:
        if not episode_rows:
            raise ValueError("No episodes selected")
        first_data_path = data_path_for_v21_episode(
            root=root,
            info=info,
            episode_index=int(episode_rows[0]["episode_index"]),
        )
        if not first_data_path.is_file():
            raise FileNotFoundError(f"Missing episode data: {first_data_path}")
        data_schema = pq.read_schema(first_data_path)
        data_paths = []

    missing = sorted(set(required_columns) - set(data_schema.names))
    if missing:
        raise KeyError(f"Dataset is missing required label columns: {missing}")
    selected_columns = required_columns + [
        name for name in optional_columns if name in data_schema.names
    ]
    data_table = (
        read_parquet_tables(data_paths, selected_columns) if layout == "v3" else None
    )

    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir
        else root / "visualizations" / "head_label_segments"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    all_segments: list[Segment] = []
    episode_summaries: list[dict[str, Any]] = []
    rendered_videos: list[str] = []

    print(f"Dataset: {root}")
    print(
        f"Layout: {layout} | camera: {camera_key} | fps: {fps:g} | "
        f"episodes selected: {len(episode_rows)}"
    )
    print("Classification source: dataset labels only")

    for episode_row in episode_rows:
        episode_index = int(episode_row["episode_index"])
        if layout == "v3":
            episode = build_episode_labels(data_table, episode_row)
            prefix = f"videos/{camera_key}"
            video_start_s = float(episode_row[f"{prefix}/from_timestamp"])
            video_end_s = float(episode_row[f"{prefix}/to_timestamp"])
        else:
            data_path = data_path_for_v21_episode(
                root=root,
                info=info,
                episode_index=episode_index,
            )
            episode_data = pq.read_table(data_path, columns=selected_columns)
            episode = build_episode_labels_from_table(episode_data, episode_index)
            expected_length = int(episode_row["length"])
            if len(episode.labels) != expected_length:
                raise ValueError(
                    f"Episode {episode_index}: episode metadata length={expected_length}, "
                    f"but parquet contains {len(episode.labels)} frames"
                )
            video_start_s = 0.0
            video_end_s = None

        if video_end_s is None:
            video_path = video_path_for_episode(
                root=root,
                info=info,
                camera_key=camera_key,
                episode_row=episode_row,
                layout=layout,
            )
            video_end_s = video_duration_s(video_path)
        segments = build_segments(episode, fps)
        all_segments.extend(segments)
        print_segments(episode_index, segments)
        summary: dict[str, Any] = {
            "episode_index": episode_index,
            "tasks": episode_row.get("tasks", []),
            "episode_success": episode_row.get("episode_success"),
            "frame_count": len(episode.labels),
            "segments": [segment_to_dict(segment) for segment in segments],
            "category_frame_counts": {
                category.key: sum(
                    segment.frame_count
                    for segment in segments
                    if segment.labels.category.key == category.key
                )
                for category in CATEGORY_ORDER
            },
            "flagged_frame_count": sum(bool(label.issues) for label in episode.labels),
        }
        if not args.list_only:
            video_path = video_path_for_episode(
                root=root,
                info=info,
                camera_key=camera_key,
                episode_row=episode_row,
                layout=layout,
            )
            output_path, video_info = render_episode(
                video_path=video_path,
                video_start_s=video_start_s,
                video_end_s=video_end_s,
                fps=fps,
                episode=episode,
                segments=segments,
                output_dir=output_dir,
                preview=args.preview,
                sequential_decode=layout == "v2.1",
            )
            rendered_videos.append(str(output_path.relative_to(output_dir)))
            summary["output_video"] = str(output_path)
            summary.update(video_info)
            if video_info["duration_mismatch"]:
                alignment_source = (
                    "episode-video frame order"
                    if layout == "v2.1"
                    else "dataset row timestamps"
                )
                print(
                    "  WARNING: video metadata duration "
                    f"{video_info['metadata_duration_s']:.3f}s differs from dataset "
                    f"timestamp duration {video_info['dataset_duration_s']:.3f}s; "
                    f"frames were aligned by {alignment_source}"
                )
            extra_video_frames = (
                video_info["video_frame_count"] - video_info["dataset_frame_count"]
            )
            if extra_video_frames > 0:
                print(
                    f"  WARNING: video has {extra_video_frames} more frame(s) than "
                    "parquet labels; the first dataset_frame_count frames were annotated"
                )
        episode_summaries.append(summary)

    segments_csv = output_dir / "segments.csv"
    summary_json = output_dir / "summary.json"
    write_segments_csv(segments_csv, all_segments)

    category_frame_counts = {
        category.key: sum(
            segment.frame_count
            for segment in all_segments
            if segment.labels.category.key == category.key
        )
        for category in CATEGORY_ORDER
    }
    summary = {
        "dataset": str(root),
        "layout": layout,
        "camera_key": camera_key,
        "fps": fps,
        "classification_source": "dataset_labels_only",
        "notes": [
            "is_recoverypolicy=1 is rendered as grasp/recovery-policy execution.",
            "is_intervention=1 with is_recoverypolicy=0 is rendered as manual intervention.",
            "is_intervention=1 overlapping successful recovery remains grasp policy and is flagged.",
            "Recovery workflow/hold frames are not rendered as original-policy execution.",
            "LeRobot v2.1 per-episode videos are decoded in frame order and matched to rows 1:1.",
        ],
        "episodes": episode_summaries,
        "rendered_videos": rendered_videos,
        "segments": len(all_segments),
        "category_frame_counts": category_frame_counts,
        "flagged_segment_count": sum(bool(segment.issues) for segment in all_segments),
        "segments_csv": str(segments_csv),
    }
    summary_json.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Segments CSV: {segments_csv}")
    print(f"Summary JSON: {summary_json}")
    if rendered_videos:
        print(f"Annotated videos: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
