#!/usr/bin/env python
"""Render one annotated head-camera video per LeRobot episode.

The overlay separates:
- original-policy execution
- actual manual intervention
- successful recovery marked by post-processing as is_intervention=1
- successful recovery not marked as is_intervention=1
- recovery-policy failure / unlabeled outcome
- recovery analysis/hold periods
- invalid recovery fields

Usage:
    python scripts/visualize_recovery_episode_labels.py datas/eval_play

Outputs are written to:
    <dataset>/visualizations/head_recovery_labels/
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont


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
    "original": Category("original", "原始策略自主执行", "ORIGINAL", (52, 168, 83)),
    "success_intervention_masked": Category(
        "success_intervention_masked",
        "颜色2：恢复成功（is_intervention=1）",
        "2 SUCCESS+INTERV",
        (255, 152, 0),
    ),
    "success_not_intervention_masked": Category(
        "success_not_intervention_masked",
        "颜色3：恢复成功（is_intervention=0）",
        "3 SUCCESS CLEAN",
        (33, 150, 243),
    ),
    "recovery_failure": Category(
        "recovery_failure", "颜色4：恢复策略失败", "4 FAILURE", (244, 67, 54)
    ),
    "human": Category(
        "human", "颜色1：实际人工干预", "1 ACTUAL MANUAL", (156, 39, 176)
    ),
    "recovery_unlabeled": Category(
        "recovery_unlabeled", "恢复策略结果未标注", "RECOVERY_UNLABELED", (0, 188, 212)
    ),
    "hold": Category("hold", "恢复流程保持/分析", "RECOVERY_HOLD", (95, 99, 104)),
    "invalid": Category("invalid", "恢复字段非法", "INVALID", (216, 27, 96)),
}

CATEGORY_ORDER = [
    CATEGORIES["human"],
    CATEGORIES["success_intervention_masked"],
    CATEGORIES["success_not_intervention_masked"],
    CATEGORIES["recovery_failure"],
    CATEGORIES["original"],
    CATEGORIES["recovery_unlabeled"],
    CATEGORIES["hold"],
    CATEGORIES["invalid"],
]
PANEL_HEIGHT = 160
VIDEO_COLUMNS = (
    "episode_index",
    "frame_index",
    "timestamp",
    "complementary_info.is_intervention",
    "complementary_info.is_recoverypolicy",
    "complementary_info.recovery_attempt_id",
    "complementary_info.is_recovery_success",
    "complementary_info.recovery_language_id",
    "complementary_info.collector_policy_id",
    "complementary_info.state",
)


@dataclass
class EpisodeData:
    episode_index: int
    frame_index: np.ndarray
    timestamp: np.ndarray
    is_intervention: np.ndarray
    is_recoverypolicy: np.ndarray
    attempt_id: np.ndarray
    recovery_success: np.ndarray
    recovery_language_id: list[str]
    collector_policy_id: list[str]
    state: np.ndarray


@dataclass
class Segment:
    episode_index: int
    start_local_frame: int
    end_local_frame: int
    start_frame_index: int
    end_frame_index: int
    start_time_s: float
    end_time_s: float
    category: Category
    is_intervention: float
    is_recoverypolicy: float
    attempt_id: int
    recovery_success: int
    collector_policy_id: str
    recovery_language_id: str
    issues: str

    @property
    def duration_s(self) -> float:
        return self.end_time_s - self.start_time_s


@dataclass
class AttemptSummary:
    episode_index: int
    attempt_id: int
    start_frame: int
    end_frame_exclusive: int
    recovery_action_frames: int
    intervention_frames: int
    success_intervention_frames: int
    success_clean_frames: int
    failure_frames: int
    unlabeled_frames: int
    success_values: str
    language_ids: str
    collector_policy_ids: str
    verdict: str
    issues: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create one annotated head-camera video per LeRobot episode."
    )
    parser.add_argument("dataset", type=Path, help="LeRobot dataset root directory")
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


def array_from_column(table: pa.Table, name: str, *, default: float | int = 0) -> np.ndarray:
    if name not in table.column_names:
        return np.full(table.num_rows, default)
    values = table[name].to_pylist()
    return np.asarray([default if value is None else value for value in values])


def strings_from_column(table: pa.Table, name: str) -> list[str]:
    if name not in table.column_names:
        return [""] * table.num_rows
    return ["" if value is None else str(value) for value in table[name].to_pylist()]


def find_head_video_feature(info: dict[str, Any]) -> str:
    features = info.get("features", {})
    preferred = "observation.images.head"
    if features.get(preferred, {}).get("dtype") == "video":
        return preferred
    for key, feature in features.items():
        if key.startswith("observation.images.") and feature.get("dtype") == "video":
            return key
    raise ValueError("Dataset does not contain a video observation camera.")


def classify_frame(
    intervention_value: float,
    recovery_value: float,
    success_value: int,
    attempt_id: int,
    language_id: str,
    collector_policy_id: str,
    state_value: float,
) -> tuple[Category, str]:
    issues: list[str] = []
    intervention_valid = np.isfinite(intervention_value)
    recovery_valid = np.isfinite(recovery_value)
    intervention = intervention_valid and intervention_value >= 0.5
    recovery = recovery_valid and recovery_value >= 0.5

    if intervention_valid and intervention_value not in (0.0, 1.0):
        issues.append(f"is_intervention={intervention_value:g} is not 0 or 1")
    if recovery_valid and recovery_value not in (0.0, 1.0):
        issues.append(f"is_recoverypolicy={recovery_value:g} is not 0 or 1")
    if not intervention_valid or not recovery_valid:
        return CATEGORIES["invalid"], "; ".join(issues)
    if recovery:
        if attempt_id <= 0:
            issues.append("is_recoverypolicy=1 but recovery_attempt_id is 0")
        if success_value == 1:
            category = (
                CATEGORIES["success_intervention_masked"]
                if intervention
                else CATEGORIES["success_not_intervention_masked"]
            )
        elif success_value == 0:
            if intervention:
                issues.append(
                    "failed recovery action is also marked is_intervention=1"
                )
            category = CATEGORIES["recovery_failure"]
        elif success_value == -1:
            if intervention:
                issues.append(
                    "unlabeled recovery action is also marked is_intervention=1"
                )
            category = CATEGORIES["recovery_unlabeled"]
        else:
            issues.append(f"invalid is_recovery_success={success_value}")
            return CATEGORIES["invalid"], "; ".join(issues)
        return category, "; ".join(issues)

    if intervention or collector_policy_id == "human":
        return CATEGORIES["human"], "; ".join(issues)
    if success_value != -1:
        issues.append(
            f"is_recovery_success={success_value} outside a recovery-policy action frame"
        )
    recovery_activity = attempt_id > 0 or bool(language_id) or state_value > 0.5
    if recovery_activity:
        return CATEGORIES["hold"], "; ".join(issues)
    return CATEGORIES["original"], "; ".join(issues)


def build_episode_data(
    table: pa.Table, episode_row: dict[str, Any]
) -> EpisodeData:
    start = int(episode_row["dataset_from_index"])
    end = int(episode_row["dataset_to_index"])
    if start < 0 or end > table.num_rows or end <= start:
        raise ValueError(
            f"Invalid data range [{start}, {end}) for table with {table.num_rows} rows."
        )
    episode_index = int(episode_row["episode_index"])
    episode_indices = array_from_column(table, "episode_index", default=-1)[start:end]
    if not np.all(episode_indices == episode_index):
        raise ValueError(
            f"Data rows for episode {episode_index} do not all have matching episode_index."
        )

    return EpisodeData(
        episode_index=episode_index,
        frame_index=array_from_column(table, "frame_index")[start:end].astype(np.int64),
        timestamp=array_from_column(table, "timestamp")[start:end].astype(np.float64),
        is_intervention=array_from_column(
            table, "complementary_info.is_intervention", default=np.nan
        )[start:end].astype(np.float64),
        is_recoverypolicy=array_from_column(
            table, "complementary_info.is_recoverypolicy", default=np.nan
        )[start:end].astype(np.float64),
        attempt_id=array_from_column(
            table, "complementary_info.recovery_attempt_id"
        )[start:end].astype(np.int64),
        recovery_success=array_from_column(
            table, "complementary_info.is_recovery_success", default=-1
        )[start:end].astype(np.int64),
        recovery_language_id=strings_from_column(
            table, "complementary_info.recovery_language_id"
        )[start:end],
        collector_policy_id=strings_from_column(
            table, "complementary_info.collector_policy_id"
        )[start:end],
        state=array_from_column(table, "complementary_info.state", default=0)[
            start:end
        ].astype(np.float64),
    )


def build_segments(episode: EpisodeData, fps: float) -> list[Segment]:
    categories: list[Category] = []
    issues_by_frame: list[str] = []
    keys: list[tuple[Any, ...]] = []

    for index in range(len(episode.frame_index)):
        category, issues = classify_frame(
            float(episode.is_intervention[index]),
            float(episode.is_recoverypolicy[index]),
            int(episode.recovery_success[index]),
            int(episode.attempt_id[index]),
            episode.recovery_language_id[index],
            episode.collector_policy_id[index],
            float(episode.state[index]),
        )
        categories.append(category)
        issues_by_frame.append(issues)
        keys.append(
            (
                category.key,
                int(episode.attempt_id[index]),
                int(episode.recovery_success[index]),
                episode.collector_policy_id[index],
                episode.recovery_language_id[index],
            )
        )

    if not keys:
        return []

    segments: list[Segment] = []
    segment_start = 0
    for local_end in range(1, len(keys) + 1):
        if local_end < len(keys) and keys[local_end] == keys[segment_start]:
            continue
        frame_positions = range(segment_start, local_end)
        segment_issues = sorted(
            {issues_by_frame[pos] for pos in frame_positions if issues_by_frame[pos]}
        )
        start_frame_index = int(episode.frame_index[segment_start])
        end_frame_index = int(episode.frame_index[local_end - 1]) + 1
        segments.append(
            Segment(
                episode_index=episode.episode_index,
                start_local_frame=segment_start,
                end_local_frame=local_end,
                start_frame_index=start_frame_index,
                end_frame_index=end_frame_index,
                start_time_s=start_frame_index / fps,
                end_time_s=end_frame_index / fps,
                category=categories[segment_start],
                is_intervention=float(episode.is_intervention[segment_start]),
                is_recoverypolicy=float(episode.is_recoverypolicy[segment_start]),
                attempt_id=int(episode.attempt_id[segment_start]),
                recovery_success=int(episode.recovery_success[segment_start]),
                collector_policy_id=episode.collector_policy_id[segment_start],
                recovery_language_id=episode.recovery_language_id[segment_start],
                issues=" | ".join(segment_issues),
            )
        )
        segment_start = local_end
    return segments


def build_attempt_summaries(episode: EpisodeData) -> list[AttemptSummary]:
    summaries: list[AttemptSummary] = []
    attempt_ids = sorted(int(value) for value in np.unique(episode.attempt_id) if value > 0)
    for attempt_id in attempt_ids:
        positions = np.flatnonzero(episode.attempt_id == attempt_id)
        if not len(positions):
            continue
        recovery_action = episode.is_recoverypolicy[positions] >= 0.5
        intervention = episode.is_intervention[positions] >= 0.5
        success = episode.recovery_success[positions]
        success_values = sorted({int(value) for value in success[recovery_action]})
        success_intervention = recovery_action & intervention & (success == 1)
        success_clean = recovery_action & ~intervention & (success == 1)
        failure = recovery_action & (success == 0)
        unlabeled = recovery_action & (success == -1)
        languages = sorted(
            {
                value
                for value in (episode.recovery_language_id[pos] for pos in positions)
                if value
            }
        )
        collectors = sorted(
            {
                value
                for value in (episode.collector_policy_id[pos] for pos in positions)
                if value
            }
        )
        issues: list[str] = []
        if not recovery_action.any():
            issues.append("attempt has no is_recoverypolicy=1 action frame")
        if len(success_values) > 1:
            issues.append(f"attempt has multiple is_recovery_success values: {success_values}")
        if recovery_action.any() and success_values not in ([0], [1], [-1]):
            issues.append(f"invalid recovery outcome values: {success_values}")
        if failure.any() and intervention.any():
            issues.append("failed recovery action contains is_intervention=1 frames")
        if unlabeled.any() and intervention.any():
            issues.append("unlabeled recovery action contains is_intervention=1 frames")

        if not recovery_action.any():
            verdict = "NO_RECOVERY_ACTION"
        elif success_values == [1]:
            if success_intervention.all():
                verdict = "SUCCESS_INTERVENTION_MASKED"
            elif success_clean.all():
                verdict = "SUCCESS_CLEAN"
            else:
                verdict = "SUCCESS_MIXED_INTERVENTION_MASK"
        elif success_values == [0]:
            verdict = "FAILURE"
        elif success_values == [-1]:
            verdict = "UNLABELED"
        else:
            verdict = "INCONSISTENT"

        start_frame = int(episode.frame_index[positions[0]])
        end_frame = int(episode.frame_index[positions[-1]]) + 1
        summaries.append(
            AttemptSummary(
                episode_index=episode.episode_index,
                attempt_id=attempt_id,
                start_frame=start_frame,
                end_frame_exclusive=end_frame,
                recovery_action_frames=int(recovery_action.sum()),
                intervention_frames=int(intervention.sum()),
                success_intervention_frames=int(success_intervention.sum()),
                success_clean_frames=int(success_clean.sum()),
                failure_frames=int(failure.sum()),
                unlabeled_frames=int(unlabeled.sum()),
                success_values=",".join(str(value) for value in success_values) or "-",
                language_ids=",".join(languages) or "-",
                collector_policy_ids=",".join(collectors) or "-",
                verdict=verdict,
                issues=" | ".join(issues),
            )
        )
    return summaries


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
    def __init__(self, width: int, height: int, fps: float, segments: list[Segment]):
        self.width = width
        self.height = height
        self.fps = fps
        self.segments = segments
        self.segment_index_by_frame: list[int] = []
        for segment_index, segment in enumerate(segments):
            self.segment_index_by_frame.extend(
                [segment_index] * (segment.end_local_frame - segment.start_local_frame)
            )
        self.panel = self._make_panel()
        self.badge_font = resolve_font(21, bold=True)
        self.small_font = resolve_font(13)
        self.badge_cache: dict[str, np.ndarray] = {}

    def _make_panel(self) -> np.ndarray:
        panel = np.full((PANEL_HEIGHT, self.width, 3), 32, dtype=np.uint8)
        cv2.line(panel, (0, 0), (self.width, 0), (90, 90, 90), 1)
        for row, row_categories in enumerate(
            (CATEGORY_ORDER[:4], CATEGORY_ORDER[4:]),
        ):
            x = 14
            y = 112 + row * 24
            for category in row_categories:
                cv2.rectangle(
                    panel, (x, y - 10), (x + 11, y + 1), category.color_bgr, -1
                )
                cv2.putText(
                    panel,
                    category.label_short,
                    (x + 17, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    (225, 225, 225),
                    1,
                    cv2.LINE_AA,
                )
                x += max(154, cv2.getTextSize(
                    category.label_short,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    1,
                )[0][0] + 30)
        return panel

    def _category_badge(self, segment: Segment) -> np.ndarray:
        text = segment.category.label_cn
        if segment.attempt_id > 0:
            text += f"  attempt={segment.attempt_id}"
        cached = self.badge_cache.get(text)
        if cached is not None:
            return cached

        image = Image.new("RGBA", (1, 1), (0, 0, 0, 0))
        draw = ImageDraw.Draw(image)
        bbox = draw.textbbox((0, 0), text, font=self.badge_font)
        badge_width = bbox[2] - bbox[0] + 24
        badge_height = bbox[3] - bbox[1] + 16
        image = Image.new(
            "RGBA", (badge_width, badge_height), (*segment.category.color_rgb, 218)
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
        scale: float = 0.45,
        color: tuple[int, int, int] = (245, 245, 245),
        thickness: int = 1,
    ) -> None:
        cv2.putText(
            image,
            text,
            origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (0, 0, 0),
            thickness + 1,
            cv2.LINE_AA,
        )
        cv2.putText(
            image,
            text,
            origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            color,
            thickness,
            cv2.LINE_AA,
        )

    def render(
        self,
        frame_bgr: np.ndarray,
        local_frame: int,
        total_frames: int,
    ) -> np.ndarray:
        segment = self.segments[self.segment_index_by_frame[local_frame]]
        canvas = np.vstack([frame_bgr, self.panel.copy()])
        self._paste_badge(canvas, self._category_badge(segment))

        details = (
            f"RECOVERY={int(segment.is_recoverypolicy == 1)} "
            f"INTERVENTION={int(segment.is_intervention == 1)} "
            f"SUCCESS={segment.recovery_success} ATTEMPT={segment.attempt_id}"
        )
        language = segment.recovery_language_id or "-"
        self._text_with_shadow(canvas, details, (12, 63), scale=0.42)
        self._text_with_shadow(
            canvas,
            f"LANG={language}",
            (12, 82),
            scale=0.40,
            color=(210, 230, 255),
        )

        timeline_x0 = 14
        timeline_x1 = self.width - 14
        timeline_y = self.height + 48
        timeline_width = timeline_x1 - timeline_x0
        cv2.rectangle(
            canvas,
            (timeline_x0, timeline_y),
            (timeline_x1, timeline_y + 17),
            (65, 65, 65),
            -1,
        )
        for timeline_segment in self.segments:
            x0 = timeline_x0 + int(
                timeline_segment.start_local_frame / total_frames * timeline_width
            )
            x1 = timeline_x0 + int(
                timeline_segment.end_local_frame / total_frames * timeline_width
            )
            cv2.rectangle(
                canvas,
                (x0, timeline_y),
                (max(x0 + 1, x1), timeline_y + 17),
                timeline_segment.category.color_bgr,
                -1,
            )
        cursor_x = timeline_x0 + int(local_frame / total_frames * timeline_width)
        cv2.line(
            canvas,
            (cursor_x, timeline_y - 3),
            (cursor_x, timeline_y + 20),
            (255, 255, 255),
            2,
        )
        time_text = (
            f"episode={segment.episode_index:03d}  "
            f"frame={local_frame}/{total_frames - 1}  "
            f"t={local_frame / self.fps:6.2f}s"
        )
        self._text_with_shadow(canvas, time_text, (12, self.height + 38), scale=0.43)
        return canvas


def decode_episode_frames(
    video_path: Path,
    *,
    start_time_s: float,
    fps: float,
    expected_frames: int,
):
    with av.open(str(video_path)) as container:
        if not container.streams.video:
            raise ValueError(f"No video stream in {video_path}")
        stream = container.streams.video[0]
        if start_time_s > 0:
            time_base = float(stream.time_base)
            container.seek(
                int(start_time_s / time_base),
                stream=stream,
                backward=True,
            )
        tolerance_s = 0.5 / fps
        emitted = 0
        for frame in container.decode(stream):
            frame_time = frame.time
            if frame_time is None:
                continue
            if frame_time + tolerance_s < start_time_s:
                continue
            rgb = frame.to_ndarray(format="rgb24")
            yield cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            emitted += 1
            if emitted >= expected_frames:
                return
        if emitted != expected_frames:
            raise RuntimeError(
                f"Decoded {emitted}/{expected_frames} frames from {video_path} "
                f"starting at {start_time_s:.6f}s"
            )


def write_episode_video(
    *,
    root: Path,
    info: dict[str, Any],
    camera_key: str,
    episode_row: dict[str, Any],
    episode: EpisodeData,
    segments: list[Segment],
    output_dir: Path,
) -> Path:
    episode_index = int(episode_row["episode_index"])
    fps = float(info["fps"])
    prefix = f"videos/{camera_key}"
    video_template = info["video_path"]
    video_path = root / video_template.format(
        video_key=camera_key,
        chunk_index=int(episode_row[f"{prefix}/chunk_index"]),
        file_index=int(episode_row[f"{prefix}/file_index"]),
    )
    episode_start = float(episode_row[f"{prefix}/from_timestamp"])
    expected_frames = int(episode_row["length"])

    frame_iter = decode_episode_frames(
        video_path,
        start_time_s=episode_start,
        fps=fps,
        expected_frames=expected_frames,
    )
    first_frame = next(frame_iter, None)
    if first_frame is None:
        raise RuntimeError(f"No frames decoded for episode {episode_index}.")
    height, width = first_frame.shape[:2]
    renderer = VideoRenderer(width, height, fps, segments)

    output_path = output_dir / f"episode_{episode_index:06d}_head_labels.mp4"
    temporary_path = output_dir / f".episode_{episode_index:06d}.tmp.mp4"
    writer = cv2.VideoWriter(
        str(temporary_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height + PANEL_HEIGHT),
    )
    if not writer.isOpened():
        raise RuntimeError("OpenCV could not create the output MP4 writer.")
    succeeded = False
    try:
        writer.write(renderer.render(first_frame, 0, expected_frames))
        frames_written = 1
        for local_frame, frame in enumerate(frame_iter, start=1):
            writer.write(renderer.render(frame, local_frame, expected_frames))
            frames_written += 1
        if frames_written != expected_frames:
            raise RuntimeError(
                f"Episode {episode_index}: wrote {frames_written}/{expected_frames} frames."
            )
        succeeded = True
    finally:
        writer.release()
        if not succeeded and temporary_path.exists():
            temporary_path.unlink()
    if not temporary_path.is_file():
        raise RuntimeError(f"Video writer did not create {temporary_path}")
    os.replace(temporary_path, output_path)
    return output_path


def write_segments_csv(path: Path, segments: list[Segment]) -> None:
    fields = [
        "episode_index",
        "start_frame",
        "end_frame_exclusive",
        "start_time_s",
        "end_time_s",
        "duration_s",
        "category",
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
            writer.writerow(
                {
                    "episode_index": segment.episode_index,
                    "start_frame": segment.start_frame_index,
                    "end_frame_exclusive": segment.end_frame_index,
                    "start_time_s": f"{segment.start_time_s:.6f}",
                    "end_time_s": f"{segment.end_time_s:.6f}",
                    "duration_s": f"{segment.duration_s:.6f}",
                    "category": segment.category.label_cn,
                    "is_intervention": segment.is_intervention,
                    "is_recoverypolicy": segment.is_recoverypolicy,
                    "recovery_attempt_id": segment.attempt_id,
                    "is_recovery_success": segment.recovery_success,
                    "collector_policy_id": segment.collector_policy_id,
                    "recovery_language_id": segment.recovery_language_id,
                    "issues": segment.issues,
                }
            )


def write_attempt_summary_csv(path: Path, attempts: list[AttemptSummary]) -> None:
    fields = [
        "episode_index",
        "recovery_attempt_id",
        "start_frame",
        "end_frame_exclusive",
        "recovery_action_frames",
        "intervention_frames",
        "success_intervention_frames",
        "success_clean_frames",
        "failure_frames",
        "unlabeled_frames",
        "is_recovery_success_values",
        "recovery_language_id",
        "collector_policy_id",
        "verdict",
        "issues",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for attempt in attempts:
            writer.writerow(
                {
                    "episode_index": attempt.episode_index,
                    "recovery_attempt_id": attempt.attempt_id,
                    "start_frame": attempt.start_frame,
                    "end_frame_exclusive": attempt.end_frame_exclusive,
                    "recovery_action_frames": attempt.recovery_action_frames,
                    "intervention_frames": attempt.intervention_frames,
                    "success_intervention_frames": attempt.success_intervention_frames,
                    "success_clean_frames": attempt.success_clean_frames,
                    "failure_frames": attempt.failure_frames,
                    "unlabeled_frames": attempt.unlabeled_frames,
                    "is_recovery_success_values": attempt.success_values,
                    "recovery_language_id": attempt.language_ids,
                    "collector_policy_id": attempt.collector_policy_ids,
                    "verdict": attempt.verdict,
                    "issues": attempt.issues,
                }
            )


def main() -> int:
    args = parse_args()
    root = args.dataset.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")
    info_path = root / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"Missing dataset metadata: {info_path}")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    fps = float(info["fps"])
    camera_key = find_head_video_feature(info)

    episode_tables = [
        pq.read_table(path)
        for path in sorted((root / "meta" / "episodes").glob("**/*.parquet"))
    ]
    if not episode_tables:
        raise FileNotFoundError(f"No episode metadata found under {root / 'meta/episodes'}")
    episodes_table = pa.concat_tables(episode_tables, promote_options="default")
    episode_rows = sorted(
        episodes_table.to_pylist(), key=lambda row: int(row["episode_index"])
    )

    data_paths = sorted((root / "data").glob("**/*.parquet"))
    if not data_paths:
        raise FileNotFoundError(f"No data parquet files found under {root / 'data'}")
    available_columns = set(pq.read_schema(data_paths[0]).names)
    selected_columns = ["index"] + [
        name for name in VIDEO_COLUMNS if name in available_columns
    ]
    data_table = read_parquet_tables(data_paths, columns=selected_columns)

    output_dir = root / "visualizations" / "head_recovery_labels"
    output_dir.mkdir(parents=True, exist_ok=True)
    all_segments: list[Segment] = []
    all_attempts: list[AttemptSummary] = []
    rendered_videos: list[str] = []
    errors: list[dict[str, str]] = []
    category_frames = {category.key: 0 for category in CATEGORY_ORDER}

    print(f"Dataset: {root}")
    print(f"Camera: {camera_key} | episodes: {len(episode_rows)} | fps: {fps:g}")
    print(f"Output: {output_dir}")

    for episode_row in episode_rows:
        episode_index = int(episode_row["episode_index"])
        print(f"[episode {episode_index:03d}] loading labels and rendering...")
        try:
            episode = build_episode_data(data_table, episode_row)
            segments = build_segments(episode, fps)
            if not segments:
                raise RuntimeError("Episode has no frames.")
            all_segments.extend(segments)
            all_attempts.extend(build_attempt_summaries(episode))
            for segment in segments:
                category_frames[segment.category.key] += (
                    segment.end_local_frame - segment.start_local_frame
                )
            output_path = write_episode_video(
                root=root,
                info=info,
                camera_key=camera_key,
                episode_row=episode_row,
                episode=episode,
                segments=segments,
                output_dir=output_dir,
            )
            rendered_videos.append(output_path.name)
            issue_segments = [segment for segment in segments if segment.issues]
            print(
                f"[episode {episode_index:03d}] saved {output_path.name} "
                f"({len(episode.frame_index)} frames, {len(segments)} segments, "
                f"{len(issue_segments)} flagged segments)"
            )
        except Exception as exc:
            message = f"Episode {episode_index}: {exc}"
            print(f"ERROR: {message}")
            errors.append({"episode_index": str(episode_index), "error": str(exc)})

    csv_path = output_dir / "segments.csv"
    attempts_csv_path = output_dir / "recovery_attempts.csv"
    summary_path = output_dir / "summary.json"
    write_segments_csv(csv_path, all_segments)
    write_attempt_summary_csv(attempts_csv_path, all_attempts)
    summary = {
        "dataset": str(root),
        "camera_key": camera_key,
        "fps": fps,
        "episodes_total": len(episode_rows),
        "episodes_rendered": len(rendered_videos),
        "videos": rendered_videos,
        "segments": len(all_segments),
        "recovery_attempts": len(all_attempts),
        "success_intervention_masked_attempts": sum(
            attempt.verdict == "SUCCESS_INTERVENTION_MASKED" for attempt in all_attempts
        ),
        "clean_success_attempts": sum(
            attempt.verdict == "SUCCESS_CLEAN" for attempt in all_attempts
        ),
        "failure_attempts": sum(
            attempt.verdict == "FAILURE" for attempt in all_attempts
        ),
        "unlabeled_attempts": sum(
            attempt.verdict == "UNLABELED" for attempt in all_attempts
        ),
        "category_frame_counts": category_frames,
        "flagged_segments": sum(bool(segment.issues) for segment in all_segments),
        "errors": errors,
    }
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Segments CSV: {csv_path}")
    print(f"Recovery attempts CSV: {attempts_csv_path}")
    print(f"Summary JSON: {summary_path}")
    if errors:
        print(f"Completed with {len(errors)} episode error(s).")
        return 1
    print("All episodes rendered successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
