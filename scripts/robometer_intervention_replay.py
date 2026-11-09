#!/usr/bin/env python3
"""Replay head videos as an online stream and record Robometer intervention advice."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Iterator

import cv2

from lerobot.scripts.robometer_intervention_detector import (
    RobometerInterventionConfig,
    RobometerInterventionDetector,
)

LOGGER = logging.getLogger("robometer-replay")


def _find_videos(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"Video path does not exist: {path}")
    videos = sorted(path.rglob("*.mp4"))
    if not videos:
        raise FileNotFoundError(f"No .mp4 files found under {path}")
    return videos


def _iter_sampled_frames(
    video_path: Path,
    sample_interval_s: float,
    realtime_speed: float,
) -> Iterator[tuple[float, object]]:
    """Yield only sampled frames; the full video is never materialized in memory."""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not fps > 0:
            fps = 30.0
        next_target = 0.0
        frame_index = 0
        sample_index = 0
        while True:
            target_frame = round(next_target * fps)
            while frame_index < target_frame:
                if not capture.grab():
                    return
                frame_index += 1
            ok, frame = capture.read()
            if not ok:
                return
            frame_index += 1
            video_time_s = target_frame / fps
            yield video_time_s, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            sample_index += 1
            next_target = sample_index * sample_interval_s
            time.sleep(sample_interval_s / realtime_speed)
    finally:
        capture.release()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Stream head RGB frames from videos into the Evo-RL Robometer detector "
            "and record intervention events as JSONL/CSV."
        )
    )
    parser.add_argument("--video", required=True, help="Video file or directory")
    parser.add_argument("--task", default=None, help="Single-task instruction")
    parser.add_argument(
        "--stage",
        action="append",
        default=[],
        help="Ordered multi-stage instruction; repeat for each stage",
    )
    parser.add_argument("--output-dir", default="outputs/robometer_intervention_replay")
    parser.add_argument("--realtime-speed", type=float, default=1.0)
    parser.add_argument(
        "--robometer.server_url",
        "--server-url",
        dest="server_url",
        default="http://127.0.0.1:8000",
    )
    parser.add_argument(
        "--robometer.camera_key",
        "--camera-key",
        dest="camera_key",
        default="head",
    )
    parser.add_argument("--robometer.sample_interval_s", type=float, default=1.0)
    parser.add_argument("--robometer.window_size", type=int, default=8)
    parser.add_argument("--robometer.stage_success_threshold", type=float, default=0.6)
    parser.add_argument("--robometer.stage_success_confirm_samples", type=int, default=2)
    parser.add_argument("--robometer.stage_success_confirm_s", type=float, default=1.0)
    parser.add_argument("--robometer.startup_grace_s", type=float, default=5.0)
    parser.add_argument("--robometer.stall_window_s", type=float, default=10.0)
    parser.add_argument("--robometer.stall_confirm_s", type=float, default=5.0)
    parser.add_argument("--robometer.stall_min_samples", type=int, default=5)
    parser.add_argument("--robometer.stall_min_progress", type=float, default=0.05)
    parser.add_argument("--robometer.regression_window_s", type=float, default=4.0)
    parser.add_argument("--robometer.regression_delta", type=float, default=0.15)
    parser.add_argument("--robometer.stage_timeout_s", type=float, default=60.0)
    parser.add_argument("--robometer.max_result_age_s", type=float, default=5.0)
    parser.add_argument("--robometer.request_timeout_s", type=float, default=30.0)
    parser.add_argument("--robometer.alert_cooldown_s", type=float, default=10.0)
    parser.add_argument("--flush_timeout_s", type=float, default=30.0)
    parser.add_argument("--log-level", default="INFO")
    return parser


def _arg(args, name: str):
    return getattr(args, f"robometer.{name}")


def _make_config(args) -> RobometerInterventionConfig:
    return RobometerInterventionConfig(
        enable=True,
        server_url=args.server_url,
        camera_key=args.camera_key,
        task=args.task,
        stages=list(args.stage),
        sample_interval_s=_arg(args, "sample_interval_s"),
        window_size=_arg(args, "window_size"),
        stage_success_threshold=_arg(args, "stage_success_threshold"),
        stage_success_confirm_samples=_arg(args, "stage_success_confirm_samples"),
        stage_success_confirm_s=_arg(args, "stage_success_confirm_s"),
        stage_timeout_s=_arg(args, "stage_timeout_s"),
        startup_grace_s=_arg(args, "startup_grace_s"),
        stall_window_s=_arg(args, "stall_window_s"),
        stall_confirm_s=_arg(args, "stall_confirm_s"),
        stall_min_samples=_arg(args, "stall_min_samples"),
        stall_min_progress=_arg(args, "stall_min_progress"),
        regression_window_s=_arg(args, "regression_window_s"),
        regression_delta=_arg(args, "regression_delta"),
        max_result_age_s=_arg(args, "max_result_age_s"),
        request_timeout_s=_arg(args, "request_timeout_s"),
        alert_cooldown_s=_arg(args, "alert_cooldown_s"),
    )


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    if args.realtime_speed <= 0:
        parser.error("--realtime-speed must be positive")
    if not args.stage and not args.task:
        parser.error("Provide --task for a single-stage analysis or one or more --stage values")

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    videos = _find_videos(Path(args.video))
    run_dir = Path(args.output_dir) / datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=False)
    events_path = run_dir / "events.jsonl"
    summaries: list[dict] = []
    current = {"episode": None, "start_mono": None, "duration": 0.0, "events": []}

    def on_event(event: dict) -> None:
        elapsed = 0.0
        if current["start_mono"] is not None:
            elapsed = max(
                event.get("timestamp", current["start_mono"]) - current["start_mono"],
                0.0,
            )
        payload = {
            "episode": current["episode"],
            "sim_time_s": min(elapsed * args.realtime_speed, current["duration"]),
            **event,
        }
        current["events"].append(payload)
        with events_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, default=_json_default) + "\n")

    detector = RobometerInterventionDetector(
        _make_config(args),
        task=args.task or (args.stage[0] if args.stage else ""),
        event_callback=on_event,
    )
    detector.start()
    try:
        for video_path in videos:
            LOGGER.info("Replaying %s", video_path)
            current = {
                "episode": video_path.stem,
                "start_mono": time.monotonic(),
                "duration": 0.0,
                "events": [],
            }
            detector.begin_episode()
            last_frame = None
            for video_time_s, frame in _iter_sampled_frames(
                video_path,
                sample_interval_s=_arg(args, "sample_interval_s"),
                realtime_speed=args.realtime_speed,
            ):
                current["duration"] = max(current["duration"], video_time_s)
                last_frame = frame
                detector.update(
                    {"head": frame},
                    policy_active=True,
                    now=time.monotonic(),
                )
            if last_frame is not None:
                if not detector.flush(args.flush_timeout_s):
                    LOGGER.warning("Robometer did not drain all inference before episode end")
            detector.end_episode()

            summary_events = [
                event for event in current["events"] if event["event"] == "episode_summary"
            ]
            summary_event = summary_events[-1] if summary_events else {}
            interventions = [
                event for event in current["events"] if event["event"] == "intervention"
            ]
            predicted_success = bool(summary_event.get("predicted_success", False))
            needs_intervention = bool(interventions) or not predicted_success
            first_intervention = min(
                (event["sim_time_s"] for event in interventions),
                default=current["duration"] if needs_intervention else None,
            )
            first_intervention_kind = (
                min(
                    interventions,
                    key=lambda event: event["sim_time_s"],
                )["kind"]
                if interventions
                else ("episode_incomplete" if needs_intervention else None)
            )
            summary = {
                "episode": video_path.stem,
                "video": str(video_path),
                "task": args.task,
                "stages": args.stage or ([args.task] if args.task else []),
                "predicted_success": predicted_success,
                "needs_intervention": needs_intervention,
                "first_intervention_time_s": first_intervention,
                "first_intervention_kind": first_intervention_kind,
                "intervention_count": len(interventions),
                "intervention_kinds": sorted({event["kind"] for event in interventions}),
                "stage_status": summary_event.get("stages", []),
                "duration_s": current["duration"],
            }
            summaries.append(summary)
            with (run_dir / f"{video_path.stem}_summary.json").open("w", encoding="utf-8") as handle:
                json.dump(summary, handle, indent=2)
    finally:
        detector.close()

    with (run_dir / "episode_summary.jsonl").open("w", encoding="utf-8") as handle:
        for summary in summaries:
            handle.write(json.dumps(summary) + "\n")
    with (run_dir / "episode_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "episode",
            "predicted_success",
            "needs_intervention",
            "first_intervention_time_s",
            "first_intervention_kind",
            "intervention_count",
            "intervention_kinds",
            "stage_status",
            "duration_s",
            "video",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for summary in summaries:
            row = {key: summary.get(key) for key in fieldnames}
            row["intervention_kinds"] = ";".join(summary["intervention_kinds"])
            row["stage_status"] = ";".join(summary["stage_status"])
            writer.writerow(row)

    print(f"Processed {len(summaries)} episodes")
    print(f"Summaries: {run_dir / 'episode_summary.jsonl'}")
    print(f"Events:    {events_path}")


def _json_default(value):
    if hasattr(value, "item"):
        return value.item()
    return str(value)


if __name__ == "__main__":
    main()
