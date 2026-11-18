#!/usr/bin/env python3
"""Replay head videos through Evo-RL's online VLAC intervention detector."""

import json
import logging
import subprocess
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

import cv2

from lerobot.configs import parser
from lerobot.scripts.vlac_intervention_detector import (
    VLACInterventionConfig,
    VLACInterventionDetector,
)


LOGGER = logging.getLogger("vlac-intervention-replay")


@dataclass
class SAM2ReplayConfig:
    mode: str | None = None
    modes: list[str] = field(default_factory=list)
    python_executable: str = "/home/zhiyu/miniconda3/envs/grounded_sam2/bin/python"
    grounded_sam_root: str = "/home/zhiyu/project/Grounded-SAM-2"
    object_prompt: str = "apple. orange. tangerine. onion."
    target_prompt: str = "basket."
    device: str = "cuda:0"
    box_threshold: float = 0.25
    text_threshold: float = 0.20
    nms_threshold: float = 0.75
    min_box_area: float = 100.0
    min_mask_area: int = 100
    containment_threshold: float = 0.60
    max_objects: int = 20
    stride: int = 1
    confirm_s: float = 2.0
    confirm_samples: int = 3
    adjustment_grace_s: float = 3.0
    localization_timeout_s: float = 3.0
    snapshot_interval_s: float = 5.0
    sam2_config: str = "configs/sam2.1/sam2.1_hiera_l.yaml"
    sam2_checkpoint: str = "checkpoints/sam2.1_hiera_large.pt"
    grounding_config: str = (
        "grounding_dino/groundingdino/config/GroundingDINO_SwinT_OGC.py"
    )
    grounding_checkpoint: str = "gdino_checkpoints/groundingdino_swint_ogc.pth"

    def __post_init__(self) -> None:
        aliases = {
            "center_distance": "center_distance",
            "containment": "containment",
            "all_objects_inside": "containment",
        }
        requested = []
        if self.mode is not None:
            requested.append(self.mode)
        requested.extend(self.modes)
        if not requested:
            requested = ["center_distance"]
        normalized = []
        for mode in requested:
            if mode not in aliases:
                raise ValueError(
                    "sam2.mode must be center_distance or containment/all_objects_inside."
                )
            mode = aliases[mode]
            if mode not in normalized:
                normalized.append(mode)
        self.modes = normalized
        self.mode = "composite" if len(normalized) > 1 else normalized[0]
        for name in (
            "box_threshold",
            "text_threshold",
            "nms_threshold",
            "containment_threshold",
        ):
            value = getattr(self, name)
            if not 0 < value <= 1:
                raise ValueError(f"sam2.{name} must be in (0, 1].")
        for name in (
            "confirm_s",
            "adjustment_grace_s",
            "localization_timeout_s",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"sam2.{name} must be non-negative.")
        if self.confirm_samples < 1 or self.min_mask_area < 1:
            raise ValueError("sam2.confirm_samples and sam2.min_mask_area must be positive.")


@dataclass
class VLACInterventionReplayConfig:
    video: str
    task: str | None = None
    output_dir: str = "outputs/vlac_intervention_replay"
    realtime_speed: float = 1.0
    flush_timeout_s: float = 5.0
    recovery_completion_confirm_s: float = 2.0
    log_level: str = "DEBUG"
    vlac: VLACInterventionConfig = field(default_factory=VLACInterventionConfig)
    sam2: SAM2ReplayConfig = field(default_factory=SAM2ReplayConfig)

    def __post_init__(self) -> None:
        if self.realtime_speed <= 0:
            raise ValueError("realtime_speed must be positive.")
        if self.flush_timeout_s < 0:
            raise ValueError("flush_timeout_s must be non-negative.")
        if self.recovery_completion_confirm_s <= 0:
            raise ValueError("recovery_completion_confirm_s must be positive.")
        if self.log_level.upper() not in {"DEBUG", "INFO", "WARNING", "ERROR"}:
            raise ValueError("log_level must be DEBUG, INFO, WARNING, or ERROR.")
        if not self.vlac.task and (not self.task or not self.task.strip()):
            raise ValueError("Provide --task or --vlac.task.")


def _find_videos(path: Path) -> list[Path]:
    if path.is_file():
        if path.suffix.lower() not in {".mp4", ".avi", ".mov", ".mkv"}:
            raise ValueError(f"Unsupported video extension: {path}")
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"Video path does not exist: {path}")
    videos = sorted(
        item
        for item in path.rglob("*")
        if item.is_file() and item.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}
    )
    if not videos:
        raise FileNotFoundError(f"No video files found under {path}")
    return videos


def _iter_head_frames(
    video_path: Path,
    *,
    realtime_speed: float,
) -> Iterator[tuple[float, Any]]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if fps <= 0:
            raise ValueError(f"Invalid FPS in video: {video_path}")
        start = time.monotonic()
        index = 0
        while True:
            target_wall_s = index / fps / realtime_speed
            remaining = target_wall_s - (time.monotonic() - start)
            if remaining > 0:
                time.sleep(remaining)
            ok, frame = capture.read()
            if not ok:
                return
            yield index / fps, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            index += 1
    finally:
        capture.release()


def _configure_logging(run_dir: Path, level: str) -> None:
    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    stream = logging.StreamHandler()
    stream.setFormatter(formatter)
    file_handler = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        handlers=[stream, file_handler],
        force=True,
    )


def _write_jsonl(stream, payload: dict[str, Any]) -> None:
    stream.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n")
    stream.flush()


def _status_key(status: dict[str, Any]) -> tuple[Any, ...]:
    completion = status.get("completion", {})
    return (
        status.get("value_state"),
        status.get("task_completed"),
        status.get("placement_state"),
        json.dumps(status.get("placement_details"), sort_keys=True),
        completion.get("confirmed"),
        status.get("failure"),
    )


def _collapse_repeated_sam2_modes(args: list[str]) -> list[str]:
    modes = [arg.split("=", 1)[1] for arg in args if arg.startswith("--sam2.mode=")]
    if len(modes) <= 1:
        return args
    remaining = [arg for arg in args if not arg.startswith("--sam2.mode=")]
    remaining.append(f"--sam2.modes={json.dumps(modes)}")
    return remaining


class PrecomputedContainmentVerifier:
    """Duck-typed placement verifier backed by offline multi-object SAM2 output."""

    def __init__(self, records_path: Path, config: SAM2ReplayConfig, summary_path: Path):
        self.records = [
            json.loads(line)
            for line in records_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not self.records:
            raise ValueError(f"No containment records in {records_path}")
        self.config = config
        self.log_path = str(summary_path)
        self.monitor = SimpleNamespace(state="preparing")
        self.reset(generation=0, preserve_target=False)

    def reset(self, generation, preserve_target=False):
        self.index = 0
        self.triggered = False
        self.trigger_video_time = None
        self.inside_since = None
        self.inside_samples = 0
        self.outside_since = None
        self.outside_samples = 0
        self.missing_since = None
        self.monitor.state = "preparing"

    def trigger(self, now):
        if self.triggered:
            return
        self.triggered = True
        record = self.records[min(self.index, len(self.records) - 1)]
        self.trigger_video_time = float(record["time_s"])
        self.monitor.state = "verifying"

    def poll_results(self, now):
        return None

    def update(self, frame, now):
        record = self.records[min(self.index, len(self.records) - 1)]
        if not self.triggered:
            self.index += 1
            self.monitor.state = "preparing"
            return self.monitor.state
        self.index += 1
        video_time = float(record["time_s"])
        objects = record.get("objects", [])
        all_valid = bool(record.get("basket_visible")) and all(
            bool(item.get("valid")) for item in objects
        )
        if not all_valid:
            self.inside_since = None
            self.inside_samples = 0
            self.outside_since = None
            self.outside_samples = 0
            if self.missing_since is None:
                self.missing_since = video_time
            self.monitor.state = (
                "tracking_lost"
                if video_time - self.missing_since >= self.config.localization_timeout_s
                else "reacquiring"
            )
            return self.monitor.state

        self.missing_since = None
        if record.get("all_inside_raw", False):
            self.outside_since = None
            self.outside_samples = 0
            if self.inside_since is None:
                self.inside_since = video_time
                self.inside_samples = 1
            else:
                self.inside_samples += 1
            if (
                self.inside_samples >= self.config.confirm_samples
                and video_time - self.inside_since >= self.config.confirm_s
            ):
                self.monitor.state = "success"
            else:
                self.monitor.state = "verifying"
            return self.monitor.state

        self.inside_since = None
        self.inside_samples = 0
        if (
            self.trigger_video_time is not None
            and video_time - self.trigger_video_time < self.config.adjustment_grace_s
        ):
            self.outside_since = None
            self.outside_samples = 0
            self.monitor.state = "verifying"
            return self.monitor.state
        if self.outside_since is None:
            self.outside_since = video_time
            self.outside_samples = 1
        else:
            self.outside_samples += 1
        self.monitor.state = (
            "fail"
            if (
                self.outside_samples >= self.config.confirm_samples
                and video_time - self.outside_since >= self.config.confirm_s
            )
            else "verifying"
        )
        return self.monitor.state

    def close(self):
        return None

    def get_failure_reason(self, kind: str | None = None) -> str:
        source = self.config.object_prompt.rstrip(".").replace(".", "/")
        target = self.config.target_prompt.rstrip(".")
        if str(kind).lower() == "placement_tracking_lost":
            return f"lost localization for {source} or {target}."
        return f"not all required {source} instances are inside {target}."


class CompositePlacementVerifier:
    """Expose two offline placement verifiers through one detector interface."""

    def __init__(
        self,
        *,
        center_distance: Any,
        containment: Any,
    ):
        self.center_distance = center_distance
        self.containment = containment
        self.monitor = SimpleNamespace(state="preparing")
        self.log_path = (
            f"center_distance={getattr(center_distance, 'log_path', None)}; "
            f"containment={getattr(containment, 'log_path', None)}"
        )

    def reset(self, generation, preserve_target=False):
        self.center_distance.reset(generation, preserve_target=preserve_target)
        self.containment.reset(generation, preserve_target=preserve_target)
        self.monitor.state = "preparing"

    def trigger(self, now):
        self.center_distance.trigger(now)
        self.containment.trigger(now)
        self.monitor.state = "verifying"

    def poll_results(self, now):
        self.center_distance.poll_results(now)
        self.containment.poll_results(now)
        self._refresh_state()

    def update(self, frame, now):
        self.center_distance.update(frame, now)
        self.containment.update(frame, now)
        return self._refresh_state()

    def _refresh_state(self):
        states = [
            self.center_distance.monitor.state,
            self.containment.monitor.state,
        ]
        if "fail" in states:
            state = "fail"
        elif all(item == "success" for item in states):
            state = "success"
        elif "tracking_lost" in states:
            state = "tracking_lost"
        elif "reacquiring" in states:
            state = "reacquiring"
        elif all(item == "preparing" for item in states):
            state = "preparing"
        else:
            state = "verifying"
        if self.monitor.state == "fail" and state != "success":
            state = "fail"
        self.monitor.state = state
        return state

    def get_status(self):
        return {
            "center_distance": self.center_distance.monitor.state,
            "containment": self.containment.monitor.state,
        }

    def close(self):
        self.center_distance.close()
        self.containment.close()

    def get_failure_reason(self, kind: str | None = None) -> str:
        reasons = []
        for child in (self.containment, self.center_distance):
            state = child.monitor.state
            if state in {"fail", "tracking_lost"}:
                get_reason = getattr(child, "get_failure_reason", None)
                if callable(get_reason):
                    reasons.append(get_reason(kind))
        return " ".join(reason for reason in reasons if reason)


def _run_containment_worker(
    *,
    video_path: Path,
    output_dir: Path,
    cfg: SAM2ReplayConfig,
) -> tuple[Path, Path]:
    worker = Path(__file__).with_name("sam2_containment_video_worker.py")
    command = [
        cfg.python_executable,
        str(worker),
        "--video",
        str(video_path),
        "--output-dir",
        str(output_dir),
        "--grounded-sam-root",
        cfg.grounded_sam_root,
        "--object-prompt",
        cfg.object_prompt,
        "--target-prompt",
        cfg.target_prompt,
        "--device",
        cfg.device,
        "--box-threshold",
        str(cfg.box_threshold),
        "--text-threshold",
        str(cfg.text_threshold),
        "--nms-threshold",
        str(cfg.nms_threshold),
        "--min-box-area",
        str(cfg.min_box_area),
        "--min-mask-area",
        str(cfg.min_mask_area),
        "--containment-threshold",
        str(cfg.containment_threshold),
        "--max-objects",
        str(cfg.max_objects),
        "--stride",
        str(cfg.stride),
        "--snapshot-interval-s",
        str(cfg.snapshot_interval_s),
        "--sam2-config",
        cfg.sam2_config,
        "--sam2-checkpoint",
        cfg.sam2_checkpoint,
        "--grounding-config",
        cfg.grounding_config,
        "--grounding-checkpoint",
        cfg.grounding_checkpoint,
    ]
    LOGGER.info("Running multi-object SAM2 containment worker: %s", video_path)
    subprocess.run(command, check=True)
    records_path = output_dir / "containment_frames.jsonl"
    summary_path = output_dir / "summary.json"
    if not records_path.is_file() or not summary_path.is_file():
        raise RuntimeError("SAM2 containment worker did not produce required outputs.")
    return records_path, summary_path


def _record_events(
    *,
    detector: VLACInterventionDetector,
    stream,
    video_path: Path,
    video_time_s: float,
    counters: Counter,
) -> None:
    for event in detector.drain_intervention_events():
        counters[str(event.get("kind", "unknown"))] += 1
        _write_jsonl(
            stream,
            {
                "event": "intervention",
                "video": str(video_path),
                "video_time_s": round(video_time_s, 3),
                "wall_timestamp_utc": datetime.now().astimezone().isoformat(),
                **event,
            },
        )


def _flush_pending(
    *,
    detector: VLACInterventionDetector,
    stream,
    video_path: Path,
    video_time_s: float,
    timeout_s: float,
    counters: Counter,
    status_logged: list[tuple[Any, ...] | None],
) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        detector.poll_pending()
        _record_events(
            detector=detector,
            stream=stream,
            video_path=video_path,
            video_time_s=video_time_s,
            counters=counters,
        )
        status = detector.get_runtime_status()
        key = _status_key(status)
        if key != status_logged[0]:
            status_logged[0] = key
            _write_jsonl(
                stream,
                {
                    "event": "status",
                    "video": str(video_path),
                    "video_time_s": round(video_time_s, 3),
                    **status,
                },
            )
        time.sleep(0.05)


@parser.wrap()
def vlac_intervention_replay(cfg: VLACInterventionReplayConfig) -> None:
    task = (cfg.vlac.task or cfg.task or "").strip()
    if not task:
        raise ValueError("A non-empty task description is required.")

    video_paths = _find_videos(Path(cfg.video).expanduser())
    run_dir = (
        Path(cfg.output_dir).expanduser()
        / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    )
    run_dir.mkdir(parents=True, exist_ok=False)
    _configure_logging(run_dir, cfg.log_level)
    cfg.vlac.enable = True
    use_center_distance = "center_distance" in cfg.sam2.modes
    use_containment = "containment" in cfg.sam2.modes
    if use_center_distance:
        cfg.vlac.placement.enable = True
    else:
        cfg.vlac.placement.enable = False
    with (run_dir / "run_config.json").open("w", encoding="utf-8") as stream:
        json.dump(asdict(cfg), stream, ensure_ascii=False, indent=2, default=str)

    containment_outputs: dict[Path, tuple[Path, Path]] = {}
    if use_containment:
        for index, video_path in enumerate(video_paths):
            containment_dir = run_dir / f"sam2_containment_{index:03d}"
            containment_outputs[video_path] = _run_containment_worker(
                video_path=video_path,
                output_dir=containment_dir,
                cfg=cfg.sam2,
            )

    detector = VLACInterventionDetector(
        cfg.vlac,
        task=task,
        recovery_completion_confirm_s=cfg.recovery_completion_confirm_s,
    )
    detector.start()
    center_distance_verifier = detector._placement if use_center_distance else None
    summaries: list[dict[str, Any]] = []
    try:
        with (
            (run_dir / "events.jsonl").open("w", encoding="utf-8") as event_stream,
            (run_dir / "episode_summaries.jsonl").open("w", encoding="utf-8") as summary_stream,
        ):
            for video_path in video_paths:
                containment_summary_path = None
                containment_verifier = None
                if use_containment:
                    records_path, containment_summary_path = containment_outputs[video_path]
                    containment_verifier = PrecomputedContainmentVerifier(
                        records_path,
                        cfg.sam2,
                        containment_summary_path,
                    )
                if use_center_distance and use_containment:
                    detector._placement = CompositePlacementVerifier(
                        center_distance=center_distance_verifier,
                        containment=containment_verifier,
                    )
                elif use_containment:
                    detector._placement = containment_verifier
                else:
                    detector._placement = center_distance_verifier
                detector.begin_episode()
                # The offline rollout is treated as one monitored segment so the
                # same level-triggered VLAC+SAM2 completion state can be queried.
                detector.begin_recovery_segment()
                counters: Counter = Counter()
                status_logged: list[tuple[Any, ...] | None] = [None]
                last_video_time_s = 0.0
                completion_time_s: float | None = None
                completion_logged = False
                LOGGER.info("Replaying %s", video_path)

                for video_time_s, frame in _iter_head_frames(
                    video_path,
                    realtime_speed=cfg.realtime_speed,
                ):
                    last_video_time_s = video_time_s
                    detector.update({"head": frame}, policy_active=True)
                    _record_events(
                        detector=detector,
                        stream=event_stream,
                        video_path=video_path,
                        video_time_s=video_time_s,
                        counters=counters,
                    )
                    status = detector.get_runtime_status()
                    key = _status_key(status)
                    if key != status_logged[0]:
                        status_logged[0] = key
                        _write_jsonl(
                            event_stream,
                            {
                                "event": "status",
                                "video": str(video_path),
                                "video_time_s": round(video_time_s, 3),
                                **status,
                            },
                        )
                    completion = status.get("completion", {})
                    if completion.get("confirmed") and not completion_logged:
                        completion_logged = True
                        completion_time_s = video_time_s
                        LOGGER.warning(
                            "检测到任务已完成：video=%s, video_time=%.3fs",
                            video_path,
                            video_time_s,
                        )

                _flush_pending(
                    detector=detector,
                    stream=event_stream,
                    video_path=video_path,
                    video_time_s=last_video_time_s,
                    timeout_s=cfg.flush_timeout_s,
                    counters=counters,
                    status_logged=status_logged,
                )
                final_status = detector.get_runtime_status()
                if final_status.get("completion", {}).get("confirmed") and not completion_logged:
                    completion_time_s = last_video_time_s
                    LOGGER.warning(
                        "检测到任务已完成：video=%s, video_time=%.3fs (flush)",
                        video_path,
                        last_video_time_s,
                    )
                summary = {
                    "video": str(video_path),
                    "task": task,
                    "duration_s": round(last_video_time_s, 3),
                    "task_completed_confirmed": bool(
                        final_status.get("completion", {}).get("confirmed")
                    ),
                    "completion_time_s": completion_time_s,
                    "value_state": final_status.get("value_state"),
                    "staged_task_completed": final_status.get("task_completed"),
                    "placement_state": final_status.get("placement_state"),
                    "detector_failure": final_status.get("failure"),
                    "intervention_counts": dict(sorted(counters.items())),
                    "sam2_mode": cfg.sam2.mode,
                    "sam2_summary": (
                        str(containment_summary_path)
                        if containment_summary_path is not None
                        else None
                    ),
                    "vlac_log_path": detector.log_path,
                    "placement_log_path": (
                        detector._placement.log_path
                        if detector._placement is not None
                        else None
                    ),
                }
                summaries.append(summary)
                _write_jsonl(summary_stream, summary)
                LOGGER.info(
                    "Summary: completion=%s, time=%s, value_state=%s, placement=%s, events=%s",
                    summary["task_completed_confirmed"],
                    summary["completion_time_s"],
                    summary["value_state"],
                    summary["placement_state"],
                    summary["intervention_counts"],
                )
                detector.end_episode()
    finally:
        detector.close()
        with (run_dir / "summary.json").open("w", encoding="utf-8") as stream:
            json.dump(summaries, stream, ensure_ascii=False, indent=2)
        LOGGER.info("VLAC intervention replay outputs: %s", run_dir)
        logging.shutdown()


def main() -> None:
    sys.argv[1:] = _collapse_repeated_sam2_modes(sys.argv[1:])
    vlac_intervention_replay()


if __name__ == "__main__":
    main()
