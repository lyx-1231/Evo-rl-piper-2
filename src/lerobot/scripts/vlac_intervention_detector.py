"""Nonblocking VLAC monitor: reuse robot RGB observations, infer in a separate environment."""

from __future__ import annotations

import base64
import json
import logging
import math
import os
import queue
import select
import subprocess
import tempfile
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from lerobot.scripts.placement_verifier import PlacementConfig, PlacementVerifier
from lerobot.scripts.vlac_value_monitor import ValueMonitor

LOGGER = logging.getLogger(__name__)


@dataclass
class VLACInterventionConfig:
    placement: PlacementConfig = field(default_factory=PlacementConfig)
    enable: bool = False
    python_executable: str = "/home/zhiyu/miniconda3/envs/vlac/bin/python"
    vlac_root: str = "/home/zhiyu/project/VLAC"
    model_path: str = "/home/zhiyu/project/VLAC/models/VLAC"
    model_type: str = "internvl2"
    device_map: str = "cuda:0"
    camera_key: str = "head"
    task: str | None = None  # Defaults to dataset.single_task.
    reference_mode: str = "video"
    reference_video: str = (
        "/home/zhiyu/project/Evo-RL/datas/eval_t1/videos/chunk-000/"
        "observation.images.head/episode_000004.mp4"
    )
    reference_image_dir: str = ""
    stage1_reference_dir: str = ""
    stage2_reference_dir: str = ""
    stage1_goal_image: str | None = None
    stage2_goal_image: str | None = None
    stage2_task: str | None = None
    stage1_stepwise_enabled: bool = False
    stage1_left_goal_image: str | None = None
    stage1_pour_goal_image: str | None = None
    stage1_return_goal_image: str | None = None
    stage1_left_task: str | None = None
    stage1_pour_task: str | None = None
    stage1_return_task: str | None = None
    reference_frames: int = 6
    sample_interval_s: float = 1.0
    decision_mode: str = "value"
    goal_image: str | None = None
    value_smoothing_samples: int = 3
    value_min_progress: float = 5.0
    value_trend_s: float = 2.0
    value_confirm_samples: int = 3
    startup_grace_s: float = 15.0
    stall_window_s: float = 20.0
    stall_confirm_s: float = 5.0
    stall_min_samples: int = 10
    value_high_threshold: float = 95.0
    value_high_confirm_s: float = 3.0
    stage2_completion_samples: int = 3
    stage2_completion_threshold: float = 75.0
    stage2_completion_window_samples: int = 5
    staged_success_confirm_s: float = 1.0
    staged_stall_confirm_samples: int = 3
    staged_regression_window_s: float = 4.0
    staged_regression_delta: float = 0.15
    staged_regression_confirm_samples: int = 2
    staged_regression_confirm_s: float = 2.0
    staged_completion_enabled: bool = False  # CLI: false = single-stage, true = multi-stage.
    stage1_task: str | None = None
    stage1_reference_frames: int = 6
    stage1_reference_end_fraction: float = 0.68
    stage1_leave_threshold: float = 20.0
    stage1_pour_threshold: float = 45.0
    stage1_return_threshold: float = 80.0
    stage1_min_rise: float = 20.0
    stage1_event_span_timeout_s: float = 15.0
    stage1_event_value_threshold: float = 70.0
    stage1_confirm_samples: int = 1
    stage1_confirm_s: float = 0.1
    stage1_final_probe_interval_s: float = 1.0
    stage1_timeout_s: float = 20.0
    stage1_timeout_rejects_latch: bool = True
    stage1_partial_timeout_s: float = 10.0
    stage1_step_timeout_s: float = 22.0
    stage2_timeout_s: float = 40.0
    skip_stage_confirm_samples: int = 3
    skip_stage_confirm_s: float = 3.0
    skip_stage_value_threshold: float = 75.0
    goal_candidate_value: float | None = None
    goal_success_value: float | None = None
    goal_adjustment_s: float | None = None
    goal_confirm_s: float | None = None
    visual_anomaly_enabled: bool = False
    anomaly_confirm_s: float = 2.0
    negative_score_threshold: float = -5.0
    consecutive_negative: int = 2
    window_s: float = 4.0
    window_negative_count: int = 2
    window_score_threshold: float = -10.0
    alert_cooldown_s: float = 10.0
    max_result_age_s: float = 5.0
    startup_timeout_s: float = 180.0
    inference_timeout_s: float = 30.0
    log_scores: bool = True

    def __post_init__(self) -> None:
        if self.reference_mode not in {"video", "images"}:
            raise ValueError("vlac.reference_mode must be 'video' or 'images'")
        if self.reference_mode == "images":
            if self.staged_completion_enabled:
                if not self.stage1_reference_dir:
                    raise ValueError(
                        "Staged image references require vlac.stage1_reference_dir"
                    )
                if not (self.stage2_reference_dir or self.reference_image_dir):
                    raise ValueError(
                        "Staged image references require vlac.stage2_reference_dir"
                    )
            elif not self.reference_image_dir:
                raise ValueError(
                    "Image references require vlac.reference_image_dir"
                )
        elif not self.reference_video:
            raise ValueError(
                "Video reference mode requires vlac.reference_video"
            )
        if self.placement.enable and (not self.enable or self.decision_mode != "value"):
            raise ValueError("Placement verification requires vlac.enable=true and decision_mode=value")
        for legacy, current, default in (
            ("goal_success_value", "value_high_threshold", 95.0),
            ("goal_confirm_s", "value_high_confirm_s", 3.0),
        ):
            legacy_value = getattr(self, legacy)
            if legacy_value is not None:
                if getattr(self, current) != default and getattr(self, current) != legacy_value:
                    raise ValueError(f"Conflicting vlac.{legacy} and vlac.{current}; use {current} only.")
                setattr(self, current, legacy_value)
        if self.reference_frames != 0 and self.reference_frames < 2:
            raise ValueError("vlac.reference_frames must be 0 (no reference) or >= 2.")
        for name in ("sample_interval_s", "window_s", "max_result_age_s", "startup_timeout_s", "inference_timeout_s"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"vlac.{name} must be positive and finite.")
        if not math.isfinite(self.negative_score_threshold) or not -100 <= self.negative_score_threshold < 0:
            raise ValueError("vlac.negative_score_threshold must be in [-100, 0).")
        if self.consecutive_negative < 1:
            raise ValueError("vlac.consecutive_negative must be >= 1.")
        if self.decision_mode not in {"value", "window", "consecutive"}:
            raise ValueError("vlac.decision_mode must be 'value', 'window' or 'consecutive'.")
        if self.decision_mode == "value" and self.reference_frames < 2:
            raise ValueError("Value monitoring requires reference_frames >= 2.")
        for name in ("value_min_progress", "value_trend_s", "startup_grace_s", "stall_window_s",
                     "stall_confirm_s"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"vlac.{name} must be positive and finite.")
        if not math.isfinite(self.value_high_confirm_s) or self.value_high_confirm_s < 0:
            raise ValueError("vlac.value_high_confirm_s must be nonnegative and finite.")
        if not 0 < self.value_high_threshold <= 100:
            raise ValueError("vlac.value_high_threshold must be in (0, 100].")
        if self.stage2_completion_samples < 1:
            raise ValueError("vlac.stage2_completion_samples must be >= 1")
        if self.stage2_completion_window_samples < self.stage2_completion_samples:
            raise ValueError(
                "vlac.stage2_completion_window_samples must be >= "
                "stage2_completion_samples"
            )
        if (
            not math.isfinite(self.stage2_completion_threshold)
            or not 0 < self.stage2_completion_threshold <= 100
        ):
            raise ValueError(
                "vlac.stage2_completion_threshold must be in (0, 100]"
            )
        if self.value_smoothing_samples < 3 or self.value_smoothing_samples % 2 != 1:
            raise ValueError("value_smoothing_samples must be an odd integer >= 3.")
        if self.value_confirm_samples < 2 or self.stall_min_samples < 3:
            raise ValueError("Require value_confirm_samples >= 2 and stall_min_samples >= 3.")
        if self.stall_window_s <= max(2 * self.value_trend_s, self.sample_interval_s):
            raise ValueError("stall_window_s must exceed twice value_trend_s and sample_interval_s.")
        if self.stage1_reference_frames < 2:
            raise ValueError("stage1_reference_frames must be >= 2")
        if (
            self.staged_completion_enabled
            and self.stage1_stepwise_enabled
            and self.stage1_reference_frames < 4
        ):
            raise ValueError(
                "Step-wise Stage 1 requires stage1_reference_frames >= 4"
            )
        if not 0 < self.stage1_reference_end_fraction <= 1:
            raise ValueError("stage1_reference_end_fraction must be in (0, 1]")
        for name in (
            "stage1_leave_threshold",
            "stage1_pour_threshold",
            "stage1_return_threshold",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0 <= value <= 100:
                raise ValueError(f"vlac.{name} must be in [0, 100]")
        if not (
            self.stage1_leave_threshold
            < self.stage1_pour_threshold
            < self.stage1_return_threshold
        ):
            raise ValueError(
                "Stage 1 thresholds must satisfy leave < pour < return"
            )
        if not math.isfinite(self.stage1_min_rise) or self.stage1_min_rise <= 0:
            raise ValueError("vlac.stage1_min_rise must be positive")
        if (
            not math.isfinite(self.stage1_event_span_timeout_s)
            or self.stage1_event_span_timeout_s <= 0
        ):
            raise ValueError("vlac.stage1_event_span_timeout_s must be positive")
        if self.stage1_confirm_samples < 1:
            raise ValueError("vlac.stage1_confirm_samples must be >= 1")
        if not math.isfinite(self.stage1_confirm_s) or self.stage1_confirm_s <= 0:
            raise ValueError("vlac.stage1_confirm_s must be positive")
        if (
            not math.isfinite(self.stage1_event_value_threshold)
            or not 0 < self.stage1_event_value_threshold <= 100
        ):
            raise ValueError(
                "vlac.stage1_event_value_threshold must be in (0, 100]"
            )
        for name in (
            "stage1_final_probe_interval_s",
            "stage1_timeout_s",
            "stage1_partial_timeout_s",
            "stage1_step_timeout_s",
            "stage2_timeout_s",
            "skip_stage_confirm_s",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"vlac.{name} must be positive and finite")
        if self.skip_stage_confirm_samples < 2:
            raise ValueError("vlac.skip_stage_confirm_samples must be >= 2")
        if (
            not math.isfinite(self.skip_stage_value_threshold)
            or not 0 < self.skip_stage_value_threshold <= 100
        ):
            raise ValueError("vlac.skip_stage_value_threshold must be in (0, 100]")
        if self.window_negative_count < 1:
            raise ValueError("vlac.window_negative_count must be >= 1.")
        if not math.isfinite(self.window_score_threshold) or self.window_score_threshold >= 0:
            raise ValueError("vlac.window_score_threshold must be finite and < 0.")
        if not math.isfinite(self.alert_cooldown_s) or self.alert_cooldown_s < 0:
            raise ValueError("vlac.alert_cooldown_s must be finite and >= 0.")
        for name in (
            "staged_success_confirm_s",
            "staged_regression_window_s",
            "staged_regression_confirm_s",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"vlac.{name} must be positive and finite")
        if not 0 < self.staged_regression_delta <= 1:
            raise ValueError("vlac.staged_regression_delta must be in (0, 1]")
        if self.staged_regression_confirm_samples < 1:
            raise ValueError("vlac.staged_regression_confirm_samples must be >= 1")
        if self.staged_stall_confirm_samples < 1:
            raise ValueError("vlac.staged_stall_confirm_samples must be >= 1")


def _put_latest(target: queue.Queue, value: Any) -> None:
    try:
        target.put_nowait(value)
    except queue.Full:
        try:
            target.get_nowait()
        except queue.Empty:
            pass
        target.put_nowait(value)  # Each queue has exactly one producer.


class VLACInterventionDetector:
    """Main-thread sampling and alerts, background IPC, subprocess GPU inference.

    Only start() waits for the model. Call it before connecting robot hardware.
    update() is called from record_loop and never waits for inference or IPC.
    """

    def __init__(
        self,
        config: VLACInterventionConfig,
        task: str,
        recovery_completion_confirm_s: float = 2.0,
    ):
        self.config = config
        self.task = config.task or task
        if not math.isfinite(recovery_completion_confirm_s) or recovery_completion_confirm_s <= 0:
            raise ValueError("recovery_completion_confirm_s must be positive and finite.")
        self.recovery_completion_confirm_s = recovery_completion_confirm_s
        self._jobs: queue.Queue = queue.Queue(maxsize=1)
        self._results: queue.Queue = queue.Queue(maxsize=16)
        self._stop = threading.Event()
        self._process: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self._log = None
        self.log_path: str | None = None
        self._read_buffer = b""
        self._failure: str | None = None
        self._failure_reported = False
        self._generation = 0
        self._episode_id = 0
        self._active = False
        self._first: np.ndarray | None = None
        self._previous: np.ndarray | None = None
        self._previous_t = 0.0
        self._sample_id = 0
        self._negative_streak = 0
        self._score_history: deque[tuple[float, float]] = deque()
        self._last_score_t: float | None = None
        self._last_alert_t = float("-inf")
        self._last_warning_t = float("-inf")
        self._value_monitor = ValueMonitor(config)
        self._alert_times: dict[str, float] = {}
        self._intervention_events: deque[dict[str, Any]] = deque()
        self._recovery_segment_active = False
        self._completion_candidate_since: float | None = None
        self._completion_confirmed = False
        self._value_state = None
        self._completion_stage = 1
        self._stage1_latched = not config.staged_completion_enabled
        self._stage1_events = {}
        self._task_completed = False
        self._stage1_started_at = None
        self._stage1_first_event_at = None
        self._stage1_timed_out = False
        self._stage1_step = None
        self._stage1_step_started_at = None
        self._stage2_started_at = None
        self._stage2_value_window: deque[float] = deque(
            maxlen=config.stage2_completion_window_samples
        )
        self._stage2_success_timestamps: deque[float] = deque(
            maxlen=config.stage2_completion_window_samples
        )
        self._staged_progress_history: deque[tuple[float, float]] = deque()
        self._staged_regression_conditions: dict[str, tuple[float, int]] = {}
        self._stage_status = ["pending", "pending"]
        self._skip_stage_probe_count = 0
        self._skip_stage_probe_started_at = None
        self._placement_failure_alerted = False

        self._placement = PlacementVerifier(config.placement, config.vlac_root) if config.placement.enable else None

    def start(self) -> None:
        if self._process is not None:
            raise RuntimeError("VLAC monitor has already started")
        worker = Path(self.config.vlac_root).expanduser() / "tools/vlac_online_worker.py"
        if not worker.is_file() or not Path(self.config.python_executable).expanduser().is_file():
            raise ValueError("Check vlac.vlac_root and vlac.python_executable: worker or Python is missing.")
        if not self.task or not self.task.strip():
            raise ValueError("VLAC requires a task description.")
        self._log = tempfile.NamedTemporaryFile(prefix="vlac-worker-", suffix=".log", delete=False)
        self.log_path = self._log.name
        LOGGER.debug("Loading VLAC in its own environment; worker log: %s", self.log_path)
        try:
            self._process = subprocess.Popen(
                [str(Path(self.config.python_executable).expanduser()), "-u", str(worker)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._log,
                bufsize=0,
                start_new_session=True,
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "TOKENIZERS_PARALLELISM": "false"},
            )
            os.set_blocking(self._process.stdin.fileno(), False)
            self._send({**asdict(self.config), "task": self.task})
            ready = self._receive(self.config.startup_timeout_s)
            if ready.get("type") != "ready":
                raise RuntimeError(ready.get("error", f"Unexpected worker response: {ready}"))
            if self.config.decision_mode == "value":
                required_protocol = 4 if self.config.staged_completion_enabled else 3
                if (
                    ready.get("protocol_version") != required_protocol
                    or ready.get("decision_mode") != "value"
                ):
                    raise RuntimeError(
                        "Update VLAC tools/vlac_online_worker.py: "
                        f"staged_completion_enabled={self.config.staged_completion_enabled} "
                        f"requires value protocol v{required_protocol}"
                    )
            if self._placement is not None:
                self._placement.start()
            self._thread = threading.Thread(target=self._run, name="vlac-ipc", daemon=True)
            self._thread.start()
            LOGGER.debug("VLAC ready: reference_frames=%s, camera=%s (shared observation).",
                         ready["reference_frames"], self.config.camera_key)
            LOGGER.debug(
                "VLAC reference source=%s, reference_images=%s.",
                self.config.reference_mode,
                ready["reference_frames"],
            )
            if self.config.decision_mode == "value":
                LOGGER.debug("VLAC value-only mode: startup_grace=%.1fs, stall_window=%.1fs, stall_confirm=%.1fs, high_value=%.1f, high_confirm=%.1fs",
                             self.config.startup_grace_s, self.config.stall_window_s,
                             self.config.stall_confirm_s, self.config.value_high_threshold,
                             self.config.value_high_confirm_s)
                if (self.config.goal_candidate_value is not None or self.config.goal_adjustment_s is not None
                        or self.config.visual_anomaly_enabled):
                    LOGGER.debug("VLAC value 模式仅监测进展与停滞；忽略旧 goal_candidate_value、goal_adjustment_s 和视觉异常开关。")
            else:
                LOGGER.debug("VLAC legacy decision_mode=%s; value checks are disabled", self.config.decision_mode)
        except BaseException as exc:
            self.close()
            if isinstance(exc, Exception):
                raise RuntimeError(f"VLAC startup failed: {exc}. See {self.log_path}") from exc
            raise

    def close(self) -> None:
        self._stop.set()
        if self._placement is not None:
            self._placement.close()
        process = self._process
        if process is not None:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=3)
            if self._thread is not None:
                self._thread.join(timeout=2)
            for stream in (process.stdin, process.stdout):
                if stream is not None:
                    stream.close()
        if self._log is not None:
            self._log.close()

    def _invalidate(self, preserve_placement_target: bool = True) -> None:
        # In-flight jobs cannot be cancelled inside GPU inference. A generation
        # tag prevents them from affecting another episode or control mode.
        self._generation += 1
        if self._placement is not None:
            self._placement.reset(self._generation, preserve_target=preserve_placement_target)
        self._previous = None
        self._reset_evidence()
        self._last_alert_t = float("-inf")
        self._alert_times.clear()
        self._intervention_events.clear()
        self._completion_candidate_since = None
        self._completion_confirmed = False
        self._placement_failure_alerted = False
        try:
            self._jobs.get_nowait()
        except queue.Empty:
            pass

    def _reset_evidence(self) -> None:
        self._negative_streak = 0
        self._score_history.clear()
        self._last_score_t = None
        self._value_monitor.reset()
        self._value_state = None
        self._stage2_value_window.clear()
        self._stage2_success_timestamps.clear()
        self._staged_progress_history.clear()
        self._staged_regression_conditions.clear()

    def begin_episode(self) -> None:
        self._invalidate(preserve_placement_target=False)
        self._episode_id += 1
        self._first = None
        self._active = False
        self._recovery_segment_active = False
        self._completion_stage = 1
        self._stage1_latched = not self.config.staged_completion_enabled
        self._stage1_events = {}
        self._task_completed = False
        self._stage1_started_at = None
        self._stage1_first_event_at = None
        self._stage1_timed_out = False
        self._stage1_step = None
        self._stage1_step_started_at = None
        self._stage2_started_at = None
        self._stage2_value_window.clear()
        self._stage2_success_timestamps.clear()
        self._staged_progress_history.clear()
        self._staged_regression_conditions.clear()
        self._stage_status = ["pending", "pending"]
        self._skip_stage_probe_count = 0
        self._skip_stage_probe_started_at = None

    def end_episode(self) -> None:
        self._invalidate(preserve_placement_target=False)
        self._active = False
        self._recovery_segment_active = False

    def drain_intervention_events(self) -> list[dict[str, Any]]:
        events = list(self._intervention_events)
        self._intervention_events.clear()
        return events

    def begin_recovery_segment(self) -> None:
        """Reset progress evidence while preserving the current placement target."""
        self._invalidate(preserve_placement_target=True)
        self._task_completed = False
        self._recovery_segment_active = True

    def end_recovery_segment(
        self,
        *,
        preserve_placement_state: bool = True,
        preserve_completion: bool = False,
    ) -> None:
        """End recovery monitoring while optionally retaining successful state."""
        if preserve_placement_state:
            self._reset_evidence()
            self._intervention_events.clear()
        else:
            self._invalidate(preserve_placement_target=False)
        self._completion_candidate_since = None
        if not preserve_completion:
            self._completion_confirmed = False
        self._recovery_segment_active = False

    def _is_independent_sam2_success(self) -> bool:
        """Ring-on-peg SAM2 confirms completion independently of VLAC value."""
        return (
            self._placement is not None
            and self.config.placement.relation == "ring_on_peg"
            and self._placement.monitor.state == "success"
        )

    def get_recovery_completion_status(self) -> dict[str, Any]:
        """Return level-triggered completion state for the active recovery segment."""
        independent_sam2_success = self._is_independent_sam2_success()
        vlac_complete = (
            True
            if independent_sam2_success
            else (
                self._task_completed
                if self.config.staged_completion_enabled
                else (
                    self.config.decision_mode == "value"
                    and self._value_state == "likely_complete"
                )
            )
        )
        sam2_required = self._placement is not None
        sam2_complete = (
            not sam2_required
            or (
                self._placement is not None
                and self._placement.monitor.state == "success"
            )
        )
        return {
            "active": self._recovery_segment_active,
            "confirmed": self._completion_confirmed,
            "vlac_complete": bool(vlac_complete),
            "sam2_required": sam2_required,
            "sam2_complete": bool(sam2_complete),
            "placement_state": self._placement.monitor.state if self._placement is not None else None,
            "confirm_s": self.recovery_completion_confirm_s,
        }

    def get_runtime_status(self) -> dict[str, Any]:
        """Return detector state for offline replay and diagnostics."""
        placement_details = None
        if self._placement is not None:
            get_details = getattr(self._placement, "get_status", None)
            if callable(get_details):
                placement_details = get_details()
        return {
            "value_state": self._value_state,
            "task_completed": bool(self._task_completed),
            "placement_state": (
                self._placement.monitor.state if self._placement is not None else None
            ),
            "completion": self.get_recovery_completion_status(),
            "placement_details": placement_details,
            "failure": self._failure,
        }

    def poll_pending(self, now: float | None = None) -> None:
        """Poll pending VLAC/SAM2 results without submitting a new video frame."""
        timestamp = time.monotonic() if now is None else now
        if self._failure is None:
            self.poll_results(timestamp)
        if self._placement is not None:
            self._placement.poll_results(timestamp)
        self._update_recovery_completion(timestamp)

    def update(self, observation: dict, *, policy_active: bool) -> None:
        if self._failure is not None:
            if not self._failure_reported:
                LOGGER.error("VLAC 检测不可用：%s；详见 %s", self._failure, self.log_path)
                self._failure_reported = True
            if self._placement is None:
                return
        if policy_active != self._active:
            self._invalidate()
            self._active = policy_active
        if not policy_active and self._placement is None:
            return
        now = time.monotonic()
        frame = observation.get(self.config.camera_key)
        if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[-1] != 3 or frame.dtype != np.uint8:
            self._invalidate()
            self._warn("缺少有效的 RGB uint8 相机帧，暂停本次判断。", now)
            return
        if policy_active and self._failure is None:
            self.submit(frame, now)
            self.poll_results(now)
        if self._placement is not None:
            placement_state_before = self._placement.monitor.state
            self._placement.update(frame, now)
            placement_state_after = self._placement.monitor.state
            if placement_state_after == "success":
                self._placement_failure_alerted = False
                if self.config.placement.relation == "ring_on_peg":
                    self._intervention_events.clear()
            if placement_state_after in {"fail", "tracking_lost"}:
                placement_kind = (
                    "placement_misaligned"
                    if placement_state_after == "fail"
                    else "placement_tracking_lost"
                )
                get_reason = getattr(self._placement, "get_failure_reason", None)
                reason = get_reason(placement_kind) if callable(get_reason) else ""
                if not reason:
                    source = self.config.placement.source_query.strip().rstrip(".")
                    target = self.config.placement.target_query.strip().rstrip(".")
                    reason = (
                        f"{source} is not correctly placed on {target}."
                        if placement_state_after == "fail"
                        else f"lost localization for {source} or {target}."
                    )
                # PlacementVerifier logs an alert on its own cooldown. Mirror that
                # alert here instead of relying only on a state transition: a
                # repeated SAM2 warning must also trigger a fresh frozen head frame
                # for Recovery VLM.
                alert_key = f"sam2:{placement_kind}"
                state_changed = placement_state_before != placement_state_after
                cooldown = self.config.placement.alert_cooldown_s
                alert_due = now - self._alert_times.get(alert_key, float("-inf")) >= cooldown
                should_alert = (
                    not self._placement_failure_alerted
                    if placement_kind == "placement_misaligned"
                    else state_changed or alert_due
                )
                if should_alert:
                    self._alert_times[alert_key] = now
                    self._queue_intervention("sam2", placement_kind, reason, now)
                    if placement_kind == "placement_misaligned":
                        self._placement_failure_alerted = True
        self._update_recovery_completion(now)

    def _update_recovery_completion(self, now: float) -> None:
        if not self._recovery_segment_active or self._completion_confirmed:
            return
        independent_sam2_success = self._is_independent_sam2_success()
        vlac_complete = (
            True
            if independent_sam2_success
            else (
                self._task_completed
                if self.config.staged_completion_enabled
                else (
                    self.config.decision_mode == "value"
                    and self._value_state == "likely_complete"
                )
            )
        )
        sam2_required = self._placement is not None
        sam2_complete = (
            not sam2_required
            or (
                self._placement is not None
                and self._placement.monitor.state == "success"
            )
        )
        if not (vlac_complete and sam2_complete):
            self._completion_candidate_since = None
            return
        if self._completion_candidate_since is None:
            self._completion_candidate_since = now
            return
        if now - self._completion_candidate_since < self.recovery_completion_confirm_s:
            return
        self._completion_confirmed = True
        self._intervention_events.clear()

    def submit(self, frame: np.ndarray, now: float) -> None:
        if self._previous is not None and now - self._previous_t < self.config.sample_interval_s:
            return
        # One copy only at the sampling rate. The producer may reuse camera buffers.
        current = np.array(frame, copy=True, order="C")
        if self._first is None:
            self._first = current
        if self._previous is not None:
            self._sample_id += 1
            _put_latest(self._jobs, {
                "generation": self._generation, "sample_id": self._sample_id,
                "episode_id": self._episode_id,
                "timestamp": now, "pair_start": self._previous_t,
                "first": self._first, "previous": self._previous, "current": current,
            })
        self._previous, self._previous_t = current, now

    def poll_results(self, now: float) -> None:
        while True:
            try:
                result = self._results.get_nowait()
            except queue.Empty:
                return
            if result["generation"] != self._generation:
                continue
            age = now - result["timestamp"]
            if self.config.decision_mode == "value":
                self._poll_value(result, now, age)
                continue
            if age > self.config.max_result_age_s or result["type"] != "score":
                self._reset_evidence()
                self._warn(f"本次评分不可用或已过期 (age={age:.1f}s): {result.get('error', '')}", now)
                continue
            score = float(result["score"])
            if not math.isfinite(score) or not -100 <= score <= 100:
                self._reset_evidence()
                self._warn("模型返回无效分数，忽略本次判断。", now)
                continue
            if self._last_score_t is not None and result["timestamp"] - self._last_score_t > self.config.max_result_age_s:
                self._reset_evidence()
            # Count each sampled frame pair once. A repeated/out-of-order reply
            # must not supply extra evidence for an alert.
            if self._last_score_t is not None and result["timestamp"] <= self._last_score_t:
                continue
            self._last_score_t = result["timestamp"]
            self._negative_streak = self._negative_streak + 1 if score <= self.config.negative_score_threshold else 0
            self._score_history.append((result["timestamp"], score))
            # Use capture times, not queue delivery times; the window is (t-W, t].
            while self._score_history and self._score_history[0][0] <= result["timestamp"] - self.config.window_s:
                self._score_history.popleft()
            window_scores = [value for _, value in self._score_history]
            negative_count = sum(value <= self.config.negative_score_threshold for value in window_scores)
            window_sum = math.fsum(window_scores)
            if self.config.log_scores:
                LOGGER.debug("VLAC score=%+.2f, pair_dt=%.2fs, age=%.2fs, negative_streak=%d, "
                             "window_negatives=%d/%d, window_sum=%+.2f, mode=%s",
                             score, result["timestamp"] - result["pair_start"], age, self._negative_streak,
                             negative_count, len(window_scores), window_sum, self.config.decision_mode)
            if self.config.decision_mode == "window":
                needs_help = (negative_count >= self.config.window_negative_count
                              and window_sum <= self.config.window_score_threshold)
                reason = (f"最近 {self.config.window_s:g} 秒内 {negative_count} 次负进展，"
                          f"窗口总分={window_sum:+.2f}，当前 score={score:+.2f}")
            else:
                needs_help = self._negative_streak >= self.config.consecutive_negative
                reason = f"连续 {self._negative_streak} 次判断任务进展倒退 (score={score:+.2f})"
            if needs_help and now - self._last_alert_t >= self.config.alert_cooldown_s:
                self._last_alert_t = now
                self._queue_intervention("vlac", "negative_progress", reason, now)

    def _poll_value(self, result: dict, now: float, age: float) -> None:
        if age < 0 or age > self.config.max_result_age_s or result["type"] != "value":
            self._reset_evidence()
            self._warn(f"完成度结果无效或过期 (age={age:.1f}s)，重新积累观察证据。", now)
            return
        if self.config.staged_completion_enabled:
            self._poll_staged_value(result, now)
            return

        # Single-stage detection follows 0f9edbd. Stage completion criteria must
        # stay in the staged branch; only likely_complete can trigger SAM2 here.
        decision = self._value_monitor.update(result)
        if decision.state == "ignored":
            return
        if decision.state == "unknown":
            self._warn("VLAC 无法解析 value，清除证据并重新观察。", now)
        if self.config.log_scores:
            LOGGER.debug("VLAC value=%s, smooth_value=%s, state=%s, age=%.2fs, infer=%.2fs",
                         result.get("value"), decision.value, decision.state,
                         age, result.get("inference_s", 0.0))
        if decision.state == "likely_complete" and self._value_state != "likely_complete":
            LOGGER.info("VLAC：value 持续较高，疑似完成；暂停停滞提示并继续观察，尚未核验最终结果正确性。")
        if decision.state == "likely_complete" and self._placement is not None:
            self._placement.trigger(now)
        self._value_state = decision.state
        if self._is_independent_sam2_success():
            # Ring-on-peg SAM2 has independently confirmed completion; suppress
            # subsequent VLAC stagnation alerts on the stationary completed scene.
            return
        for kind, reason in decision.reasons:
            if now - self._alert_times.get(kind, float("-inf")) >= self.config.alert_cooldown_s:
                self._alert_times[kind] = now
                self._queue_intervention("vlac", kind, reason, now)

    def _poll_staged_value(self, result: dict, now: float) -> None:
        """Strict Robometer-style stage sequencing using VLAC stage values."""
        if self._task_completed:
            # A stationary final scene is the expected post-completion state.
            # Do not feed it back into stall/regression/timeout monitoring.
            return
        timestamp = float(result["timestamp"])
        result_stage = int(result.get("completion_stage", 1))
        if result_stage not in (1, 2):
            self._warn(f"VLAC returned unsupported staged result {result_stage}", now)
            return

        if result_stage != self._completion_stage:
            self._completion_stage = result_stage
            self._value_monitor.reset()
            self._value_state = None
            self._staged_progress_history.clear()
            self._staged_regression_conditions.clear()
            if result_stage == 2:
                self._stage2_started_at = timestamp
                self._stage2_value_window.clear()
                self._stage2_success_timestamps.clear()

        self._stage1_events = dict(
            result.get("stage1_events", self._stage1_events)
        )
        worker_stage1_latched = bool(result.get("stage1_latched", False))
        if (
            worker_stage1_latched
            and not self._stage1_timed_out
            and not self._stage1_latched
        ):
            self._stage1_latched = True
            self._stage_status[0] = "completed"
            self._stage1_completed_at = timestamp
            LOGGER.debug("VLAC staged: Stage 1 completed.")

        raw_progress = (
            result.get("stage1_value")
            if result_stage == 1 and result.get("stage1_value") is not None
            else result.get("value")
        )
        if (
            isinstance(raw_progress, bool)
            or not isinstance(raw_progress, (int, float))
            or not math.isfinite(raw_progress)
            or not 0 <= raw_progress <= 100
        ):
            self._warn("VLAC 无法解析当前阶段的 value，清除阶段证据。", now)
            self._staged_progress_history.clear()
            self._staged_regression_conditions.clear()
            return
        progress = float(raw_progress) / 100.0
        self._staged_progress_history.append((timestamp, progress))
        while (
            self._staged_progress_history
            and self._staged_progress_history[0][0]
            < timestamp - self.config.stall_window_s
        ):
            self._staged_progress_history.popleft()

        if result_stage == 1:
            self._update_stage1_skip_probe(result, now)
            if self._stage1_started_at is None:
                self._stage1_started_at = timestamp
            if (
                not self._stage1_latched
                and timestamp - self._stage1_started_at
                >= self.config.stage1_timeout_s
            ):
                if self.config.stage1_timeout_rejects_latch:
                    self._stage1_timed_out = True
                self._alert(
                    "stage1_timeout",
                    "Stage 1 超过阶段时限仍未完成，需要人工干预。",
                    now,
                )
        else:
            if not self._stage1_latched:
                self._warn(
                    "VLAC 已进入 Stage 2，但 Stage 1 尚未完成；"
                    "最终任务不能判定为成功。",
                    now,
                )
                self._stage2_value_window.clear()
                self._stage2_success_timestamps.clear()
                return
            self._update_stage2_completion(
                raw_value=float(result.get("value", 0.0)),
                timestamp=timestamp,
            )
            if (
                self._stage1_latched
                and not self._task_completed
                and self._stage2_started_at is not None
                and timestamp - self._stage2_started_at
                >= self.config.stage2_timeout_s
            ):
                self._alert(
                    "stage2_timeout",
                    "Stage 1 已完成，但 Stage 2 超过阶段时限仍未完成，需要人工干预。",
                    now,
                )

        elapsed = timestamp - (
            self._stage1_started_at
            if result_stage == 1 and self._stage1_started_at is not None
            else (self._stage2_started_at or timestamp)
        )
        if elapsed >= self.config.startup_grace_s and len(self._staged_progress_history) >= 2:
            earliest_time = self._staged_progress_history[0][0]
            earliest_progress = next(
                progress
                for stamp, progress in self._staged_progress_history
                if stamp >= earliest_time
            )
            gain = progress - earliest_progress
            coverage = timestamp - earliest_time
            stall = (
                coverage >= self.config.stall_window_s - self.config.sample_interval_s
                and len(self._staged_progress_history) >= self.config.stall_min_samples
                and gain < self.config.value_min_progress / 100.0
            )
            if self._staged_condition_confirmed(
                "stall",
                stall,
                timestamp,
                self.config.stall_confirm_s,
                self.config.staged_stall_confirm_samples,
            ):
                self._alert(
                    "stalled",
                    f"Stage {result_stage} 长期无明显进展 "
                    f"(progress={progress:.3f}, gain={gain:+.3f})。",
                    now,
                )

            recent = [
                value
                for stamp, value in self._staged_progress_history
                if stamp >= timestamp - self.config.staged_regression_window_s
            ]
            regression = bool(recent) and progress - max(recent) <= -self.config.staged_regression_delta
            if self._staged_condition_confirmed(
                "regression",
                regression,
                timestamp,
                self.config.staged_regression_confirm_s,
                self.config.staged_regression_confirm_samples,
            ):
                self._alert(
                    "regressed",
                    f"Stage {result_stage} 进展明显回退 "
                    f"(progress={progress:.3f})。",
                    now,
                )

        if self.config.log_scores:
            LOGGER.debug(
                "VLAC staged stage=%d progress=%.3f success_threshold=%.2f "
                "stage1_latched=%s task_completed=%s",
                result_stage,
                progress,
                (
                    self.config.stage1_event_value_threshold / 100.0
                    if result_stage == 1
                    else self.config.stage2_completion_threshold / 100.0
                ),
                self._stage1_latched,
                self._task_completed,
            )

    def _update_stage2_completion(self, raw_value: float, timestamp: float) -> None:
        threshold = self.config.stage2_completion_threshold
        if raw_value < threshold:
            self._stage2_value_window.clear()
            self._stage2_success_timestamps.clear()
            return
        self._stage2_value_window.append(raw_value)
        self._stage2_success_timestamps.append(timestamp)
        if (
            len(self._stage2_value_window) >= self.config.stage2_completion_samples
            and self._stage2_success_timestamps[-1]
            - self._stage2_success_timestamps[0]
            >= self.config.staged_success_confirm_s
        ):
            self._stage_status[1] = "completed"
            if not self._task_completed:
                LOGGER.info(
                    "VLAC staged: Stage 2 completed after confirmed Stage 1; "
                    "predicted episode success."
                )
            self._task_completed = True

    def _update_stage1_skip_probe(self, result: dict, now: float) -> None:
        timestamp = float(result["timestamp"])
        final_probe_value = result.get("final_probe_value")
        if (
            isinstance(final_probe_value, (int, float))
            and not isinstance(final_probe_value, bool)
            and final_probe_value >= self.config.skip_stage_value_threshold
            and not self._stage1_latched
        ):
            self._skip_stage_probe_count += 1
            if self._skip_stage_probe_started_at is None:
                self._skip_stage_probe_started_at = timestamp
        else:
            self._skip_stage_probe_count = 0
            self._skip_stage_probe_started_at = None
            return
        if (
            self._skip_stage_probe_count >= self.config.skip_stage_confirm_samples
            and self._skip_stage_probe_started_at is not None
            and timestamp - self._skip_stage_probe_started_at
            >= self.config.skip_stage_confirm_s
        ):
            self._alert(
                "stage_skipped",
                "Stage 1 尚未完成，但最终杯子状态持续接近完成；"
                "疑似跳过倒水阶段，需要人工干预。",
                now,
            )

    def _staged_condition_confirmed(
        self,
        key: str,
        condition: bool,
        timestamp: float,
        duration: float,
        samples: int,
    ) -> bool:
        if not condition:
            self._staged_regression_conditions.pop(key, None)
            return False
        since, count = self._staged_regression_conditions.get(
            key, (timestamp, 0)
        )
        self._staged_regression_conditions[key] = (since, count + 1)
        return count + 1 >= samples and timestamp - since >= duration

    def _alert(self, kind: str, reason: str, now: float) -> None:
        if now - self._alert_times.get(kind, float("-inf")) >= self.config.alert_cooldown_s:
            self._alert_times[kind] = now
            self._queue_intervention("vlac", kind, reason, now)

    def _queue_intervention(self, source: str, kind: str, reason: str, now: float) -> None:
        """Log and publish one detector decision for the Recovery VLM path."""
        persistent_tracking_loss = source == "sam2" and kind == "placement_tracking_lost"
        if persistent_tracking_loss:
            LOGGER.warning(
                "SAM2 跟踪持续丢失：%s；请求 VLM 复核，但不直接判定物体放置失败。",
                reason,
            )
            log_message = f"SAM2 persistent tracking warning: {reason}"
        else:
            log_message = f"需要人工干预：{source.upper()} {reason}"
            LOGGER.warning("%s。", log_message)
        self._intervention_events.append({
            "source": source,
            "kind": kind,
            "reason": reason,
            # The placement verifier emits this event only after its localization
            # timeout. Short tracking interruptions do not produce it.
            "persistent": persistent_tracking_loss,
            "log": f"{log_message}。",
            "timestamp": now,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "episode_id": self._episode_id,
        })

    def _warn(self, message: str, now: float) -> None:
        if now - self._last_warning_t >= 10.0:
            LOGGER.warning("VLAC: %s", message)
            self._last_warning_t = now

    def _send(self, payload: dict) -> None:
        data = (json.dumps(payload, allow_nan=False) + "\n").encode()
        view = memoryview(data)
        deadline = time.monotonic() + self.config.inference_timeout_s
        while view:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([], [self._process.stdin], [], remaining)[1]:
                raise TimeoutError("VLAC worker did not accept the frame in time")
            try:
                written = os.write(self._process.stdin.fileno(), view[:65536])
            except BlockingIOError:
                continue
            if not written:
                raise BrokenPipeError("VLAC worker stdin closed")
            view = view[written:]

    def _receive(self, timeout: float) -> dict:
        deadline = time.monotonic() + timeout
        while b"\n" not in self._read_buffer:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([self._process.stdout], [], [], remaining)[0]:
                raise TimeoutError(f"VLAC worker did not respond within {timeout}s")
            chunk = os.read(self._process.stdout.fileno(), 65536)
            if not chunk:
                raise RuntimeError(f"VLAC worker exited (code={self._process.poll()})")
            self._read_buffer += chunk
            if len(self._read_buffer) > 1024 * 1024:
                raise ValueError("VLAC protocol response too large")
        line, self._read_buffer = self._read_buffer.split(b"\n", 1)
        return json.loads(line)

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                try:
                    job = self._jobs.get(timeout=0.2)
                except queue.Empty:
                    if self._process.poll() is not None:
                        raise RuntimeError(f"Worker exited (code={self._process.returncode})")
                    continue
                if time.monotonic() - job["timestamp"] > self.config.max_result_age_s:
                    continue
                payload = dict(job)
                for key in ("first", "previous", "current"):
                    frame = job[key]
                    payload[key] = {"shape": frame.shape, "data": base64.b64encode(frame.tobytes()).decode("ascii")}
                self._send(payload)
                result = self._receive(self.config.inference_timeout_s)
                if result.get("type") == "error":
                    raise RuntimeError(result["error"])
                expected = "value" if self.config.decision_mode == "value" else "score"
                if result.get("type") not in {expected, "invalid"} or any(
                    result.get(key) != job[key] for key in ("generation", "sample_id", "timestamp", "pair_start")
                ):
                    raise ValueError("Mismatched VLAC response")
                _put_latest(self._results, result)
        except Exception as exc:
            if not self._stop.is_set():
                self._failure = f"{type(exc).__name__}: {exc}"
                if self._process.poll() is None:
                    self._process.terminate()
