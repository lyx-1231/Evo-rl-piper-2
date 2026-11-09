"""Non-blocking Robometer monitor for single-stage and sequential multi-stage rollouts."""

from __future__ import annotations

import io
import json
import logging
import math
import queue
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from lerobot.scripts.robometer_progress_monitor import (
    RobometerDecision,
    RobometerProgressMonitor,
)

LOGGER = logging.getLogger(__name__)


@dataclass
class RobometerInterventionConfig:
    enable: bool = False
    server_url: str = "http://127.0.0.1:8000"
    camera_key: str = "head"
    task: str | None = None
    stages: list[str] = field(default_factory=list)

    sample_interval_s: float = 1.0
    window_size: int = 8
    stage_success_threshold: float = 0.6
    stage_success_confirm_samples: int = 2
    stage_success_confirm_s: float = 1.0
    stage_timeout_s: float = 60.0

    startup_grace_s: float = 10.0
    progress_smoothing_samples: int = 3
    progress_trend_s: float = 2.0
    stall_window_s: float = 20.0
    stall_confirm_s: float = 5.0
    stall_confirm_samples: int = 3
    stall_min_samples: int = 10
    stall_min_progress: float = 0.05
    regression_window_s: float = 4.0
    regression_delta: float = 0.15
    regression_confirm_s: float = 2.0
    regression_confirm_samples: int = 2

    skip_stage_probe_interval_s: float = 5.0
    skip_stage_success_threshold: float = 0.7
    skip_stage_confirm_samples: int = 2
    skip_stage_confirm_s: float = 2.0

    max_result_age_s: float = 5.0
    request_timeout_s: float = 30.0
    alert_cooldown_s: float = 10.0
    warning_cooldown_s: float = 5.0
    log_scores: bool = True

    def __post_init__(self) -> None:
        if self.camera_key != "head":
            raise ValueError("Robometer monitoring currently supports only camera_key='head'")
        if self.window_size < 2:
            raise ValueError("robometer.window_size must be >= 2")
        for name in (
            "sample_interval_s",
            "startup_grace_s",
            "progress_trend_s",
            "stall_window_s",
            "stall_confirm_s",
            "regression_window_s",
            "regression_confirm_s",
            "stage_timeout_s",
            "max_result_age_s",
            "request_timeout_s",
            "alert_cooldown_s",
            "warning_cooldown_s",
            "skip_stage_probe_interval_s",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"robometer.{name} must be positive and finite")
        for name in (
            "stage_success_threshold",
            "skip_stage_success_threshold",
        ):
            value = getattr(self, name)
            if not 0 <= value <= 1:
                raise ValueError(f"robometer.{name} must be in [0, 1]")
        if not 0 < self.stall_min_progress <= 1:
            raise ValueError("robometer.stall_min_progress must be in (0, 1]")
        if not 0 < self.regression_delta <= 1:
            raise ValueError("robometer.regression_delta must be in (0, 1]")
        if self.progress_smoothing_samples < 3 or self.progress_smoothing_samples % 2 != 1:
            raise ValueError("robometer.progress_smoothing_samples must be odd and >= 3")
        for name in (
            "stage_success_confirm_samples",
            "stall_confirm_samples",
            "stall_min_samples",
            "regression_confirm_samples",
            "skip_stage_confirm_samples",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"robometer.{name} must be >= 1")
        if self.stall_window_s <= 2 * self.progress_trend_s:
            raise ValueError("robometer.stall_window_s must exceed 2 * progress_trend_s")
        if self.stages and any(not stage.strip() for stage in self.stages):
            raise ValueError("robometer.stages must not contain empty instructions")


def _put_latest(target: queue.Queue, value: Any) -> None:
    try:
        target.put_nowait(value)
    except queue.Full:
        try:
            target.get_nowait()
        except queue.Empty:
            pass
        target.put_nowait(value)


class RobometerInterventionDetector:
    """Sampling and stage state machine; HTTP inference runs in a background thread."""

    def __init__(
        self,
        config: RobometerInterventionConfig,
        task: str,
        event_callback: Callable[[dict], None] | None = None,
    ):
        self.config = config
        self.task = config.task or task
        self._event_callback = event_callback
        instructions = config.stages or [self.task]
        if any(not instruction or not instruction.strip() for instruction in instructions):
            raise ValueError("Robometer requires a non-empty task description")
        self.stage_instructions = [instruction.strip() for instruction in instructions]
        self._jobs: queue.Queue = queue.Queue(maxsize=1)
        self._results: queue.Queue = queue.Queue(maxsize=16)
        self._stop = threading.Event()
        self._inflight = threading.Event()
        self._thread: threading.Thread | None = None
        self._failure: str | None = None
        self._failure_reported = False

        self._generation = 0
        self._episode_id = 0
        self._active = False
        self._frames: deque[np.ndarray] = deque(maxlen=config.window_size)
        self._last_frame_t: float | None = None
        self._last_probe_t = float("-inf")
        self._monitor = RobometerProgressMonitor(config)
        self._active_stage = 0
        self._stage_started_at: float | None = None
        self._task_completed = False
        self._stage_status = ["pending" for _ in self.stage_instructions]
        self._last_alert_t: dict[str, float] = {}
        self._last_warning_t = float("-inf")
        self._value_state: str | None = None
        self._skip_count = 0
        self._skip_started_at: float | None = None

    def start(self) -> None:
        import requests

        try:
            response = requests.get(
                self.config.server_url.rstrip("/") + "/health",
                timeout=min(self.config.request_timeout_s, 5.0),
            )
            response.raise_for_status()
        except Exception as exc:
            raise RuntimeError(
                f"Robometer service is unavailable at {self.config.server_url}: {exc}"
            ) from exc
        self._thread = threading.Thread(
            target=self._run_worker,
            name="robometer-http",
            daemon=True,
        )
        self._thread.start()
        LOGGER.info(
            "Robometer monitoring ready: server=%s camera=%s stages=%d window=%d",
            self.config.server_url,
            self.config.camera_key,
            len(self.stage_instructions),
            self.config.window_size,
        )

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3)

    def flush(self, timeout_s: float) -> bool:
        """Wait for queued and in-flight inference results without blocking the robot loop."""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            now = time.monotonic()
            self.poll_results(now)
            if self._jobs.empty() and self._results.empty() and not self._inflight.is_set():
                return True
            time.sleep(0.05)
        return False

    def _invalidate(self) -> None:
        self._generation += 1
        self._frames.clear()
        self._last_frame_t = None
        self._monitor.reset()
        self._last_probe_t = float("-inf")
        self._skip_count = 0
        self._skip_started_at = None
        try:
            self._jobs.get_nowait()
        except queue.Empty:
            pass

    def begin_episode(self) -> None:
        self._invalidate()
        self._episode_id += 1
        self._active = False
        self._active_stage = 0
        self._stage_started_at = None
        self._task_completed = False
        self._stage_status = ["pending" for _ in self.stage_instructions]
        self._last_alert_t.clear()
        self._value_state = None

    def end_episode(self) -> None:
        for index in range(len(self._stage_status)):
            if self._stage_status[index] == "completed":
                continue
            self._stage_status[index] = (
                "failed" if index == self._active_stage else "not_reached"
            )
        predicted_success = self._task_completed and all(
            status == "completed" for status in self._stage_status
        )
        LOGGER.info(
            "Robometer episode summary: episode=%d predicted_success=%s stages=%s",
            self._episode_id,
            predicted_success,
            self._stage_status,
        )
        self._emit_event(
            "episode_summary",
            timestamp=time.monotonic(),
            predicted_success=predicted_success,
            stages=list(self._stage_status),
        )
        self._invalidate()
        self._active = False

    def update(
        self,
        observation: dict,
        *,
        policy_active: bool,
        now: float | None = None,
    ) -> None:
        if self._failure is not None:
            if not self._failure_reported:
                LOGGER.error("Robometer monitoring unavailable: %s", self._failure)
                self._failure_reported = True
            return
        if policy_active != self._active:
            self._invalidate()
            self._active = policy_active
        if not policy_active:
            return

        now = time.monotonic() if now is None else now
        frame = observation.get(self.config.camera_key)
        if (
            not isinstance(frame, np.ndarray)
            or frame.ndim != 3
            or frame.shape[-1] != 3
            or frame.dtype != np.uint8
        ):
            self._invalidate()
            self._warn("Missing valid RGB head frame; Robometer evidence reset.", now)
            return

        self.poll_results(now)
        if self._task_completed:
            return
        if self._stage_started_at is None:
            self._stage_started_at = now
        if self._last_frame_t is not None and now - self._last_frame_t < self.config.sample_interval_s:
            return
        self._last_frame_t = now
        self._frames.append(np.array(frame, copy=True, order="C"))
        if len(self._frames) < self.config.window_size:
            return

        frames = np.stack(self._frames, axis=0)
        active = self._active_stage
        if (
            len(self.stage_instructions) > 1
            and active < len(self.stage_instructions) - 1
            and now - self._last_probe_t >= self.config.skip_stage_probe_interval_s
        ):
            self._last_probe_t = now
            kind = "skip_probe"
            stage_index = len(self.stage_instructions) - 1
        else:
            kind = "active"
            stage_index = active
        self._submit(
            frames=frames,
            now=now,
            kind=kind,
            stage_index=stage_index,
        )

    def _submit(
        self,
        *,
        frames: np.ndarray,
        now: float,
        kind: str,
        stage_index: int,
    ) -> None:
        _put_latest(
            self._jobs,
            {
                "generation": self._generation,
                "episode_id": self._episode_id,
                "kind": kind,
                "stage_index": stage_index,
                "instruction": self.stage_instructions[stage_index],
                "timestamp": now,
                "frames": frames,
            },
        )

    def _run_worker(self) -> None:
        import requests

        while not self._stop.is_set():
            try:
                job = self._jobs.get(timeout=0.2)
            except queue.Empty:
                continue
            started = time.monotonic()
            self._inflight.set()
            try:
                files, data = _build_multipart(job)
                response = requests.post(
                    self.config.server_url.rstrip("/") + "/evaluate_batch_npy",
                    files=files,
                    data=data,
                    timeout=self.config.request_timeout_s,
                )
                response.raise_for_status()
                payload = response.json()
                progress_values = payload["outputs_progress"]["progress_pred"][0]
                success_values = payload["outputs_success"]["success_probs"][0]
                if not progress_values or not success_values:
                    raise ValueError("Robometer returned an empty score sequence")
                result = {
                    **{key: value for key, value in job.items() if key != "frames"},
                    "type": "score",
                    "progress": float(progress_values[-1]),
                    "success": float(success_values[-1]),
                    "inference_s": time.monotonic() - started,
                }
            except Exception as exc:
                result = {
                    **{key: value for key, value in job.items() if key != "frames"},
                    "type": "error",
                    "error": str(exc),
                    "inference_s": time.monotonic() - started,
                }
            _put_latest(self._results, result)
            self._inflight.clear()

    def poll_results(self, now: float) -> None:
        while True:
            try:
                result = self._results.get_nowait()
            except queue.Empty:
                return
            if result["generation"] != self._generation:
                continue
            age = now - result["timestamp"]
            if result["type"] != "score" or age < 0 or age > self.config.max_result_age_s:
                if result["kind"] == "skip_probe":
                    self._skip_count = 0
                    self._skip_started_at = None
                else:
                    self._monitor.reset()
                self._warn(
                    f"Robometer result unavailable or stale (age={age:.1f}s): "
                    f"{result.get('error', '')}",
                    now,
                )
                continue
            if result["kind"] == "skip_probe":
                self._poll_skip_probe(result)
                continue
            if result["stage_index"] != self._active_stage:
                continue
            decision = self._monitor.update(
                timestamp=float(result["timestamp"]),
                progress=float(result["progress"]),
                success=float(result["success"]),
            )
            self._handle_active_decision(decision, result, now)

    def _handle_active_decision(
        self,
        decision: RobometerDecision,
        result: dict,
        now: float,
    ) -> None:
        if self._task_completed:
            return
        if decision.state == "ignored":
            return
        if self.config.log_scores:
            LOGGER.info(
                "Robometer stage=%d/%d progress=%s success=%s state=%s age=%.2fs infer=%.2fs",
                self._active_stage + 1,
                len(self.stage_instructions),
                f"{decision.progress:.3f}" if decision.progress is not None else "unknown",
                f"{decision.success:.3f}" if decision.success is not None else "unknown",
                decision.state,
                now - result["timestamp"],
                result["inference_s"],
            )
        self._emit_event(
            "score",
            timestamp=float(result["timestamp"]),
            stage=self._active_stage + 1,
            instruction=self.stage_instructions[self._active_stage],
            progress=decision.progress,
            success=decision.success,
            state=decision.state,
            inference_s=result["inference_s"],
            age_s=now - result["timestamp"],
        )
        if decision.completion_confirmed:
            if self._stage_status[self._active_stage] == "completed":
                return
            self._stage_status[self._active_stage] = "completed"
            self._emit_event(
                "stage_completed",
                timestamp=float(result["timestamp"]),
                stage=self._active_stage + 1,
                instruction=self.stage_instructions[self._active_stage],
                progress=decision.progress,
                success=decision.success,
            )
            if self._active_stage == len(self.stage_instructions) - 1:
                if not self._task_completed:
                    LOGGER.info("Robometer: all stages completed; predicted episode success.")
                self._task_completed = True
                return
            LOGGER.info(
                "Robometer: stage %d completed; activating stage %d.",
                self._active_stage + 1,
                self._active_stage + 2,
            )
            self._active_stage += 1
            self._stage_started_at = now
            self._monitor.reset()
            self._skip_count = 0
            self._skip_started_at = None
            return

        for kind, reason in decision.reasons:
            self._alert(kind, reason, now)
        if (
            self._stage_started_at is not None
            and now - self._stage_started_at >= self.config.stage_timeout_s
        ):
            self._alert(
                f"stage_timeout_{self._active_stage}",
                f"Stage {self._active_stage + 1} exceeded {self.config.stage_timeout_s:g}s "
                "without confirmed completion. Human intervention is recommended.",
                now,
            )
        self._value_state = decision.state

    def _poll_skip_probe(self, result: dict) -> None:
        if self._active_stage >= len(self.stage_instructions) - 1:
            return
        timestamp = float(result["timestamp"])
        if float(result["success"]) >= self.config.skip_stage_success_threshold:
            self._skip_count += 1
            if self._skip_started_at is None:
                self._skip_started_at = timestamp
        else:
            self._skip_count = 0
            self._skip_started_at = None
            return
        if (
            self._skip_count >= self.config.skip_stage_confirm_samples
            and timestamp - self._skip_started_at >= self.config.skip_stage_confirm_s
        ):
            self._alert(
                "stage_skipped",
                f"Final stage appears complete while stage {self._active_stage + 1} "
                "is not complete. Possible skipped stage.",
                time.monotonic(),
            )

    def _alert(self, kind: str, reason: str, now: float) -> None:
        if now - self._last_alert_t.get(kind, float("-inf")) < self.config.alert_cooldown_s:
            return
        self._last_alert_t[kind] = now
        LOGGER.warning("Human intervention recommended: %s", reason)
        self._emit_event(
            "intervention",
            timestamp=now,
            kind=kind,
            reason=reason,
            stage=self._active_stage + 1,
            instruction=self.stage_instructions[self._active_stage],
        )

    def _warn(self, message: str, now: float) -> None:
        if now - self._last_warning_t < self.config.warning_cooldown_s:
            return
        self._last_warning_t = now
        LOGGER.warning(message)

    def _emit_event(self, event: str, **fields) -> None:
        if self._event_callback is None:
            return
        payload = {
            "event": event,
            "episode_id": self._episode_id,
            **fields,
        }
        try:
            self._event_callback(payload)
        except Exception:
            LOGGER.exception("Robometer event callback failed")


def _build_multipart(job: dict) -> tuple[dict, dict[str, str]]:
    frames = job["frames"]
    file_key = "sample_0_trajectory_frames"
    buffer = io.BytesIO()
    np.save(buffer, frames)
    buffer.seek(0)
    sample = {
        "sample_type": "progress",
        "trajectory": {
            "frames": {"__numpy_file__": file_key},
            "frames_shape": list(frames.shape),
            "task": job["instruction"],
            "id": (
                f"episode_{job['episode_id']}_stage_{job['stage_index'] + 1}"
            ),
            "metadata": {
                "episode_id": job["episode_id"],
                "stage": job["stage_index"] + 1,
                "capture_timestamp": job["timestamp"],
            },
            "video_embeddings": None,
        },
    }
    files = {
        file_key: (
            "sample_0_trajectory_frames.npy",
            buffer,
            "application/octet-stream",
        )
    }
    data = {"sample_0": json.dumps(sample), "use_frame_steps": "false"}
    return files, data
