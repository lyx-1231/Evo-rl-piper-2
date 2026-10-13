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
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

LOGGER = logging.getLogger(__name__)


@dataclass
class VLACInterventionConfig:
    enable: bool = False
    python_executable: str = "/home/zhiyu/miniconda3/envs/vlac/bin/python"
    vlac_root: str = "/home/zhiyu/project/VLAC"
    model_path: str = "/home/zhiyu/project/VLAC/models/VLAC"
    model_type: str = "internvl2"
    device_map: str = "cuda:0"
    camera_key: str = "head"
    task: str | None = None  # Defaults to dataset.single_task.
    reference_video: str = (
        "/home/zhiyu/project/Evo-RL/datas/eval_t1/videos/chunk-000/"
        "observation.images.head/episode_000004.mp4"
    )
    reference_frames: int = 6
    sample_interval_s: float = 1.0
    decision_mode: str = "window"  # "consecutive" retains the original decision rule.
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
        if self.decision_mode not in {"window", "consecutive"}:
            raise ValueError("vlac.decision_mode must be 'window' or 'consecutive'.")
        if self.window_negative_count < 1:
            raise ValueError("vlac.window_negative_count must be >= 1.")
        if not math.isfinite(self.window_score_threshold) or self.window_score_threshold >= 0:
            raise ValueError("vlac.window_score_threshold must be finite and < 0.")
        if not math.isfinite(self.alert_cooldown_s) or self.alert_cooldown_s < 0:
            raise ValueError("vlac.alert_cooldown_s must be finite and >= 0.")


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

    def __init__(self, config: VLACInterventionConfig, task: str):
        self.config = config
        self.task = config.task or task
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
        LOGGER.info("Loading VLAC in its own environment; worker log: %s", self.log_path)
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
            self._thread = threading.Thread(target=self._run, name="vlac-ipc", daemon=True)
            self._thread.start()
            LOGGER.info("VLAC ready: reference_frames=%s, camera=%s (shared observation).",
                        ready["reference_frames"], self.config.camera_key)
            LOGGER.info("VLAC decision_mode=%s, window_s=%.1f, window_negative_count=%d, window_score_threshold=%.1f",
                        self.config.decision_mode, self.config.window_s,
                        self.config.window_negative_count, self.config.window_score_threshold)
        except BaseException as exc:
            self.close()
            if isinstance(exc, Exception):
                raise RuntimeError(f"VLAC startup failed: {exc}. See {self.log_path}") from exc
            raise

    def close(self) -> None:
        self._stop.set()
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

    def _invalidate(self) -> None:
        # In-flight jobs cannot be cancelled inside GPU inference. A generation
        # tag prevents them from affecting another episode or control mode.
        self._generation += 1
        self._previous = None
        self._reset_evidence()
        self._last_alert_t = float("-inf")
        try:
            self._jobs.get_nowait()
        except queue.Empty:
            pass

    def _reset_evidence(self) -> None:
        self._negative_streak = 0
        self._score_history.clear()
        self._last_score_t = None

    def begin_episode(self) -> None:
        self._invalidate()
        self._first = None
        self._active = False

    def end_episode(self) -> None:
        self._invalidate()
        self._active = False

    def update(self, observation: dict, *, policy_active: bool) -> None:
        if self._failure is not None:
            if not self._failure_reported:
                LOGGER.error("VLAC 检测不可用：%s；详见 %s", self._failure, self.log_path)
                self._failure_reported = True
            return
        if policy_active != self._active:
            self._invalidate()
            self._active = policy_active
        if not policy_active:
            return
        now = time.monotonic()
        frame = observation.get(self.config.camera_key)
        if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[-1] != 3 or frame.dtype != np.uint8:
            self._invalidate()
            self._warn("缺少有效的 RGB uint8 相机帧，暂停本次判断。", now)
            return
        self.submit(frame, now)
        self.poll_results(now)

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
                LOGGER.info("VLAC score=%+.2f, pair_dt=%.2fs, age=%.2fs, negative_streak=%d, "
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
                LOGGER.warning("需要人工干预：VLAC %s。", reason)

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
                if result.get("type") not in {"score", "invalid"} or any(
                    result.get(key) != job[key] for key in ("generation", "sample_id", "timestamp", "pair_start")
                ):
                    raise ValueError("Mismatched VLAC response")
                _put_latest(self._results, result)
        except Exception as exc:
            if not self._stop.is_set():
                self._failure = f"{type(exc).__name__}: {exc}"
                if self._process.poll() is None:
                    self._process.terminate()
