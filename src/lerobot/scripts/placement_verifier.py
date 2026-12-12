"""Asynchronous placement verification using an isolated Grounded SAM 2 environment."""

from __future__ import annotations

import base64
from collections import deque
from dataclasses import asdict, dataclass
import json
import logging
import math
import os
from pathlib import Path
import queue
import select
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np


LOGGER = logging.getLogger(__name__)


@dataclass
class PlacementConfig:
    enable: bool = False
    python_executable: str = ""
    grounded_sam_root: str = ""
    worker_path: str = ""
    device: str = "cuda:0"
    source_query: str = "kettle"
    target_query: str = "green plate"
    base_query: str = "white rectangular base"
    relation: str = "center_distance"
    distance_metric: str = "relative"
    center_distance_threshold_px: float = 12.0
    center_distance_ratio_threshold: float = 0.38
    ring_center_tolerance_px: float = 10.0
    ring_min_depth: float = 0.20
    ring_seat_tolerance_px: float = 8.0
    ring_max_seat_clearance_px: float = 50.0
    ring_max_width_scale: float = 2.0
    ring_max_area_scale: float = 3.0
    ring_track_max_center_jump_scale: float = 1.5
    ring_track_min_iou: float = 0.10
    ring_track_max_aspect_change: float = 1.75
    ring_reacquire_max_prev_distance_scale: float = 6.0
    ring_reacquire_max_peg_distance_scale: float = 4.0
    ring_min_blue_fraction: float = 0.20
    ring_stability_px: float = 8.0
    redetect_interval_s: float = 2.0
    localization_timeout_s: float = 3.0
    dino_config: str = "grounding_dino/groundingdino/config/GroundingDINO_SwinT_OGC.py"
    dino_checkpoint: str = "gdino_checkpoints/groundingdino_swint_ogc.pth"
    sam_config: str = "configs/sam2.1/sam2.1_hiera_s.yaml"
    sam_checkpoint: str = "checkpoints/sam2.1_hiera_small.pt"
    prepare_interval_s: float = 2.0
    sample_interval_s: float = 1.0
    confirm_s: float = 2.0
    confirm_samples: int = 3
    adjustment_grace_s: float = 3.0
    movement_threshold: float = 0.06
    improvement_threshold: float = 0.02
    alert_cooldown_s: float = 5.0
    max_result_age_s: float = 5.0
    startup_timeout_s: float = 120.0
    inference_timeout_s: float = 30.0
    box_threshold: float = 0.30
    text_threshold: float = 0.20
    sam_min_score: float = 0.65
    ambiguity_margin: float = 0.05
    center_pass_threshold: float = 0.20
    center_fail_threshold: float = 0.35
    support_radius_scale: float = 0.98
    min_mask_area: int = 100
    target_min_iou: float = 0.85
    base_band_fraction: float = 0.22
    max_fit_error: float = 0.06
    min_base_arc: float = 0.20
    min_target_arc: float = 0.30
    uncertainty_px: float = 2.0
    debug_dir: str = "outputs/placement_debug"
    log_results: bool = True

    def __post_init__(self):
        if not self.source_query.strip() or not self.target_query.strip():
            raise ValueError("Placement object queries must not be empty")
        if self.relation not in {"center_distance", "centered_on", "inside_on", "ring_on_peg"}:
            raise ValueError("placement.relation must be center_distance or ring_on_peg")
        if self.distance_metric not in {"pixel", "relative"}:
            raise ValueError("placement.distance_metric must be 'pixel' or 'relative'")
        if self.relation == "ring_on_peg" and not self.base_query.strip():
            raise ValueError("placement.base_query must not be empty for ring_on_peg")
        for name in ("prepare_interval_s", "sample_interval_s", "confirm_s", "center_distance_threshold_px",
                     "center_distance_ratio_threshold", "ring_center_tolerance_px", "ring_stability_px",
                     "redetect_interval_s", "localization_timeout_s",
                     "max_result_age_s", "startup_timeout_s", "inference_timeout_s"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"placement.{name} must be positive and finite")
        if not math.isfinite(self.ring_min_depth) or not 0.0 <= self.ring_min_depth < 1.0:
            raise ValueError("placement.ring_min_depth must be in [0, 1)")
        for name in (
            "adjustment_grace_s",
            "alert_cooldown_s",
            "ring_seat_tolerance_px",
            "ring_max_seat_clearance_px",
        ):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"placement.{name} must be nonnegative and finite")
        for name in (
            "ring_max_width_scale",
            "ring_max_area_scale",
            "ring_track_max_center_jump_scale",
            "ring_track_max_aspect_change",
            "ring_reacquire_max_prev_distance_scale",
            "ring_reacquire_max_peg_distance_scale",
        ):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 1.0:
                raise ValueError(f"placement.{name} must be finite and greater than 1")
        if not math.isfinite(self.ring_track_min_iou) or not 0 <= self.ring_track_min_iou < 1:
            raise ValueError("placement.ring_track_min_iou must be in [0, 1)")
        if not math.isfinite(self.ring_min_blue_fraction) or not 0 <= self.ring_min_blue_fraction <= 1:
            raise ValueError("placement.ring_min_blue_fraction must be in [0, 1]")
        for name in ("box_threshold", "text_threshold", "sam_min_score", "ambiguity_margin", "base_band_fraction"):
            if not math.isfinite(getattr(self, name)) or not 0 < getattr(self, name) <= 1:
                raise ValueError(f"placement.{name} must be in (0, 1]")
        if self.confirm_samples < 3 or self.min_mask_area < 12:
            raise ValueError("Require placement.confirm_samples >= 3 and min_mask_area >= 12")


class PlacementMonitor:
    def __init__(self, config):
        self.config = config
        self.reset()

    def reset(self):
        self.triggered_at = None
        self.last_timestamp = None
        self.last_valid_at = None
        self.history = deque()
        self.state = "preparing"

    def trigger(self, now):
        if self.triggered_at is None:
            self.triggered_at = now
            self.last_valid_at = now
            if not (self.config.relation == "ring_on_peg" and self.state == "success"):
                self.state = "verifying"

    def update(self, result):
        if self.config.relation == "ring_on_peg":
            timestamp = result["timestamp"]
            if self.last_timestamp is not None and timestamp <= self.last_timestamp:
                return "ignored"
            if self.last_timestamp is not None and timestamp - self.last_timestamp > self.config.max_result_age_s:
                self.history.clear()
            self.last_timestamp = timestamp
            while self.history and timestamp - self.history[0][0] > self.config.max_result_age_s:
                self.history.popleft()
            allow_failure = self.triggered_at is not None and bool(result.get("verify"))
            return self._update_ring_on_peg(result, timestamp, allow_failure=allow_failure)
        if self.triggered_at is None or not result.get("verify"):
            return self.state
        timestamp = result["timestamp"]
        if self.last_timestamp is not None and timestamp <= self.last_timestamp:
            return "ignored"
        if self.last_timestamp is not None and timestamp - self.last_timestamp > self.config.max_result_age_s:
            self.history.clear()
        self.last_timestamp = timestamp
        while self.history and timestamp - self.history[0][0] > self.config.max_result_age_s:
            self.history.popleft()
        try:
            base = np.asarray(result.get("base_center", []), dtype=float)
            target = np.asarray(result.get("target_center", []), dtype=float)
        except (TypeError, ValueError):
            base, target = np.empty(0), np.empty(0)
        if (base.shape != (2,) or target.shape != (2,) or not np.isfinite(base).all()
                or not np.isfinite(target).all() or timestamp < self.triggered_at):
            self.history.clear()
            self.state = "reacquiring"
            self.check_timeout(timestamp)
            return self.state
        self.last_valid_at = timestamp
        distance = float(np.linalg.norm(base - target))
        result["distance_px"] = distance
        distance_rel = None
        raw_axes = result.get("target_axes")
        raw_rot = result.get("target_rotation")
        if raw_axes is not None and raw_rot is not None:
            try:
                axes = np.asarray(raw_axes, dtype=float)
                rot = np.asarray(raw_rot, dtype=float)
            except (TypeError, ValueError):
                axes, rot = np.empty(0), np.empty(0)
            if (
                axes.shape == (2,)
                and rot.shape == (2, 2)
                and np.isfinite(axes).all()
                and np.isfinite(rot).all()
                and (axes > 0).all()
            ):
                distance_rel = float(np.linalg.norm(((base - target) @ rot) / axes))
        elif "distance_rel" in result and result["distance_rel"] is not None:
            try:
                cand_rel = float(result["distance_rel"])
            except (TypeError, ValueError):
                cand_rel = float("nan")
            if not isinstance(result["distance_rel"], bool) and math.isfinite(cand_rel) and cand_rel >= 0:
                distance_rel = cand_rel
        if distance_rel is not None:
            result["distance_rel"] = distance_rel
        if self.config.distance_metric == "relative":
            if distance_rel is None:
                self.history.clear()
                self.state = "reacquiring"
                self.check_timeout(timestamp)
                return self.state
            verdict = "success" if distance_rel <= self.config.center_distance_ratio_threshold else "fail"
        else:
            verdict = "success" if distance <= self.config.center_distance_threshold_px else "fail"
        result["verdict"] = verdict
        if self.history and self.history[-1][1] != verdict:
            self.history.clear()
        self.history.append((timestamp, verdict))
        while len(self.history) > self.config.confirm_samples and self.history[1][0] <= timestamp - self.config.confirm_s:
            self.history.popleft()
        elapsed = timestamp - self.history[0][0]
        confirmed = len(self.history) >= self.config.confirm_samples and elapsed >= self.config.confirm_s
        if confirmed and verdict == "success":
            self.state = "success"
        elif (confirmed and verdict == "fail"
              and timestamp - self.triggered_at >= self.config.adjustment_grace_s):
            self.state = "fail"
        else:
            self.state = "verifying"
        return self.state

    def _update_ring_on_peg(self, result, timestamp, *, allow_failure: bool = True):
        try:
            ring_center = np.asarray(result.get("ring_center", []), dtype=float)
        except (TypeError, ValueError):
            ring_center = np.empty(0)
        seated = result.get("seated")
        pre_trigger_frame = allow_failure and self.triggered_at is not None and timestamp < self.triggered_at
        if (
            not result.get("valid")
            or not isinstance(seated, bool)
            or ring_center.shape != (2,)
            or not np.isfinite(ring_center).all()
            or pre_trigger_frame
        ):
            self.history.clear()
            if allow_failure:
                self.state = "reacquiring"
                self.check_timeout(timestamp)
            else:
                self.state = "preparing"
            return self.state
        self.last_valid_at = timestamp
        verdict = "success" if seated else "fail"
        result["verdict"] = verdict
        if not allow_failure and verdict != "success":
            # Before VLAC triggers verification, SAM2 may independently confirm
            # completion, but it never raises placement failure.
            self.history.clear()
            self.state = "preparing"
            return self.state
        if self.history and self.history[-1][1] != verdict:
            self.history.clear()
        self.history.append((timestamp, verdict, (float(ring_center[0]), float(ring_center[1]))))
        while (
            len(self.history) > self.config.confirm_samples
            and self.history[1][0] <= timestamp - self.config.confirm_s
        ):
            self.history.popleft()
        elapsed = timestamp - self.history[0][0]
        confirmed = len(self.history) >= self.config.confirm_samples and elapsed >= self.config.confirm_s
        if verdict == "success":
            xs = [entry[2][0] for entry in self.history]
            ys = [entry[2][1] for entry in self.history]
            motion_px = max(max(xs) - min(xs), max(ys) - min(ys))
            result["stable_motion_px"] = float(motion_px)
            if confirmed and motion_px <= self.config.ring_stability_px:
                self.state = "success"
            else:
                self.state = "verifying" if allow_failure else "preparing"
        elif (
            allow_failure
            and confirmed
            and verdict == "fail"
            and timestamp - self.triggered_at >= self.config.adjustment_grace_s
        ):
            self.state = "fail"
        else:
            self.state = "verifying"
        return self.state

    def check_timeout(self, now):
        if self.triggered_at is not None and now - self.last_valid_at >= self.config.localization_timeout_s:
            self.history.clear()
            self.state = "tracking_lost"
        return self.state


def put_latest(target, value):
    try:
        target.put_nowait(value)
    except queue.Full:
        try:
            target.get_nowait()
        except queue.Empty:
            pass
        target.put_nowait(value)


class PlacementVerifier:
    def __init__(self, config, vlac_root):
        self.config = config
        self.worker_path = Path(config.worker_path or Path(vlac_root) / "tools/grounded_placement_worker.py").expanduser()
        self.root = Path(config.grounded_sam_root or Path(vlac_root).parent / "Grounded-SAM-2").expanduser()
        default_python = Path(sys.prefix).parent / "grounded_sam2" / ("python.exe" if os.name == "nt" else "bin/python")
        self.python = Path(config.python_executable or default_python).expanduser()
        self.monitor = PlacementMonitor(config)
        self._jobs = queue.Queue(maxsize=1)
        self._results = queue.Queue(maxsize=16)
        self._stop = threading.Event()
        self._process = None
        self._thread = None
        self._log = None
        self.log_path = None
        self._read_buffer = b""
        self._failure = None
        self._failure_reported = False
        self._generation = 0
        self._episode_id = 0
        self._preserve_target = False
        self._sample_id = 0
        self._last_submission = float("-inf")
        self._last_alert = float("-inf")

    def get_failure_reason(self, kind: str | None = None) -> str:
        source = self.config.source_query.strip().rstrip(".")
        target = self.config.target_query.strip().rstrip(".")
        if str(kind).lower() == "placement_tracking_lost":
            return f"lost localization for {source} or {target}."
        if self.config.relation == "ring_on_peg":
            return f"{source} is not inserted and seated onto {target}."
        return f"{source} is not centered on {target}."

    def start(self):
        if not self.worker_path.is_file() or not self.root.is_dir() or not self.python.is_file():
            raise ValueError("Check vlac.placement Python, grounded_sam_root and worker_path")
        self._log = tempfile.NamedTemporaryFile(prefix="placement-worker-", suffix=".log", delete=False)
        self.log_path = self._log.name
        LOGGER.debug("Loading Grounded SAM 2 in its own environment; log: %s", self.log_path)
        try:
            self._process = subprocess.Popen(
                [str(self.python), "-u", str(self.worker_path.resolve())], cwd=str(self.root.resolve()),
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log, bufsize=0,
                start_new_session=True,
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "TOKENIZERS_PARALLELISM": "false"},
            )
            os.set_blocking(self._process.stdin.fileno(), False)
            payload = {**asdict(self.config), "grounded_sam_root": str(self.root.resolve())}
            if self.config.debug_dir:
                payload["debug_dir"] = str(Path(self.config.debug_dir).expanduser().resolve() / f"run-{os.getpid()}-{time.time_ns()}")
                LOGGER.debug("Placement visual evidence: %s", payload["debug_dir"])
            self._send(payload)
            expected_method = "ring_on_peg" if self.config.relation == "ring_on_peg" else "center_distance"
            ready = self._receive(self.config.startup_timeout_s)
            if (ready.get("type") != "ready" or ready.get("protocol_version") != 2
                    or ready.get("decision_method") != expected_method):
                raise RuntimeError(ready.get("error", "Unsupported placement worker protocol"))
            self._thread = threading.Thread(target=self._run, name="placement-ipc", daemon=True)
            self._thread.start()
            if self.config.relation == "ring_on_peg":
                LOGGER.debug(
                    "Placement ready (ring_on_peg): %s -> %s / %s, center_tol=%.1fpx, min_depth=%.2f, seat_tol=%.1fpx, max_seat=%.1fpx, width_scale=%.2f, area_scale=%.2f, jump_scale=%.2f, min_iou=%.2f, aspect_change=%.2f, reacquire_prev_scale=%.2f, reacquire_peg_scale=%.2f, min_blue=%.2f",
                    self.config.source_query,
                    self.config.target_query,
                    self.config.base_query,
                    self.config.ring_center_tolerance_px,
                    self.config.ring_min_depth,
                    self.config.ring_seat_tolerance_px,
                    self.config.ring_max_seat_clearance_px,
                    self.config.ring_max_width_scale,
                    self.config.ring_max_area_scale,
                    self.config.ring_track_max_center_jump_scale,
                    self.config.ring_track_min_iou,
                    self.config.ring_track_max_aspect_change,
                    self.config.ring_reacquire_max_prev_distance_scale,
                    self.config.ring_reacquire_max_peg_distance_scale,
                    self.config.ring_min_blue_fraction,
                )
            else:
                if self.config.distance_metric == "relative":
                    LOGGER.debug(
                        "Placement ready (relative): %s -> %s, center_distance_ratio_threshold=%.3f; shared RGB frames only",
                        self.config.source_query,
                        self.config.target_query,
                        self.config.center_distance_ratio_threshold,
                    )
                else:
                    LOGGER.debug(
                        "Placement ready (pixel): %s -> %s, center_distance_threshold_px=%.1f; shared RGB frames only",
                        self.config.source_query,
                        self.config.target_query,
                        self.config.center_distance_threshold_px,
                    )
                if self.config.relation != "center_distance":
                    LOGGER.debug("Placement：旧 relation=%s 已由中心距离判据替代。", self.config.relation)
        except BaseException:
            self.close()
            raise

    def close(self):
        self._stop.set()
        if self._process is not None:
            if self._process.poll() is None:
                self._process.terminate()
                try:
                    self._process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self._process.kill()
                    self._process.wait(timeout=3)
            if self._thread is not None:
                self._thread.join(timeout=2)
            for stream in (self._process.stdin, self._process.stdout):
                if stream is not None:
                    stream.close()
        if self._log is not None:
            self._log.close()

    def reset(self, generation, preserve_target=False):
        self._generation = generation
        if not preserve_target:
            self._episode_id += 1
        self._preserve_target = preserve_target
        self.monitor.reset()
        self._last_submission = float("-inf")
        self._last_alert = float("-inf")
        for target in (self._jobs, self._results):
            while True:
                try:
                    target.get_nowait()
                except queue.Empty:
                    break

    def trigger(self, now):
        if self.monitor.triggered_at is None:
            self.monitor.trigger(now)
            self._last_submission = float("-inf")
            LOGGER.debug("Placement：收到 VLAC 疑似完成事件，开始比较底部中心与承托中心的距离。")

    def update(self, frame, now):
        if self._failure is not None:
            if not self._failure_reported:
                LOGGER.error("需要人工干预：放置中心检测进程异常（%s），请人工检查；详见 %s", self._failure, self.log_path)
                self._failure_reported = True
            return
        self.poll_results(now)
        verify = self.monitor.triggered_at is not None
        interval = self.config.sample_interval_s if verify else self.config.prepare_interval_s
        if now - self._last_submission < interval:
            return
        self._last_submission = now
        self._sample_id += 1
        put_latest(self._jobs, dict(generation=self._generation, sample_id=self._sample_id,
                                  episode_id=self._episode_id, preserve_target=self._preserve_target,
                                  timestamp=now, verify=verify, frame=np.array(frame, copy=True, order="C")))

    def poll_results(self, now):
        while True:
            try:
                result = self._results.get_nowait()
            except queue.Empty:
                break
            if result["generation"] != self._generation:
                continue
            age = now - result["timestamp"]
            if not 0 <= age <= self.config.max_result_age_s:
                self.monitor.history.clear()
                continue
            if not result.get("verify") and self.config.relation != "ring_on_peg":
                continue
            previous = self.monitor.state
            state = self.monitor.update(result)
            if state == "ignored":
                continue
            if self.config.log_results:
                if self.config.relation == "ring_on_peg":
                    LOGGER.debug(
                        "Placement (ring_on_peg) state=%s, seated=%s, dx=%s, seat_clearance=%s, motion=%s, age=%.2fs, infer=%.2fs",
                        state,
                        result.get("seated"),
                        result.get("horizontal_offset"),
                        result.get("seat_clearance"),
                        result.get("stable_motion_px"),
                        age,
                        result.get("inference_s", 0),
                    )
                elif self.config.distance_metric == "relative":
                    LOGGER.debug(
                        "Placement state=%s, distance_rel=%s, ratio_threshold=%.3f, distance_px=%s, base=%s, target=%s, age=%.2fs, infer=%.2fs",
                        state,
                        result.get("distance_rel"),
                        self.config.center_distance_ratio_threshold,
                        result.get("distance_px"),
                        result.get("base_center"),
                        result.get("target_center"),
                        age,
                        result.get("inference_s", 0),
                    )
                else:
                    LOGGER.debug("Placement state=%s, distance_px=%s, threshold_px=%.1f, base=%s, target=%s, age=%.2fs, infer=%.2fs",
                                 state, result.get("distance_px"), self.config.center_distance_threshold_px,
                                 result.get("base_center"), result.get("target_center"), age, result.get("inference_s", 0))
            if state == "success" and previous != state:
                if self.config.relation == "ring_on_peg":
                    LOGGER.info(
                        "Placement success：圆环已稳定套入柱子底座，dx=%.1fpx, seat_clearance=%.1fpx, motion=%.1fpx。",
                        result.get("horizontal_offset", 0.0),
                        result.get("seat_clearance", 0.0),
                        result.get("stable_motion_px", 0.0),
                    )
                elif self.config.distance_metric == "relative":
                    LOGGER.info(
                        "Placement success：物体已放准，相对中心距离 %.3f ≤ %.3f (%.1fpx)。",
                        result["distance_rel"],
                        self.config.center_distance_ratio_threshold,
                        result["distance_px"],
                    )
                else:
                    LOGGER.info("Placement success：物体已放准，中心距离 %.1fpx ≤ %.1fpx。",
                                result["distance_px"], self.config.center_distance_threshold_px)
            elif state == "fail" and now - self._last_alert >= self.config.alert_cooldown_s:
                self._last_alert = now
                if self.config.relation == "ring_on_peg":
                    LOGGER.warning(
                        "需要人工干预：圆环未正确套入柱子底座（dx=%.1fpx, seat_clearance=%.1fpx, seated=%s）。",
                        result.get("horizontal_offset", float("nan")),
                        result.get("seat_clearance", float("nan")),
                        result.get("seated"),
                    )
                elif self.config.distance_metric == "relative":
                    LOGGER.warning(
                        "需要人工干预：放置偏移超过允许范围，相对中心距离 %.3f > %.3f (%.1fpx)。",
                        result["distance_rel"],
                        self.config.center_distance_ratio_threshold,
                        result["distance_px"],
                    )
                else:
                    LOGGER.warning("需要人工干预：放置偏移超过允许范围，中心距离 %.1fpx > %.1fpx。",
                                   result["distance_px"], self.config.center_distance_threshold_px)
        if (self.monitor.check_timeout(now) == "tracking_lost"
                and now - self._last_alert >= self.config.alert_cooldown_s):
            self._last_alert = now
            LOGGER.warning(
                "SAM2 跟踪告警：连续 %.1f 秒未获得有效中心定位；继续观察定位是否恢复，不据此判定放置失败。",
                self.config.localization_timeout_s,
            )

    def _send(self, payload):
        view = memoryview((json.dumps(payload, allow_nan=False) + "\n").encode())
        deadline = time.monotonic() + self.config.inference_timeout_s
        while view:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([], [self._process.stdin], [], remaining)[1]:
                raise TimeoutError("Placement worker did not accept input")
            try:
                written = os.write(self._process.stdin.fileno(), view[:65536])
            except BlockingIOError:
                continue
            if written == 0:
                raise BrokenPipeError("Placement worker stdin closed")
            view = view[written:]

    def _receive(self, timeout):
        deadline = time.monotonic() + timeout
        while b"\n" not in self._read_buffer:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([self._process.stdout], [], [], remaining)[0]:
                raise TimeoutError("Placement worker response timed out")
            chunk = os.read(self._process.stdout.fileno(), 65536)
            if not chunk:
                raise RuntimeError("Placement worker stdout closed")
            self._read_buffer += chunk
            if len(self._read_buffer) > 2 * 1024 * 1024:
                raise ValueError("Placement worker response too large")
        line, self._read_buffer = self._read_buffer.split(b"\n", 1)
        return json.loads(line)

    def _run(self):
        try:
            while not self._stop.is_set():
                try:
                    job = self._jobs.get(timeout=0.2)
                except queue.Empty:
                    if self._process.poll() is not None:
                        raise RuntimeError("Placement worker exited")
                    continue
                if job["generation"] != self._generation or time.monotonic() - job["timestamp"] > self.config.max_result_age_s:
                    continue
                frame = job["frame"]
                payload = {**job, "frame": {"shape": frame.shape, "data": base64.b64encode(frame.tobytes()).decode("ascii")}}
                self._send(payload)
                result = self._receive(self.config.inference_timeout_s)
                if result.get("type") == "error":
                    raise RuntimeError(result.get("error"))
                if result.get("type") != "placement" or any(result.get(key) != job[key] for key in ("generation", "sample_id", "timestamp", "verify")):
                    raise ValueError("Mismatched placement worker response")
                put_latest(self._results, result)
        except Exception as error:
            if not self._stop.is_set():
                self._failure = f"{type(error).__name__}: {error}"
                if self._process.poll() is None:
                    self._process.terminate()
