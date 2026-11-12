"""Event-triggered HTTP client for a separate Qwen3-VL recovery diagnosis service."""

from __future__ import annotations

import base64
import io
import json
import logging
import queue
import re
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit

import numpy as np

LOGGER = logging.getLogger(__name__)

FAILURE_REASONS = {
    "KETTLE_GRASP_FAILED",
    "KETTLE_TIPPED_OVER",
    "KETTLE_PLACEMENT_MISALIGNED",
    "NO_CLEAR_FAILURE",
    "UNCERTAIN_FAILURE",
}
RECOVERY_LANGUAGES = {
    "REGRASP_KETTLE_FROM_ABOVE": (
        "Move the gripper above the kettle, align it with the kettle, and grasp the kettle again."
    ),
    "UPRIGHT_KETTLE_THEN_REGRASP": "Upright the kettle first, then grasp the kettle again.",
    "REGRASP_KETTLE_AND_REPLACE_ON_PLATE": (
        "Regrasp the kettle, align it with the green plate, and place it at the center of the green plate."
    ),
}
REASON_TO_LANGUAGE = {
    "KETTLE_GRASP_FAILED": "REGRASP_KETTLE_FROM_ABOVE",
    "KETTLE_TIPPED_OVER": "UPRIGHT_KETTLE_THEN_REGRASP",
    "KETTLE_PLACEMENT_MISALIGNED": "REGRASP_KETTLE_AND_REPLACE_ON_PLATE",
}


@dataclass
class RecoveryVLMConfig:
    enable: bool = False
    service_url: str = "http://127.0.0.1:8765/predict"
    request_timeout_s: float = 90.0
    camera_keys: list[str] = field(default_factory=lambda: ["head"])
    sample_interval_s: float = 1.0
    history_duration_s: float = 8.0
    max_frames: int = 9
    max_new_tokens: int = 160
    jpeg_quality: int = 85
    recovery_languages: list[str] = field(default_factory=lambda: list(RECOVERY_LANGUAGES.values()))
    output_path: str | None = None

    def __post_init__(self) -> None:
        if self.camera_keys != ["head"]:
            raise ValueError("recovery_vlm.camera_keys must be exactly ['head'].")
        if self.recovery_languages != list(RECOVERY_LANGUAGES.values()):
            raise ValueError("recovery_vlm.recovery_languages is fixed and cannot be customized.")
        parsed_url = urlsplit(self.service_url)
        if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
            raise ValueError("recovery_vlm.service_url must be an http(s) URL.")
        if self.request_timeout_s <= 0 or not np.isfinite(self.request_timeout_s):
            raise ValueError("recovery_vlm.request_timeout_s must be positive and finite.")
        if self.sample_interval_s <= 0 or not np.isfinite(self.sample_interval_s):
            raise ValueError("recovery_vlm.sample_interval_s must be positive and finite.")
        if not np.isfinite(self.history_duration_s) or self.history_duration_s < self.sample_interval_s:
            raise ValueError("recovery_vlm.history_duration_s must be finite and >= sample_interval_s.")
        if not isinstance(self.max_frames, int) or isinstance(self.max_frames, bool) or not 3 <= self.max_frames <= 16:
            raise ValueError("recovery_vlm.max_frames must be an integer between 3 and 16.")
        if not isinstance(self.max_new_tokens, int) or isinstance(self.max_new_tokens, bool) or not 32 <= self.max_new_tokens <= 512:
            raise ValueError("recovery_vlm.max_new_tokens must be between 32 and 512.")
        if not 30 <= self.jpeg_quality <= 100:
            raise ValueError("recovery_vlm.jpeg_quality must be between 30 and 100.")


def parse_vlm_json(text: str) -> dict[str, Any]:
    """Parse a response and enforce the fixed failure-to-language mapping."""
    candidate = text.strip()
    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", candidate, flags=re.IGNORECASE)
    decoder = json.JSONDecoder()
    result = None
    for match in re.finditer(r"\{", candidate):
        try:
            parsed, _ = decoder.raw_decode(candidate[match.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            result = parsed
            break
    if result is None:
        raise ValueError("Qwen response did not contain a JSON object.")

    detected = result.get("failure_detected")
    reason_id = result.get("failure_reason_id")
    language_id = result.get("recovery_language_id")
    if not isinstance(detected, bool) or reason_id not in FAILURE_REASONS:
        raise ValueError("Qwen returned invalid failure fields.")
    if detected:
        if reason_id not in REASON_TO_LANGUAGE:
            raise ValueError("Detected failures must use a concrete failure reason.")
        if language_id != REASON_TO_LANGUAGE[reason_id]:
            raise ValueError("Qwen recovery language does not match the failure reason.")
    elif reason_id not in {"NO_CLEAR_FAILURE", "UNCERTAIN_FAILURE"} or language_id is not None:
        raise ValueError("Non-failure responses must use NO_CLEAR_FAILURE/UNCERTAIN_FAILURE and null language.")

    confidence = result.get("confidence")
    evidence = result.get("evidence", "")
    if not isinstance(confidence, (int, float)) or isinstance(confidence, bool) or not 0 <= confidence <= 1:
        raise ValueError("Qwen confidence must be in [0, 1].")
    if not isinstance(evidence, str):
        raise ValueError("Qwen evidence must be a string.")
    return {
        "failure_detected": detected,
        "failure_reason_id": reason_id,
        "recovery_language_id": language_id,
        "recovery_language": RECOVERY_LANGUAGES.get(language_id),
        "confidence": float(confidence),
        "evidence": evidence,
    }


class RecoveryVLMMonitor:
    """Caches head frames and submits them only when VLAC/SAM2 reports an intervention."""

    def __init__(self, config: RecoveryVLMConfig, task: str, output_path: str | Path | None = None):
        self.config = config
        self.task = task
        self.output_path = Path(output_path or config.output_path or "/tmp/cup_recovery_vlm.jsonl").expanduser()
        # Keep at most one pending temporal clip. When CPU inference is slow,
        # pending detector events are merged into the next request instead.
        self._jobs: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._episode_index: int | None = None
        self._attempt_index = 0
        self._episode_started_t: float | None = None
        self._active = False
        self._frame_history: deque[tuple[float, np.ndarray]] = deque(maxlen=config.max_frames)
        self._sample_count = 0
        self._write_lock = threading.Lock()
        self.run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    def start(self) -> None:
        health_url = urljoin(self.config.service_url, "/health")
        try:
            with urllib.request.urlopen(health_url, timeout=min(3.0, self.config.request_timeout_s)) as response:
                health = json.loads(response.read().decode("utf-8"))
            if not isinstance(health, dict) or health.get("status") != "ok":
                raise RuntimeError(f"Unexpected service health response: {health!r}")
            LOGGER.info("Qwen recovery service is ready at %s (%s)", health_url, health.get("model", "unknown"))
        except Exception as exc:
            LOGGER.warning("Qwen recovery service health check failed; recording continues: %s", exc)
        self._thread = threading.Thread(target=self._run_worker, name="recovery-vlm-http", daemon=True)
        self._thread.start()
        LOGGER.info(
            "Event-triggered Recovery VLM ready: head history=%.1fs interval=%.1fs max_frames=%s events=%s",
            self.config.history_duration_s, self.config.sample_interval_s, self.config.max_frames, self.output_path,
        )

    def begin_episode(self, episode_index: int) -> None:
        self._episode_index = int(episode_index)
        self._attempt_index += 1
        self._episode_started_t = time.monotonic()
        self._active = True
        self._frame_history.clear()
        self._sample_count = 0

    def end_episode(self) -> None:
        self._active = False
        self._frame_history.clear()
        try:
            self._emit({
                "event": "episode_end", "run_id": self.run_id,
                "episode_index": self._episode_index, "attempt_index": self._attempt_index,
                "sample_count": self._sample_count, "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            })
        except Exception:
            LOGGER.exception("Recovery VLM could not write episode-end event; recording continues.")

    def update(
        self,
        observation: dict[str, Any],
        trigger_events: list[dict[str, Any]] | None = None,
        now: float | None = None,
    ) -> None:
        if not self._active:
            return
        now = time.monotonic() if now is None else now
        elapsed_s = 0.0 if self._episode_started_t is None else now - self._episode_started_t
        if trigger_events:
            self._sample_count += 1
            trigger_events = [dict(event) for event in trigger_events]
            for detector_event in trigger_events:
                self._emit_intervention_detected(
                    detector_event=detector_event,
                    episode_index=self._episode_index,
                    attempt_index=self._attempt_index,
                    sample_index=self._sample_count,
                    elapsed_s=elapsed_s,
                )
        frame = observation.get("head")
        if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[-1] != 3 or frame.dtype != np.uint8:
            LOGGER.warning("Recovery VLM skipped frame: missing valid head RGB observation.")
            if trigger_events:
                try:
                    self._emit({
                        "event": "inference_skipped",
                        "run_id": self.run_id,
                        "episode_index": self._episode_index,
                        "attempt_index": self._attempt_index,
                        "sample_index": self._sample_count,
                        "elapsed_s": round(elapsed_s, 3),
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                        "trigger_events": trigger_events,
                        "error": "missing valid head RGB observation",
                    })
                except Exception:
                    LOGGER.exception("Recovery VLM could not write skipped-inference event; recording continues.")
            return
        # Retain sampled observations independently of inference speed. Only copy
        # sampled/trigger frames, never keep references to a reusable camera buffer.
        while self._frame_history and self._frame_history[0][0] < now - self.config.history_duration_s:
            self._frame_history.popleft()
        if not self._frame_history or now - self._frame_history[-1][0] >= self.config.sample_interval_s:
            self._frame_history.append((now, np.array(frame, copy=True, order="C")))
        if not trigger_events:
            return
        frames = list(self._frame_history)
        if frames[-1][0] != now:
            frames.append((now, np.array(frame, copy=True, order="C")))
        frames = frames[-self.config.max_frames:]
        # Freeze the clip at the detector trigger, including an off-cadence current
        # frame. Episode reset or subsequent camera updates cannot alter this job.
        started_t = self._episode_started_t if self._episode_started_t is not None else now
        clip = [{"elapsed_s": timestamp - started_t, "frame": image} for timestamp, image in frames]
        self._enqueue_job({
            "episode_index": self._episode_index,
            "attempt_index": self._attempt_index,
            "elapsed_s": elapsed_s,
            "sample_index": self._sample_count,
            "frames": clip,
            "trigger_events": trigger_events,
        })

    def _enqueue_job(self, job: dict[str, Any]) -> None:
        try:
            pending = self._jobs.get_nowait()
        except queue.Empty:
            pending = None
        if pending is not None:
            job["trigger_events"] = [*pending["trigger_events"], *job["trigger_events"]]
            self._jobs.task_done()
        self._jobs.put_nowait(job)

    def close(self) -> None:
        self._active = False
        self._stop.set()
        if self._thread is not None:
            # At shutdown, allow the in-flight request and one coalesced pending
            # request to finish within their configured HTTP timeout.
            self._thread.join(timeout=2 * self.config.request_timeout_s + 2.0)
            if self._thread.is_alive():
                LOGGER.warning("Recovery VLM HTTP worker is still finishing a request; recording shutdown continues.")

    def _emit_intervention_detected(
        self,
        *,
        detector_event: dict[str, Any],
        episode_index: int | None,
        attempt_index: int,
        sample_index: int,
        elapsed_s: float,
    ) -> None:
        """Persist the detector decision before waiting for slow Qwen inference."""
        detected_at = detector_event.get("timestamp_utc")
        if not isinstance(detected_at, str) or not detected_at:
            detected_at = datetime.now(timezone.utc).isoformat()
        source = detector_event.get("source", "unknown")
        reason = detector_event.get("reason", "unspecified intervention")
        detector_log = detector_event.get("log")
        if not isinstance(detector_log, str) or not detector_log:
            detector_log = f"需要人工干预：{str(source).upper()} {reason}。"
        event = {
            "event": "intervention_detected",
            "run_id": self.run_id,
            "episode_index": episode_index,
            "attempt_index": attempt_index,
            "sample_index": sample_index,
            "elapsed_s": round(elapsed_s, 3),
            "timestamp_utc": detected_at,
            "detector_timestamp_monotonic": detector_event.get("timestamp"),
            "detector_source": source,
            "detector_kind": detector_event.get("kind"),
            "detector_reason": reason,
            "detector_log": detector_log,
            "detector_event": detector_event,
        }
        try:
            self._emit(event)
        except Exception:
            LOGGER.exception("Recovery VLM could not write detector event; recording continues.")
        LOGGER.warning(
            "Recovery VLM trigger episode=%s source=%s kind=%s: %s",
            episode_index,
            source,
            detector_event.get("kind", "unknown"),
            detector_log,
        )

    def _encode_image(self, frame: np.ndarray) -> str:
        from PIL import Image

        buffer = io.BytesIO()
        Image.fromarray(frame).save(buffer, format="JPEG", quality=self.config.jpeg_quality)
        return base64.b64encode(buffer.getvalue()).decode("ascii")

    def _infer(self, job: dict[str, Any]) -> dict[str, Any]:
        payload = {
            "task": self.task,
            "max_new_tokens": self.config.max_new_tokens,
            "trigger_events": job["trigger_events"],
            "frames": [
                {"elapsed_s": item["elapsed_s"], "image": self._encode_image(item["frame"])}
                for item in job["frames"]
            ],
        }
        request = urllib.request.Request(
            self.config.service_url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.config.request_timeout_s) as response:
                response_json = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:1000]
            raise RuntimeError(f"Qwen service returned HTTP {exc.code}: {detail}") from exc
        if not isinstance(response_json, dict):
            raise ValueError("Qwen service response must be a JSON object.")
        result = parse_vlm_json(json.dumps(response_json, ensure_ascii=False))
        result["raw_response"] = response_json.get("raw_response")
        if "server_inference_s" in response_json:
            result["server_inference_s"] = float(response_json["server_inference_s"])
        return result

    def _run_worker(self) -> None:
        while not self._stop.is_set() or not self._jobs.empty():
            try:
                job = self._jobs.get(timeout=0.1)
            except queue.Empty:
                continue
            started_t = time.monotonic()
            event = {
                "event": "prediction", "run_id": self.run_id,
                "episode_index": job["episode_index"], "attempt_index": job["attempt_index"],
                "sample_index": job["sample_index"], "elapsed_s": round(job["elapsed_s"], 3),
                "trigger_events": job["trigger_events"],
                "frame_count": len(job["frames"]),
                "frame_elapsed_s": [round(item["elapsed_s"], 3) for item in job["frames"]],
                "clip_duration_s": round(job["frames"][-1]["elapsed_s"] - job["frames"][0]["elapsed_s"], 3),
                "timestamp_utc": datetime.now(timezone.utc).isoformat(), "inference_s": None,
            }
            try:
                result = self._infer(job)
                event.update(result)
                event["inference_s"] = round(time.monotonic() - started_t, 3)
                if result["failure_detected"]:
                    LOGGER.warning(
                        "Recovery VLM episode=%s: reason=%s confidence=%.2f recovery=%s evidence=%s",
                        job["episode_index"], result["failure_reason_id"], result["confidence"],
                        result["recovery_language"], result["evidence"],
                    )
                else:
                    LOGGER.info(
                        "Recovery VLM episode=%s: %s (confidence=%.2f): %s",
                        job["episode_index"], result["failure_reason_id"], result["confidence"], result["evidence"],
                    )
            except Exception as exc:
                LOGGER.exception("Recovery VLM request failed; recording continues.")
                event.update({"event": "inference_error", "error": f"{type(exc).__name__}: {exc}"})
            try:
                self._emit(event)
            except Exception:
                LOGGER.exception("Recovery VLM could not write its event; recording continues.")
            finally:
                self._jobs.task_done()

    def _emit(self, event: dict[str, Any]) -> None:
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with self._write_lock, self.output_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, ensure_ascii=False) + "\n")
            stream.flush()
