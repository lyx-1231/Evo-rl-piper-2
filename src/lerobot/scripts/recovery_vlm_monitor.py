"""Asynchronous HTTP client for a separate Qwen3-VL recovery diagnosis service.

The monitor reads RGB observations already captured by LeRobot, sends sampled frame pairs to
an HTTP service, and appends advisory predictions to JSONL. It never controls robot actions or
changes dataset task labels.
"""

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
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit

import numpy as np

LOGGER = logging.getLogger(__name__)

_DEFAULT_LANGUAGES = [
    "重新定位夹爪并再次抓取杯子",
    "重新抓取滑落的杯子，并确认夹持稳定",
    "先扶正倾倒的杯子，再重新抓取",
    "请人工检查当前场景，暂不执行自动恢复",
]


@dataclass
class RecoveryVLMConfig:
    enable: bool = False
    service_url: str = "http://127.0.0.1:8765/predict"
    request_timeout_s: float = 90.0
    camera_keys: list[str] = field(default_factory=lambda: ["head", "wrist"])
    sample_interval_s: float = 2.0
    max_new_tokens: int = 160
    jpeg_quality: int = 85
    recovery_languages: list[str] = field(default_factory=lambda: list(_DEFAULT_LANGUAGES))
    output_path: str | None = None

    def __post_init__(self) -> None:
        if len(self.camera_keys) != 2:
            raise ValueError("recovery_vlm.camera_keys must contain exactly two distinct camera names.")
        if any(not isinstance(key, str) or not key.strip() for key in self.camera_keys):
            raise ValueError("recovery_vlm.camera_keys cannot contain empty names.")
        if len(set(self.camera_keys)) != 2:
            raise ValueError("recovery_vlm.camera_keys must contain exactly two distinct camera names.")
        parsed_url = urlsplit(self.service_url)
        if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
            raise ValueError("recovery_vlm.service_url must be an http(s) URL.")
        if self.request_timeout_s <= 0 or not np.isfinite(self.request_timeout_s):
            raise ValueError("recovery_vlm.request_timeout_s must be positive and finite.")
        if self.sample_interval_s <= 0 or not np.isfinite(self.sample_interval_s):
            raise ValueError("recovery_vlm.sample_interval_s must be positive and finite.")
        if (
            not isinstance(self.max_new_tokens, int)
            or isinstance(self.max_new_tokens, bool)
            or not 32 <= self.max_new_tokens <= 512
        ):
            raise ValueError("recovery_vlm.max_new_tokens must be between 32 and 512.")
        if not 30 <= self.jpeg_quality <= 100:
            raise ValueError("recovery_vlm.jpeg_quality must be between 30 and 100.")
        if len(self.recovery_languages) < 2 or any(
            not isinstance(text, str) or not text.strip() for text in self.recovery_languages
        ):
            raise ValueError("recovery_vlm.recovery_languages must contain at least two non-empty options.")


def parse_vlm_json(text: str, option_count: int) -> dict[str, Any]:
    """Parse and validate the model's JSON response; fail closed on malformed output."""
    candidate = text.strip()
    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", candidate, flags=re.IGNORECASE)
    decoder = json.JSONDecoder()
    result = None
    for match in re.finditer(r"\{", candidate):
        try:
            parsed, _ = decoder.raw_decode(candidate[match.start() :])
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            result = parsed
            break
    if result is None:
        raise ValueError("Qwen response did not contain a JSON object.")
    failure_detected = result.get("failure_detected")
    failure_reason = result.get("failure_reason")
    if not isinstance(failure_detected, bool):
        raise ValueError("Qwen JSON field 'failure_detected' must be boolean.")
    allowed_reasons = {"none", "missed_grasp", "cup_slipped", "cup_tipped", "other", "uncertain"}
    if failure_reason not in allowed_reasons:
        raise ValueError(f"Qwen returned invalid failure_reason: {failure_reason!r}.")

    option_index = result.get("recovery_language_index")
    if option_index is not None and (not isinstance(option_index, int) or isinstance(option_index, bool)):
        raise ValueError("Qwen JSON field 'recovery_language_index' must be an integer or null.")
    if failure_detected and (option_index is None or not 0 <= option_index < option_count):
        raise ValueError("Qwen selected an invalid recovery_language_index.")
    if not failure_detected and option_index is not None:
        raise ValueError("Qwen must return a null recovery_language_index when no failure is detected.")

    confidence = result.get("confidence")
    if not isinstance(confidence, (int, float)) or isinstance(confidence, bool):
        raise ValueError("Qwen JSON field 'confidence' must be numeric.")
    if not 0 <= float(confidence) <= 1:
        raise ValueError("Qwen confidence must be in [0, 1].")
    evidence = result.get("evidence", "")
    if not isinstance(evidence, str):
        raise ValueError("Qwen JSON field 'evidence' must be a string.")
    return {
        "failure_detected": failure_detected,
        "failure_reason": failure_reason,
        "recovery_language_index": option_index,
        "confidence": float(confidence),
        "evidence": evidence,
    }


class RecoveryVLMMonitor:
    """Samples head+wrist RGB frames and asynchronously calls the Qwen HTTP service."""

    def __init__(self, config: RecoveryVLMConfig, task: str, output_path: str | Path | None = None):
        self.config = config
        self.task = task
        resolved_output_path = output_path or config.output_path or "/tmp/cup_recovery_vlm.jsonl"
        self.output_path = Path(resolved_output_path).expanduser()
        self._jobs: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._episode_index: int | None = None
        self._attempt_index = 0
        self._episode_started_t: float | None = None
        self._active = False
        self._last_sample_t = float("-inf")
        self._previous_pair: dict[str, np.ndarray] | None = None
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
            "Recovery VLM HTTP monitor ready: url=%s cameras=%s interval=%.2fs options=%d events=%s",
            self.config.service_url,
            self.config.camera_keys,
            self.config.sample_interval_s,
            len(self.config.recovery_languages),
            self.output_path,
        )

    def begin_episode(self, episode_index: int) -> None:
        self._episode_index = int(episode_index)
        self._attempt_index += 1
        self._episode_started_t = time.monotonic()
        self._active = True
        self._last_sample_t = float("-inf")
        self._previous_pair = None
        self._sample_count = 0

    def end_episode(self) -> None:
        self._active = False
        try:
            self._emit(
                {
                    "event": "episode_end",
                    "run_id": self.run_id,
                    "episode_index": self._episode_index,
                    "attempt_index": self._attempt_index,
                    "sample_count": self._sample_count,
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                }
            )
        except Exception:
            LOGGER.exception("Recovery VLM could not write episode-end event; recording continues.")

    def update(self, observation: dict[str, Any], now: float | None = None) -> None:
        if not self._active:
            return
        now = time.monotonic() if now is None else now
        if now - self._last_sample_t < self.config.sample_interval_s:
            return
        self._last_sample_t = now

        current_pair: dict[str, np.ndarray] = {}
        for key in self.config.camera_keys:
            frame = observation.get(key)
            if (
                not isinstance(frame, np.ndarray)
                or frame.ndim != 3
                or frame.shape[-1] != 3
                or frame.dtype != np.uint8
            ):
                LOGGER.warning("Recovery VLM skipped sample: missing valid RGB observation for camera %s.", key)
                return
            current_pair[key] = np.array(frame, copy=True, order="C")

        previous_pair = self._previous_pair or current_pair
        elapsed_s = 0.0 if self._episode_started_t is None else now - self._episode_started_t
        job = {
            "episode_index": self._episode_index,
            "attempt_index": self._attempt_index,
            "elapsed_s": elapsed_s,
            "monotonic_t": now,
            "sample_index": self._sample_count,
            "previous": previous_pair,
            "current": current_pair,
        }
        self._sample_count += 1
        self._previous_pair = current_pair
        self._put_latest(job)

    def close(self) -> None:
        self._active = False
        while True:
            try:
                self._jobs.get_nowait()
            except queue.Empty:
                break
            else:
                self._jobs.task_done()
        self._stop.set()
        # Do not let an unreachable/slow service hold up robot shutdown indefinitely.
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            if self._thread.is_alive():
                LOGGER.warning("Recovery VLM HTTP worker is still finishing a request; recording shutdown continues.")

    def _put_latest(self, job: dict[str, Any]) -> None:
        try:
            self._jobs.put_nowait(job)
        except queue.Full:
            try:
                self._jobs.get_nowait()
            except queue.Empty:
                pass
            else:
                self._jobs.task_done()
            try:
                self._jobs.put_nowait(job)
            except queue.Full:
                pass

    def _encode_image(self, frame: np.ndarray) -> str:
        from PIL import Image

        buffer = io.BytesIO()
        Image.fromarray(frame).save(buffer, format="JPEG", quality=self.config.jpeg_quality)
        return base64.b64encode(buffer.getvalue()).decode("ascii")

    def _infer(self, job: dict[str, Any]) -> dict[str, Any]:
        payload = {
            "task": self.task,
            "camera_keys": self.config.camera_keys,
            "recovery_languages": self.config.recovery_languages,
            "max_new_tokens": self.config.max_new_tokens,
            "images": {
                "previous": {key: self._encode_image(job["previous"][key]) for key in self.config.camera_keys},
                "current": {key: self._encode_image(job["current"][key]) for key in self.config.camera_keys},
            },
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            self.config.service_url,
            data=body,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.config.request_timeout_s) as response:
                response_body = response.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:1000]
            raise RuntimeError(f"Qwen service returned HTTP {exc.code}: {detail}") from exc

        response_json = json.loads(response_body.decode("utf-8"))
        if not isinstance(response_json, dict):
            raise ValueError("Qwen service response must be a JSON object.")
        result = parse_vlm_json(json.dumps(response_json, ensure_ascii=False), len(self.config.recovery_languages))
        index = result["recovery_language_index"]
        result["recovery_language"] = None if index is None else self.config.recovery_languages[index]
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
            base = {
                "event": "prediction",
                "run_id": self.run_id,
                "episode_index": job["episode_index"],
                "attempt_index": job["attempt_index"],
                "sample_index": job["sample_index"],
                "elapsed_s": round(job["elapsed_s"], 3),
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "inference_s": None,
            }
            try:
                result = self._infer(job)
                base.update(result)
                base["inference_s"] = round(time.monotonic() - started_t, 3)
                if result["failure_detected"]:
                    LOGGER.warning(
                        "Recovery VLM episode=%s attempt=%s: reason=%s confidence=%.2f language=%r evidence=%s",
                        job["episode_index"],
                        job["attempt_index"],
                        result["failure_reason"],
                        result["confidence"],
                        result["recovery_language"],
                        result["evidence"],
                    )
                else:
                    LOGGER.info(
                        "Recovery VLM episode=%s: no clear failure (confidence=%.2f): %s",
                        job["episode_index"], result["confidence"], result["evidence"]
                    )
            except Exception as exc:
                LOGGER.exception("Recovery VLM request failed; recording continues.")
                base.update({"event": "inference_error", "error": f"{type(exc).__name__}: {exc}"})
            try:
                self._emit(base)
            except Exception:
                LOGGER.exception("Recovery VLM could not write its event; recording continues.")
            finally:
                self._jobs.task_done()

    def _emit(self, event: dict[str, Any]) -> None:
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with self._write_lock, self.output_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, ensure_ascii=False) + "\n")
            stream.flush()
