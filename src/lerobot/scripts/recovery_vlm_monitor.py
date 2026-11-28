"""Event-triggered recovery diagnosis using Qwen service or DeepSeek API."""

from __future__ import annotations

import base64
import io
import json
import logging
import os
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

from lerobot.utils.recovery_language import RECOVERY_LANGUAGES, REASON_TO_LANGUAGE
from lerobot.utils.task_profiles import (
    DEFAULT_TASK_PROFILE,
    TaskProfile,
    get_task_profile,
)

LOGGER = logging.getLogger(__name__)

_DEFAULT_PROFILE = get_task_profile(DEFAULT_TASK_PROFILE)
FAILURE_REASONS = set(_DEFAULT_PROFILE.failure_reasons)
RECOVERY_EXPECTATIONS = {
    key: dict(value) for key, value in _DEFAULT_PROFILE.recovery_expectations.items()
}
FALLBACK_RECOVERY_EXPECTATION = dict(_DEFAULT_PROFILE.fallback_expectation)


def _resolve_profile(task_profile: str | TaskProfile | None) -> TaskProfile:
    if isinstance(task_profile, TaskProfile):
        return task_profile
    return get_task_profile(task_profile)


def recovery_expectation(
    recovery_language_id: str | None,
    task_profile: str | TaskProfile | None = None,
) -> dict[str, Any]:
    """Return the canonical local handoff expectation for a recovery language."""
    return _resolve_profile(task_profile).recovery_expectation(recovery_language_id)


@dataclass
class RecoveryVLMConfig:
    enable: bool = False
    # Select the backend without changing the detector/recording pipeline.
    # ``qwen`` uses the existing local HTTP service; ``deepseek`` calls the
    # OpenAI-compatible DeepSeek API directly from the rollout process.
    provider: str = "qwen"
    service_url: str = "http://127.0.0.1:8765/predict"
    base_url: str = "https://api.deepseek.com/v1"
    model: str = "deepseek-flash"
    thinking: str = "disabled"
    api_key: str = field(default_factory=lambda: os.environ.get("DEEPSEEK_API_KEY", ""))
    request_timeout_s: float = 90.0
    camera_keys: list[str] = field(default_factory=lambda: ["head"])
    # Legacy CLI options retained for compatibility; inference always uses one trigger frame.
    sample_interval_s: float = 1.0
    history_duration_s: float = 0.0
    max_frames: int = 1
    max_new_tokens: int = 512
    jpeg_quality: int = 85
    recovery_languages: list[str] = field(default_factory=lambda: list(RECOVERY_LANGUAGES.values()))
    output_path: str | None = None

    def __post_init__(self) -> None:
        if self.provider not in {"qwen", "deepseek"}:
            raise ValueError("recovery_vlm.provider must be 'qwen' or 'deepseek'.")
        if self.camera_keys != ["head"]:
            raise ValueError("recovery_vlm.camera_keys must be exactly ['head'].")
        if self.recovery_languages != list(RECOVERY_LANGUAGES.values()):
            raise ValueError("recovery_vlm.recovery_languages is fixed and cannot be customized.")
        if self.provider == "qwen":
            parsed_url = urlsplit(self.service_url)
            if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
                raise ValueError("recovery_vlm.service_url must be an http(s) URL.")
        else:
            parsed_url = urlsplit(self.base_url)
            if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
                raise ValueError("recovery_vlm.base_url must be an http(s) URL.")
            if not isinstance(self.model, str) or not self.model.strip():
                raise ValueError("recovery_vlm.model must be a non-empty string.")
            if self.thinking not in {"disabled", "enabled"}:
                raise ValueError("recovery_vlm.thinking must be 'disabled' or 'enabled'.")
            if not isinstance(self.api_key, str) or not self.api_key.strip():
                raise ValueError(
                    "recovery_vlm.api_key is required for DeepSeek; set DEEPSEEK_API_KEY."
                )
        if self.request_timeout_s <= 0 or not np.isfinite(self.request_timeout_s):
            raise ValueError("recovery_vlm.request_timeout_s must be positive and finite.")
        if self.sample_interval_s <= 0 or not np.isfinite(self.sample_interval_s):
            raise ValueError("recovery_vlm.sample_interval_s must be positive and finite.")
        if not np.isfinite(self.history_duration_s) or self.history_duration_s < 0:
            raise ValueError("recovery_vlm.history_duration_s must be finite and >= 0.")
        if not isinstance(self.max_frames, int) or isinstance(self.max_frames, bool) or not 1 <= self.max_frames <= 16:
            raise ValueError("recovery_vlm.max_frames must be an integer between 1 and 16.")
        if not isinstance(self.max_new_tokens, int) or isinstance(self.max_new_tokens, bool) or not 32 <= self.max_new_tokens <= 512:
            raise ValueError("recovery_vlm.max_new_tokens must be between 32 and 512.")
        if not 30 <= self.jpeg_quality <= 100:
            raise ValueError("recovery_vlm.jpeg_quality must be between 30 and 100.")


def parse_vlm_json(
    text: str,
    *,
    require_expectation: bool = False,
    task_profile: str | TaskProfile | None = None,
) -> dict[str, Any]:
    """Parse the same structured response contract used by the single-image benchmark."""
    profile = _resolve_profile(task_profile)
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
        raise ValueError("VLM response did not contain a JSON object.")

    detected = result.get("failure_detected")
    reason_id = result.get("failure_reason_id")
    language_id = result.get("recovery_language_id")
    if not isinstance(detected, bool) or reason_id not in profile.failure_reasons:
        raise ValueError("VLM returned invalid failure fields.")
    if detected:
        if reason_id not in profile.reason_to_language:
            raise ValueError("Detected failures must use a concrete failure reason.")
        if language_id != profile.reason_to_language[reason_id]:
            raise ValueError("VLM recovery language does not match the failure reason.")
    elif reason_id not in {"NO_CLEAR_FAILURE", "UNCERTAIN_FAILURE"} or language_id is not None:
        raise ValueError("Non-failure responses must use NO_CLEAR_FAILURE/UNCERTAIN_FAILURE and null language.")

    confidence = result.get("confidence")
    evidence = result.get("evidence", "")
    if not isinstance(confidence, (int, float)) or isinstance(confidence, bool) or not 0 <= confidence <= 1:
        raise ValueError("VLM confidence must be in [0, 1].")
    if not isinstance(evidence, str):
        raise ValueError("VLM evidence must be a string.")
    # Keep rollout validation identical to scripts/qwen_single_image_benchmark.py:
    # every accepted response must include the scene observations requested by the prompt.
    objects = result.get("objects")
    relations = result.get("spatial_relations")
    if not isinstance(objects, list) or any(
        not isinstance(obj, dict)
        or any(not isinstance(obj.get(key), str) for key in ("name", "location", "state"))
        for obj in objects
    ):
        raise ValueError("VLM objects must contain name/location/state strings.")
    if not isinstance(relations, list) or any(not isinstance(item, str) for item in relations):
        raise ValueError("VLM spatial_relations must be a list of strings.")
    expectation = result.get("expectation")
    expected_definition = profile.recovery_expectation(language_id)
    if require_expectation:
        if expectation != expected_definition["expectation"]:
            raise ValueError(
                f"VLM expectation must be {expected_definition['expectation']!r} "
                f"for recovery_language_id={language_id!r}."
            )
    elif expectation is not None and not isinstance(expectation, str):
        raise ValueError("VLM expectation must be a string when provided.")
    parsed = {
        "objects": objects,
        "spatial_relations": relations,
        "failure_detected": detected,
        "failure_reason_id": reason_id,
        "recovery_language_id": language_id,
        "recovery_language": profile.recovery_languages.get(language_id),
        "confidence": float(confidence),
        "evidence": evidence,
    }
    if expectation is not None:
        parsed["expectation"] = expectation
    return parsed


class RecoveryVLMMonitor:
    """Freezes one current head frame when VLAC/SAM2 reports an intervention."""

    def __init__(
        self,
        config: RecoveryVLMConfig,
        task: str,
        output_path: str | Path | None = None,
        *,
        expectation_switch: bool = False,
        task_profile: str | TaskProfile | None = None,
    ):
        self.config = config
        self.task = task
        self.task_profile = _resolve_profile(task_profile)
        self.expectation_switch = bool(expectation_switch)
        self.output_path = Path(output_path or config.output_path or "/tmp/cup_recovery_vlm.jsonl").expanduser()
        # Keep at most one pending snapshot. When CPU inference is slow,
        # pending detector events are merged into the next request instead.
        self._jobs: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._episode_index: int | None = None
        self._attempt_index = 0
        self._episode_started_t: float | None = None
        self._active = False
        self._sample_count = 0
        self._write_lock = threading.Lock()
        self._latest_label: dict[str, str] | None = None
        self._next_request_id = 1
        self._results: dict[int, dict[str, Any]] = {}
        self._completion_initial_frame: np.ndarray | None = None
        self._completion_started_t: float | None = None
        self._completion_recovery_language_id: str | None = None
        self._completion_expectation: str | None = None
        self.run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    def start(self) -> None:
        if self.config.provider == "qwen":
            health_url = urljoin(self.config.service_url, "/health")
            try:
                with urllib.request.urlopen(health_url, timeout=min(3.0, self.config.request_timeout_s)) as response:
                    health = json.loads(response.read().decode("utf-8"))
                if not isinstance(health, dict) or health.get("status") != "ok":
                    raise RuntimeError(f"Unexpected service health response: {health!r}")
                LOGGER.debug("Qwen recovery service is ready at %s (%s)", health_url, health.get("model", "unknown"))
            except Exception as exc:
                LOGGER.debug("Qwen recovery service health check failed; recording continues: %s", exc)
        else:
            LOGGER.debug(
                "DeepSeek recovery API configured at %s (model=%s, thinking=%s)",
                self.config.base_url,
                self.config.model,
                self.config.thinking,
            )
        self._thread = threading.Thread(
            target=self._run_worker, name=f"recovery-vlm-{self.config.provider}", daemon=True
        )
        self._thread.start()
        LOGGER.debug(
            "Event-triggered Recovery VLM ready: provider=%s, single current head image, "
            "max_new_tokens=%s events=%s",
            self.config.provider, self.config.max_new_tokens, self.output_path,
        )

    def begin_episode(self, episode_index: int) -> None:
        self._episode_index = int(episode_index)
        self._attempt_index += 1
        self._episode_started_t = time.monotonic()
        self._active = True
        self._sample_count = 0
        with self._write_lock:
            self._clear_completion_tracking_locked()
            self._latest_label = None
            self._results.clear()

    def get_latest_recovery_label(self) -> dict[str, str] | None:
        """Return the latest usable three-class diagnosis for the current episode."""
        with self._write_lock:
            return None if self._latest_label is None else dict(self._latest_label)

    def poll_result(self, request_id: int) -> dict[str, Any] | None:
        """Consume one result for a specific request, without reusing stale labels."""
        with self._write_lock:
            result = self._results.pop(int(request_id), None)
        return None if result is None else dict(result)

    def end_episode(self) -> None:
        self._active = False
        self.clear_completion_tracking()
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
    ) -> int | None:
        if not self._active:
            return None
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
        if not trigger_events:
            return
        frame = observation.get("head")
        if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[-1] != 3 or frame.dtype != np.uint8:
            LOGGER.debug("Recovery VLM skipped frame: missing valid head RGB observation.")
            if trigger_events:
                try:
                    self._emit({
                        "event": "inference_skipped",
                        "run_id": self.run_id,
                        "provider": self.config.provider,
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
            return None
        # Freeze the observation immediately at the trigger, never in the HTTP
        # worker: camera buffers may be reused before slow inference starts.
        snapshot = [{"elapsed_s": elapsed_s, "frame": np.array(frame, copy=True, order="C")}]
        return self._enqueue_job({
            "episode_index": self._episode_index,
            "attempt_index": self._attempt_index,
            "elapsed_s": elapsed_s,
            "sample_index": self._sample_count,
            "frames": snapshot,
            "trigger_events": trigger_events,
        })

    def request_analysis(
        self,
        observation: dict[str, Any],
        trigger_events: list[dict[str, Any]],
        now: float | None = None,
    ) -> int | None:
        """Queue an explicit manual recovery diagnosis using the current head frame."""
        return self.update(observation, trigger_events=trigger_events, now=now)

    def begin_completion_tracking(
        self,
        observation: dict[str, Any],
        recovery_language_id: str | None,
    ) -> bool:
        """Capture the recovery-switch head frame as the completion comparison baseline."""
        frame = observation.get("head")
        if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[-1] != 3 or frame.dtype != np.uint8:
            LOGGER.warning("Completion VLM baseline unavailable: missing valid head RGB observation.")
            return False
        definition = self.task_profile.recovery_expectation(recovery_language_id)
        with self._write_lock:
            self._completion_initial_frame = np.array(frame, copy=True, order="C")
            self._completion_started_t = time.monotonic()
            self._completion_recovery_language_id = recovery_language_id
            self._completion_expectation = str(definition["expectation"])
        return True

    def request_completion(
        self,
        observation: dict[str, Any],
        recovery_language_id: str | None,
        now: float | None = None,
        *,
        check_interval_s: float | None = None,
        recovery_replan_count: int | None = None,
    ) -> int | None:
        """Queue a completion-VLM comparison using the stored switch frame and current frame."""
        if not self.expectation_switch:
            return None
        current = observation.get("head")
        if (
            not isinstance(current, np.ndarray)
            or current.ndim != 3
            or current.shape[-1] != 3
            or current.dtype != np.uint8
        ):
            LOGGER.debug("Completion VLM skipped: missing valid current head RGB observation.")
            return None
        now = time.monotonic() if now is None else now
        definition = self.task_profile.recovery_expectation(recovery_language_id)
        with self._write_lock:
            initial = self._completion_initial_frame
            started_t = self._completion_started_t
            language_id = self._completion_recovery_language_id
            expectation_id = self._completion_expectation
        if initial is None or started_t is None or expectation_id != definition["expectation"]:
            LOGGER.warning("Completion VLM skipped: no matching recovery-start baseline.")
            return None
        elapsed_s = max(now - started_t, 1e-3)
        return self._enqueue_job({
            "kind": "completion_expectation",
            "episode_index": self._episode_index,
            "attempt_index": self._attempt_index,
            "elapsed_s": elapsed_s,
            "sample_index": 0,
            "frames": [
                {"elapsed_s": 0.0, "frame": initial},
                {"elapsed_s": elapsed_s, "frame": np.array(current, copy=True, order="C")},
            ],
            "trigger_events": [],
            "recovery_language_id": language_id,
            "expectation": expectation_id,
            "check_interval_s": check_interval_s,
            "recovery_replan_count": recovery_replan_count,
        })

    def clear_completion_tracking(self) -> None:
        with self._write_lock:
            self._clear_completion_tracking_locked()

    def _clear_completion_tracking_locked(self) -> None:
        self._completion_initial_frame = None
        self._completion_started_t = None
        self._completion_recovery_language_id = None
        self._completion_expectation = None

    def _enqueue_job(self, job: dict[str, Any]) -> int:
        with self._write_lock:
            request_id = self._next_request_id
            self._next_request_id += 1
        job["request_ids"] = [request_id]
        job["request_id"] = request_id
        try:
            pending = self._jobs.get_nowait()
        except queue.Empty:
            pending = None
        if pending is not None:
            job["trigger_events"] = [*pending["trigger_events"], *job["trigger_events"]]
            job["request_ids"] = [*pending.get("request_ids", [pending.get("request_id")]), *job["request_ids"]]
            self._jobs.task_done()
        self._jobs.put_nowait(job)
        return request_id

    def close(self) -> None:
        self._active = False
        self._stop.set()
        if self._thread is not None:
            # At shutdown, allow the in-flight request and one coalesced pending
            # request to finish within their configured HTTP timeout.
            self._thread.join(timeout=2 * self.config.request_timeout_s + 2.0)
            if self._thread.is_alive():
                LOGGER.debug("Recovery VLM HTTP worker is still finishing a request; recording shutdown continues.")

    def _emit_intervention_detected(
        self,
        *,
        detector_event: dict[str, Any],
        episode_index: int | None,
        attempt_index: int,
        sample_index: int,
        elapsed_s: float,
    ) -> None:
        """Persist the detector decision before waiting for provider inference."""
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
            "provider": self.config.provider,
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
            "head_frame_captured": True,
            "inference_queued": True,
        }
        try:
            self._emit(event)
        except Exception:
            LOGGER.exception("Recovery VLM could not write detector event; recording continues.")
        LOGGER.debug(
            "Recovery VLM trigger episode=%s source=%s kind=%s: %s; "
            "head frame frozen and %s inference queued",
            episode_index,
            source,
            detector_event.get("kind", "unknown"),
            detector_log,
            self.config.provider,
        )

    def _encode_image(self, frame: np.ndarray) -> str:
        from PIL import Image

        buffer = io.BytesIO()
        Image.fromarray(frame).save(buffer, format="JPEG", quality=self.config.jpeg_quality)
        return base64.b64encode(buffer.getvalue()).decode("ascii")

    @staticmethod
    def _detector_prompt_trigger(trigger_events: list[dict[str, Any]]) -> str:
        """Map detector metadata to the shared single-image prompt context."""
        for event in trigger_events:
            source = str(event.get("source", "")).lower()
            kind = str(event.get("kind", "")).lower()
            if source in {"sam2", "placement"} and kind == "placement_misaligned":
                return "sam2_placement_misaligned"
        for event in trigger_events:
            source = str(event.get("source", "")).lower()
            kind = str(event.get("kind", "")).lower()
            if source == "sam2" and kind == "placement_tracking_lost":
                return "sam2_tracking_lost"
            if source == "vlac" and kind in {
                "value_stalled",
                "negative_progress",
                "stall",
                "stalled",
                "regressed",
                "stage1_timeout",
                "stage2_timeout",
            }:
                return "vlac_stalled"
        return "none"

    @staticmethod
    def _detector_prompt_context(trigger_events: list[dict[str, Any]]) -> str:
        lines = []
        for event in trigger_events:
            previous_language = event.get("previous_recovery_language_id")
            if not previous_language:
                continue
            source = str(event.get("source", "unknown"))
            kind = str(event.get("kind", "unknown"))
            reason = str(event.get("reason", "")).strip()
            line = f"{source}/{kind}: {reason}" if reason else f"{source}/{kind}"
            line += f"; 上一次恢复 language={previous_language}"
            lines.append(line)
        return "\n".join(lines)

    @staticmethod
    def _has_sam2_placement_misalignment(job: dict[str, Any]) -> bool:
        return RecoveryVLMMonitor._detector_prompt_trigger(job["trigger_events"]) == "sam2_placement_misaligned"

    def _apply_detector_constraints(self, job: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
        """Make authoritative geometric detector decisions override VLM ambiguity."""
        if not self._has_sam2_placement_misalignment(job):
            return result
        override = self.task_profile.sam2_misaligned_override
        if not override:
            return result
        if (
            override.get("only_if_no_failure")
            and result.get("failure_detected") is True
            and result.get("recovery_language_id") in self.task_profile.recovery_languages
        ):
            return result

        constrained = dict(result)
        constrained["failure_detected"] = True
        constrained["failure_reason_id"] = override["failure_reason_id"]
        constrained["recovery_language_id"] = override["recovery_language_id"]
        constrained["recovery_language"] = self.task_profile.recovery_languages[
            constrained["recovery_language_id"]
        ]
        if self.expectation_switch:
            constrained["expectation"] = self.task_profile.recovery_expectation(
                constrained["recovery_language_id"]
            )["expectation"]
        constrained["detector_override"] = "sam2_placement_misaligned"
        constrained["vlm_failure_reason_id"] = result.get("failure_reason_id")
        constrained["vlm_recovery_language_id"] = result.get("recovery_language_id")
        constrained["evidence"] = override["evidence"]
        return constrained

    def _build_single_image_prompt(
        self,
        trigger: str = "none",
        context: str = "",
        *,
        include_expectation: bool = False,
    ) -> str:
        """Load the benchmark prompt so rollout and standalone tests cannot diverge."""
        try:
            from recovery_vlm_single_image import build_intervention_prompt
        except ModuleNotFoundError:
            shared_scripts = Path(__file__).resolve().parents[3] / "scripts"
            if str(shared_scripts) not in __import__("sys").path:
                __import__("sys").path.insert(0, str(shared_scripts))
            try:
                from recovery_vlm_single_image import build_intervention_prompt
            except ModuleNotFoundError as exc:
                raise RuntimeError(
                    f"Could not import the shared recovery prompt from {shared_scripts}"
                ) from exc
        if self.task_profile.profile_id == DEFAULT_TASK_PROFILE:
            return build_intervention_prompt(
                self.task,
                trigger,
                context,
                include_expectation=include_expectation,
            )
        return build_intervention_prompt(
            self.task,
            trigger,
            context,
            include_expectation=include_expectation,
            task_profile=self.task_profile.profile_id,
        )

    def _build_completion_prompt(self, job: dict[str, Any]) -> str:
        try:
            from recovery_vlm_single_image import build_completion_prompt
        except ModuleNotFoundError:
            shared_scripts = Path(__file__).resolve().parents[3] / "scripts"
            if str(shared_scripts) not in __import__("sys").path:
                __import__("sys").path.insert(0, str(shared_scripts))
            from recovery_vlm_single_image import build_completion_prompt
        definition = self.task_profile.recovery_expectation(job.get("recovery_language_id"))
        if self.task_profile.profile_id == DEFAULT_TASK_PROFILE:
            return build_completion_prompt(
                self.task,
                job.get("recovery_language_id"),
                definition["expectation"],
                definition["description"],
            )
        return build_completion_prompt(
            self.task,
            job.get("recovery_language_id"),
            definition["expectation"],
            definition["description"],
            task_profile=self.task_profile.profile_id,
        )

    @staticmethod
    def _extract_deepseek_content(response_json: dict[str, Any]) -> str:
        try:
            message = response_json["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError("DeepSeek response does not contain choices[0].message") from exc
        if not isinstance(message, dict):
            raise ValueError("DeepSeek response message is not an object")
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            return content
        if isinstance(content, list):
            parts = [
                block.get("text", "")
                for block in content
                if isinstance(block, dict) and isinstance(block.get("text", ""), str)
            ]
            joined = "".join(parts)
            if joined.strip():
                return joined
        reasoning = message.get("reasoning_content")
        if isinstance(reasoning, str) and reasoning.strip():
            return reasoning
        finish_reason = None
        choices = response_json.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            finish_reason = choices[0].get("finish_reason")
        raise ValueError(f"DeepSeek response content is empty (finish_reason={finish_reason!r})")

    def _infer_qwen(self, job: dict[str, Any]) -> dict[str, Any]:
        is_completion = job.get("kind") == "completion_expectation"
        payload = {
            "task": self.task,
            "max_new_tokens": self.config.max_new_tokens,
            "trigger_events": job["trigger_events"],
            "frames": [
                {"elapsed_s": item["elapsed_s"], "image": self._encode_image(item["frame"])}
                for item in job["frames"]
            ],
        }
        if self.task_profile.profile_id != DEFAULT_TASK_PROFILE:
            payload["task_profile"] = self.task_profile.profile_id
        if is_completion:
            payload["prompt_mode"] = "completion_expectation"
            payload["recovery_language_id"] = job.get("recovery_language_id")
            payload["expectation"] = job["expectation"]
        elif self.expectation_switch:
            payload["prompt_mode"] = "intervention_expectation"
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
        if is_completion:
            try:
                from recovery_vlm_single_image import parse_completion_result
            except ModuleNotFoundError:
                shared_scripts = Path(__file__).resolve().parents[3] / "scripts"
                if str(shared_scripts) not in __import__("sys").path:
                    __import__("sys").path.insert(0, str(shared_scripts))
                from recovery_vlm_single_image import parse_completion_result
            result = parse_completion_result(json.dumps(response_json, ensure_ascii=False))
        else:
            result = parse_vlm_json(
                json.dumps(response_json, ensure_ascii=False),
                require_expectation=self.expectation_switch,
                task_profile=self.task_profile,
            )
        result["raw_response"] = response_json.get("raw_response")
        if "server_inference_s" in response_json:
            result["server_inference_s"] = float(response_json["server_inference_s"])
        return result

    def _infer_deepseek(self, job: dict[str, Any]) -> dict[str, Any]:
        trigger_events = job["trigger_events"]
        is_completion = job.get("kind") == "completion_expectation"
        if is_completion:
            prompt = self._build_completion_prompt(job)
            image_parts = [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{self._encode_image(item['frame'])}"
                    },
                }
                for item in job["frames"]
            ]
        else:
            prompt = self._build_single_image_prompt(
                self._detector_prompt_trigger(trigger_events),
                self._detector_prompt_context(trigger_events),
                include_expectation=self.expectation_switch,
            )
            image_parts = [{
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{self._encode_image(job['frames'][0]['frame'])}"
                },
            }]

        def call(text_prompt: str) -> tuple[str, dict[str, Any]]:
            payload = {
                "model": self.config.model,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": text_prompt},
                        *image_parts,
                    ],
                }],
                "temperature": 0,
                "max_tokens": self.config.max_new_tokens,
                "thinking": {"type": self.config.thinking},
                "response_format": {"type": "json_object"},
                "stream": False,
            }
            request = urllib.request.Request(
                self.config.base_url.rstrip("/") + "/chat/completions",
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {self.config.api_key}",
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                },
                method="POST",
            )
            started = time.monotonic()
            try:
                with urllib.request.urlopen(request, timeout=self.config.request_timeout_s) as response:
                    body = response.read(16 * 1024 * 1024 + 1)
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:2000]
                raise RuntimeError(f"DeepSeek API returned HTTP {exc.code}: {detail}") from exc
            except urllib.error.URLError as exc:
                raise RuntimeError(f"DeepSeek API request failed: {exc.reason}") from exc
            if len(body) > 16 * 1024 * 1024:
                raise ValueError("DeepSeek API response exceeds 16 MiB")
            response_json = json.loads(body.decode("utf-8"))
            if not isinstance(response_json, dict):
                raise ValueError("DeepSeek API response must be a JSON object")
            metadata = {
                "api_response_id": response_json.get("id"),
                "api_model": response_json.get("model"),
                "usage": response_json.get("usage"),
                "finish_reason": (
                    response_json.get("choices", [{}])[0].get("finish_reason")
                    if isinstance(response_json.get("choices"), list) and response_json.get("choices")
                    else None
                ),
                "request_s": round(time.monotonic() - started, 3),
            }
            try:
                raw_text = self._extract_deepseek_content(response_json)
            except ValueError as exc:
                # Keep the response metadata and let the structured-output
                # retry handle provider responses with an empty content field.
                metadata["content_error"] = str(exc)
                raw_text = ""
            metadata["raw_response"] = raw_text
            return raw_text, metadata

        raw_text, metadata = call(prompt)
        try:
            if is_completion:
                try:
                    from recovery_vlm_single_image import parse_completion_result
                except ModuleNotFoundError:
                    shared_scripts = Path(__file__).resolve().parents[3] / "scripts"
                    if str(shared_scripts) not in __import__("sys").path:
                        __import__("sys").path.insert(0, str(shared_scripts))
                    from recovery_vlm_single_image import parse_completion_result
                result = parse_completion_result(raw_text)
            else:
                result = parse_vlm_json(
                    raw_text,
                    require_expectation=self.expectation_switch,
                    task_profile=self.task_profile,
                )
        except Exception as first_exc:
            retry_prompt = (
                prompt
                + "\n\n这是结构化输出重试。只输出一个完整、合法、单层 JSON 对象，"
                "不要输出分析过程、Markdown、代码围栏或任何 JSON 之外的文字。"
            )
            try:
                retry_text, retry_metadata = call(retry_prompt)
                if is_completion:
                    try:
                        from recovery_vlm_single_image import parse_completion_result
                    except ModuleNotFoundError:
                        shared_scripts = Path(__file__).resolve().parents[3] / "scripts"
                        if str(shared_scripts) not in __import__("sys").path:
                            __import__("sys").path.insert(0, str(shared_scripts))
                        from recovery_vlm_single_image import parse_completion_result
                    result = parse_completion_result(retry_text)
                else:
                    result = parse_vlm_json(
                        retry_text,
                        require_expectation=self.expectation_switch,
                        task_profile=self.task_profile,
                    )
                retry_metadata["retry_after_parse_error"] = True
                retry_metadata["first_attempt"] = {
                    "raw_response": metadata.get("raw_response"),
                    "finish_reason": metadata.get("finish_reason"),
                    "request_s": metadata.get("request_s"),
                }
                retry_metadata["request_s"] = round(
                    float(metadata.get("request_s", 0)) + float(retry_metadata.get("request_s", 0)), 3
                )
                metadata = retry_metadata
            except Exception as retry_exc:
                raise ValueError(
                    f"DeepSeek diagnosis parse failed: first attempt: {first_exc}; "
                    f"retry: {retry_exc}"
                ) from retry_exc
        result.update({key: value for key, value in metadata.items() if key != "raw_response"})
        result["raw_response"] = metadata.get("raw_response")
        return result

    def _infer(self, job: dict[str, Any]) -> dict[str, Any]:
        if self.config.provider == "deepseek":
            return self._infer_deepseek(job)
        return self._infer_qwen(job)

    def _run_worker(self) -> None:
        while not self._stop.is_set() or not self._jobs.empty():
            try:
                job = self._jobs.get(timeout=0.1)
            except queue.Empty:
                continue
            started_t = time.monotonic()
            is_completion = job.get("kind") == "completion_expectation"
            event = {
                "event": "completion_prediction" if is_completion else "prediction",
                "run_id": self.run_id,
                "provider": self.config.provider,
                "request_id": job.get("request_id"),
                "request_ids": job.get("request_ids", [job.get("request_id")]),
                "episode_index": job["episode_index"], "attempt_index": job["attempt_index"],
                "sample_index": job["sample_index"], "elapsed_s": round(job["elapsed_s"], 3),
                "trigger_events": job["trigger_events"],
                "frame_count": len(job["frames"]),
                "frame_elapsed_s": [round(item["elapsed_s"], 3) for item in job["frames"]],
                "clip_duration_s": round(job["frames"][-1]["elapsed_s"] - job["frames"][0]["elapsed_s"], 3),
                "timestamp_utc": datetime.now(timezone.utc).isoformat(), "inference_s": None,
            }
            for metadata_key in ("check_interval_s", "recovery_replan_count"):
                if metadata_key in job:
                    event[metadata_key] = job[metadata_key]
            try:
                result = self._apply_detector_constraints(job, self._infer(job))
                event.update(result)
                event["inference_s"] = round(time.monotonic() - started_t, 3)
                recovery_language_id = result.get("recovery_language_id")
                choice_num = next(
                    (
                        choice
                        for choice, (_, lang_id) in self.task_profile.language_choices.items()
                        if lang_id == recovery_language_id
                    ),
                    None,
                )
                if not is_completion and self.task_profile.profile_id != DEFAULT_TASK_PROFILE:
                    event["choice"] = choice_num
                if not is_completion and recovery_language_id in self.task_profile.recovery_languages:
                    with self._write_lock:
                        self._latest_label = {
                            "failure_reason_id": str(result.get("failure_reason_id", "")),
                            "recovery_language_id": recovery_language_id,
                            "recovery_language": self.task_profile.recovery_languages[recovery_language_id],
                            "provider": self.config.provider,
                            **(
                                {"expectation": result["expectation"]}
                                if "expectation" in result
                                else {}
                            ),
                        }
                result_for_controller = {
                    "ok": True,
                    "request_id": job.get("request_id"),
                    **result,
                    "provider": self.config.provider,
                }
                with self._write_lock:
                    for request_id in job.get("request_ids", [job.get("request_id")]):
                        if request_id is not None:
                            self._results[int(request_id)] = result_for_controller
                if is_completion:
                    LOGGER.warning(
                        "Completion VLM episode=%s provider=%s: satisfies=%s, "
                        "expectation=%s, evidence=%s",
                        job["episode_index"],
                        self.config.provider,
                        result["satisfies_expectation"],
                        result["expectation"],
                        str(result["evidence"]).replace("\n", " "),
                    )
                else:
                    log_result = LOGGER.warning if result["failure_detected"] else LOGGER.info
                    if self.task_profile.profile_id != DEFAULT_TASK_PROFILE:
                        if self.expectation_switch:
                            log_result(
                                "Recovery VLM episode=%s provider=%s: choice=%s, judgment=%s, recovery_id=%s, "
                                "expectation=%s, evidence=%s",
                                job["episode_index"],
                                self.config.provider,
                                choice_num,
                                result["failure_reason_id"],
                                result["recovery_language_id"],
                                result.get("expectation"),
                                str(result["evidence"]).replace("\n", " "),
                            )
                        else:
                            log_result(
                                "Recovery VLM episode=%s provider=%s: choice=%s, judgment=%s, recovery_id=%s, "
                                "evidence=%s",
                                job["episode_index"],
                                self.config.provider,
                                choice_num,
                                result["failure_reason_id"],
                                result["recovery_language_id"],
                                str(result["evidence"]).replace("\n", " "),
                            )
                    elif self.expectation_switch:
                        log_result(
                            "Recovery VLM episode=%s provider=%s: judgment=%s, recovery_id=%s, "
                            "expectation=%s, evidence=%s",
                            job["episode_index"], self.config.provider,
                            result["failure_reason_id"], result["recovery_language_id"],
                            result.get("expectation"),
                            str(result["evidence"]).replace("\n", " "),
                        )
                    else:
                        log_result(
                            "Recovery VLM episode=%s provider=%s: judgment=%s, recovery_id=%s, "
                            "evidence=%s",
                            job["episode_index"], self.config.provider,
                            result["failure_reason_id"], result["recovery_language_id"],
                            str(result["evidence"]).replace("\n", " "),
                        )
            except Exception as exc:
                LOGGER.exception("Recovery VLM request failed; recording continues.")
                event.update({
                    "event": "completion_inference_error" if is_completion else "inference_error",
                    "error": f"{type(exc).__name__}: {exc}",
                })
                error_result = {
                    "ok": False,
                    "request_id": job.get("request_id"),
                    "error": f"{type(exc).__name__}: {exc}",
                    "provider": self.config.provider,
                }
                with self._write_lock:
                    for request_id in job.get("request_ids", [job.get("request_id")]):
                        if request_id is not None:
                            self._results[int(request_id)] = error_result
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
