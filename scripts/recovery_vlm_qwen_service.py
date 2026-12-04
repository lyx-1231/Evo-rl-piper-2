#!/usr/bin/env python3
"""Local Qwen3-VL HTTP service for advisory robot recovery diagnosis.

Run inside the dedicated `qwenvl` Conda environment. This process receives images/text over
HTTP and never connects to or controls a robot. It uses only Python's standard HTTP server in
addition to the model environment's torch/transformers/Pillow dependencies.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import io
import json
import logging
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

# Keep these aliases available for clients/tests using the service contract.
from recovery_vlm_single_image import (
    FAILURE_REASONS as FAILURE_REASONS,
    RECOVERY_EXPECTATIONS as RECOVERY_EXPECTATIONS,
    RECOVERY_LANGUAGES as RECOVERY_LANGUAGES,
    REASON_TO_LANGUAGE as REASON_TO_LANGUAGE,
    _parse_and_validate as _parse_and_validate,
    build_completion_prompt,
    build_intervention_prompt,
    build_prompt,
    parse_completion_result,
    parse_result,
    recovery_expectation,
)

LOGGER = logging.getLogger("recovery_vlm_service")
_MAX_IMAGE_BYTES = 12 * 1024 * 1024
_MAX_REQUEST_BYTES = 52 * 1024 * 1024


class QwenRuntime:
    def __init__(self, model_path: Path, device_map: str):
        self.model_path = model_path.expanduser()
        self.device_map = device_map
        self.processor = None
        self.model = None
        self._inference_lock = threading.Lock()

    def load(self) -> None:
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        model_path = self.model_path
        if not (model_path / "config.json").is_file():
            snapshots = model_path / "snapshots"
            candidates = sorted(
                (item for item in snapshots.iterdir() if (item / "config.json").is_file()),
                key=lambda item: item.stat().st_mtime,
                reverse=True,
            ) if snapshots.is_dir() else []
            if not candidates:
                raise FileNotFoundError(f"No local config.json found under model path: {model_path}")
            model_path = candidates[0]
        if self.device_map != "cpu" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Use --device-map cpu only for slow debugging.")
        LOGGER.info("Loading local Qwen3-VL model from %s", model_path)
        self.processor = AutoProcessor.from_pretrained(str(model_path), local_files_only=True)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            str(model_path), dtype="auto", device_map=self.device_map, local_files_only=True
        )
        self.model.eval()
        LOGGER.info("Qwen model loaded and ready.")

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        import torch

        if self.processor is None or self.model is None:
            raise RuntimeError("Qwen runtime is not loaded")
        request = _validate_request(payload)
        content = _build_content(request)
        messages = [{"role": "user", "content": content}]
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
        ).to(self.model.device)
        started = time.monotonic()
        # The HTTP server is threaded; serialize generate() to avoid concurrent GPU allocations.
        with self._inference_lock, torch.inference_mode():
            generated = self.model.generate(
                **inputs, do_sample=False, max_new_tokens=request["max_new_tokens"]
            )
        trimmed = [out[len(ids):] for ids, out in zip(inputs.input_ids, generated, strict=True)]
        raw = self.processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        if request["prompt_mode"] == "raw":
            result = {"text": raw}
        elif request["prompt_mode"] == "completion_expectation":
            result = parse_completion_result(raw)
        else:
            result = parse_result(
                raw,
                require_expectation=request["prompt_mode"] == "intervention_expectation",
                task_profile=request["task_profile"],
            )
        result["raw_response"] = raw
        result["server_inference_s"] = round(time.monotonic() - started, 3)
        return result


def _validate_request(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("request body must be a JSON object")
    # Support direct prompt + base64 images requests from grasp_recovery.py
    if isinstance(payload.get("prompt"), str) and isinstance(payload.get("images"), list):
        prompt = payload["prompt"].strip()
        images = payload["images"]
        max_new_tokens = payload.get("max_new_tokens", 512)
        if not prompt:
            raise ValueError("prompt must be non-empty")
        if not images or not all(isinstance(img, str) and img for img in images):
            raise ValueError("images must be a non-empty list of base64 image strings")
        if not isinstance(max_new_tokens, int) or isinstance(max_new_tokens, bool) or not 32 <= max_new_tokens <= 512:
            raise ValueError("max_new_tokens must be an integer between 32 and 512")
        return {
            "prompt_mode": "raw",
            "prompt": prompt,
            "frames": [{"image": img} for img in images],
            "max_new_tokens": max_new_tokens,
        }
    task = payload.get("task")
    frames = payload.get("frames")
    trigger_events = payload.get("trigger_events", [])
    max_new_tokens = payload.get("max_new_tokens", 512)
    prompt_mode = payload.get("prompt_mode", "intervention")
    task_profile = payload.get("task_profile", "kettle_green_plate")
    if not isinstance(task_profile, str) or not task_profile.strip():
        raise ValueError("task_profile must be a non-empty string")
    task_profile = task_profile.strip()
    if not isinstance(task, str) or not task.strip() or len(task) > 2000:
        raise ValueError("task must be a non-empty string of at most 2000 characters")
    if not isinstance(max_new_tokens, int) or isinstance(max_new_tokens, bool) or not 32 <= max_new_tokens <= 512:
        raise ValueError("max_new_tokens must be an integer between 32 and 512")
    if not isinstance(trigger_events, list):
        raise ValueError("trigger_events must be a list")
    if prompt_mode not in {"intervention", "intervention_expectation", "completion_expectation"}:
        raise ValueError("unsupported prompt_mode")
    expected_frame_count = 2 if prompt_mode == "completion_expectation" else 1
    if not isinstance(frames, list) or len(frames) != expected_frame_count:
        if prompt_mode == "intervention":
            raise ValueError(
                "frames must contain exactly one current head frame; restart the rollout "
                "client if it sends history or images.previous/current"
            )
        raise ValueError(
            f"{prompt_mode} requires exactly {expected_frame_count} head frame(s)"
        )
    previous_t = -math.inf
    for frame in frames:
        if not isinstance(frame, dict) or not isinstance(frame.get("image"), str):
            raise ValueError("each frame must contain a base64 image string")
        elapsed_s = frame.get("elapsed_s")
        if (
            not isinstance(elapsed_s, (int, float)) or isinstance(elapsed_s, bool)
            or not math.isfinite(elapsed_s) or elapsed_s < 0 or elapsed_s <= previous_t
        ):
            raise ValueError("frames.elapsed_s must be finite, nonnegative and strictly increasing")
        previous_t = elapsed_s
    request = {
        "task": task,
        "task_profile": task_profile,
        "trigger_events": trigger_events,
        "max_new_tokens": max_new_tokens,
        "frames": frames,
        "prompt_mode": prompt_mode,
    }
    if prompt_mode == "completion_expectation":
        recovery_language_id = payload.get("recovery_language_id")
        expectation = payload.get("expectation")
        if recovery_language_id is not None and not isinstance(recovery_language_id, str):
            raise ValueError("recovery_language_id must be a string or null")
        from recovery_vlm_single_image import _get_profile_vocab

        vocab = _get_profile_vocab(task_profile)
        if recovery_language_id is not None and recovery_language_id not in vocab["recovery_languages"]:
            raise ValueError("recovery_language_id is not a supported recovery language")
        expected = recovery_expectation(recovery_language_id, task_profile=task_profile)
        if expectation != expected["expectation"]:
            raise ValueError(
                f"expectation must be {expected['expectation']!r} for this recovery language"
            )
        request["recovery_language_id"] = recovery_language_id
        request["expectation"] = expectation
        request["expectation_description"] = expected["description"]
    return request


def _build_content(request: dict[str, Any]) -> list[dict[str, Any]]:
    """Use the standalone benchmark prompt with authoritative detector context."""
    images = [_decode_image(frame["image"]) for frame in request["frames"]]
    for image in images:
        image.thumbnail((640, 640), Image.Resampling.LANCZOS)
    if request["prompt_mode"] == "raw":
        content: list[dict[str, Any]] = [{"type": "text", "text": request["prompt"]}]
        for image in images:
            content.append({"type": "image", "image": image})
        return content
    if request["prompt_mode"] == "completion_expectation":
        return [
            {
                "type": "text",
                "text": build_completion_prompt(
                    request["task"],
                    request["recovery_language_id"],
                    request["expectation"],
                    request["expectation_description"],
                    task_profile=request["task_profile"],
                ),
            },
            {"type": "image", "image": images[0]},
            {"type": "image", "image": images[1]},
        ]

    image = images[0]
    trigger = "none"
    context_lines = []
    for event in request.get("trigger_events", []):
        source = str(event.get("source", "")).lower()
        kind = str(event.get("kind", "")).lower()
        reason = str(event.get("reason", "")).strip()
        previous_language = event.get("previous_recovery_language_id")
        if previous_language:
            prefix = f"{source}/{kind}: {reason}" if reason else f"{source}/{kind}"
            context_lines.append(
                f"{prefix}; 上一次恢复 language={previous_language}。"
            )
        if source in {"sam2", "placement"} and kind == "placement_misaligned":
            trigger = "sam2_placement_misaligned"
            break
        if source == "sam2" and kind == "placement_tracking_lost":
            trigger = "sam2_tracking_lost"
        elif source == "vlac" and kind in {
            "value_stalled",
            "negative_progress",
            "stall",
            "stalled",
            "regressed",
            "stage1_timeout",
            "stage2_timeout",
        }:
            trigger = "vlac_stalled"
    return [
        {
            "type": "text",
            "text": build_intervention_prompt(
                request["task"],
                trigger,
                "\n".join(context_lines),
                include_expectation=request["prompt_mode"] == "intervention_expectation",
                task_profile=request["task_profile"],
            ),
        },
        {"type": "image", "image": image},
    ]


def _decode_image(encoded: str) -> Image.Image:
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("invalid base64 image") from exc
    if len(raw) > _MAX_IMAGE_BYTES:
        raise ValueError("image exceeds 12 MiB limit")
    try:
        image = Image.open(io.BytesIO(raw))
        if image.width * image.height > 20_000_000:
            raise ValueError("image exceeds 20 megapixel limit")
        image.load()
        return image.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("invalid image payload") from exc


class RecoveryHandler(BaseHTTPRequestHandler):
    runtime: QwenRuntime

    def do_GET(self) -> None:
        if self.path != "/health":
            self._send_json(404, {"error": "not found"})
            return
        self._send_json(200, {"status": "ok", "model": str(self.runtime.model_path)})

    def do_POST(self) -> None:
        if self.path != "/predict":
            self._send_json(404, {"error": "not found"})
            return
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            if content_length <= 0:
                raise ValueError("request body is empty")
            if content_length > _MAX_REQUEST_BYTES:
                self._send_json(413, {"error": "request exceeds 52 MiB limit"})
                return
            payload = json.loads(self.rfile.read(content_length).decode("utf-8"))
            result = self.runtime.predict(payload)
            self._send_json(200, result)
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
            self._send_json(400, {"error": f"{type(exc).__name__}: {exc}"})
        except Exception as exc:
            LOGGER.exception("Qwen request failed")
            self._send_json(500, {"error": f"{type(exc).__name__}: {exc}"})

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt: str, *args: Any) -> None:
        LOGGER.info("%s - %s", self.address_string(), fmt % args)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        default="/home/zhiyu/.cache/huggingface/hub/models--unsloth--Qwen3-VL-4B-Instruct",
        help="Local model snapshot or Hugging Face cache repository path.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind locally by default for safety.")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--device-map", default="auto")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    runtime = QwenRuntime(Path(args.model_path), args.device_map)
    runtime.load()
    handler_type = type("BoundRecoveryHandler", (RecoveryHandler,), {"runtime": runtime})
    server = ThreadingHTTPServer((args.host, args.port), handler_type)
    LOGGER.info("Qwen service ready at http://%s:%s (model=%s)", args.host, args.port, runtime.model_path)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        LOGGER.info("Stopping Qwen recovery service.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
