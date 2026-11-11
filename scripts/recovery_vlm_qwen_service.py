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
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import torch
from PIL import Image, UnidentifiedImageError
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

LOGGER = logging.getLogger("recovery_vlm_service")
_ALLOWED_REASONS = {"none", "missed_grasp", "cup_slipped", "cup_tipped", "other", "uncertain"}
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
        if self.processor is None or self.model is None:
            raise RuntimeError("Qwen runtime is not loaded")
        request = _validate_request(payload)
        keys = request["camera_keys"]
        content: list[dict[str, Any]] = [{"type": "text", "text": "较早时刻（用于判断运动变化）："}]
        for key in keys:
            content.extend([
                {"type": "text", "text": f"较早时刻的 {key} 相机："},
                {"type": "image", "image": _decode_image(request["images"]["previous"][key])},
            ])
        content.append({"type": "text", "text": "当前时刻："})
        for key in keys:
            content.extend([
                {"type": "text", "text": f"当前的 {key} 相机："},
                {"type": "image", "image": _decode_image(request["images"]["current"][key])},
            ])

        options = "\n".join(f"{index}: {language}" for index, language in enumerate(request["recovery_languages"]))
        content.append({
            "type": "text",
            "text": (
                "你是机器人抓杯任务的视觉故障诊断助手。根据两台相机在较早时刻和当前时刻的画面，"
                "判断是否发生抓取失败、杯子滑落或杯子倾倒。只能根据画面证据判断；证据不足时选择 uncertain，不要猜。"
                f"\n原始任务：{request['task']}\n可选恢复 language（必须原样选择一个，不得改写）：\n{options}\n"
                "若没有明确失败，failure_detected=false 且 recovery_language_index=null。若检测到失败，"
                "failure_detected=true，并从选项中选一个最合适的索引。对不确定或不安全场景，优先选保守的人工检查选项。"
                "只输出单个 JSON 对象，不要 Markdown，字段为：failure_detected (boolean), "
                "failure_reason (none/missed_grasp/cup_slipped/cup_tipped/other/uncertain), "
                "recovery_language_index (integer or null), confidence (0到1), evidence (简短中文)。"
            ),
        })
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
        result = _parse_and_validate(raw, len(request["recovery_languages"]))
        index = result["recovery_language_index"]
        result["recovery_language"] = None if index is None else request["recovery_languages"][index]
        result["raw_response"] = raw
        result["server_inference_s"] = round(time.monotonic() - started, 3)
        return result


def _validate_request(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("request body must be a JSON object")
    task = payload.get("task")
    keys = payload.get("camera_keys")
    languages = payload.get("recovery_languages")
    images = payload.get("images")
    max_new_tokens = payload.get("max_new_tokens", 160)
    if not isinstance(task, str) or not task.strip() or len(task) > 2000:
        raise ValueError("task must be a non-empty string of at most 2000 characters")
    if not isinstance(keys, list) or len(keys) != 2:
        raise ValueError("camera_keys must contain two distinct camera names")
    if any(not isinstance(key, str) or not key.strip() for key in keys):
        raise ValueError("camera_keys must contain non-empty strings")
    if len(set(keys)) != 2:
        raise ValueError("camera_keys must contain two distinct camera names")
    if not isinstance(languages, list) or not 2 <= len(languages) <= 32:
        raise ValueError("recovery_languages must contain 2 to 32 options")
    if any(not isinstance(language, str) or not language.strip() for language in languages):
        raise ValueError("recovery_languages must contain non-empty strings")
    if not isinstance(max_new_tokens, int) or isinstance(max_new_tokens, bool) or not 32 <= max_new_tokens <= 512:
        raise ValueError("max_new_tokens must be an integer between 32 and 512")
    if not isinstance(images, dict) or set(images) != {"previous", "current"}:
        raise ValueError("images must contain previous and current frame maps")
    for time_key in ("previous", "current"):
        frames = images[time_key]
        if not isinstance(frames, dict) or set(frames) != set(keys):
            raise ValueError(f"images.{time_key} keys must match camera_keys")
        if any(not isinstance(frames[key], str) for key in keys):
            raise ValueError(f"images.{time_key} values must be base64 strings")
    return {
        "task": task,
        "camera_keys": keys,
        "recovery_languages": languages,
        "max_new_tokens": max_new_tokens,
        "images": images,
    }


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


def _parse_and_validate(text: str, option_count: int) -> dict[str, Any]:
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
        raise ValueError("model response did not contain a JSON object")
    detected = result.get("failure_detected")
    reason = result.get("failure_reason")
    index = result.get("recovery_language_index")
    confidence = result.get("confidence")
    evidence = result.get("evidence", "")
    if not isinstance(detected, bool) or reason not in _ALLOWED_REASONS:
        raise ValueError("model returned invalid detection fields")
    if index is not None and (not isinstance(index, int) or isinstance(index, bool)):
        raise ValueError("model returned invalid recovery_language_index")
    if detected and (index is None or not 0 <= index < option_count):
        raise ValueError("model selected an out-of-range recovery language")
    if not detected and index is not None:
        raise ValueError("model must return null language index when no failure is detected")
    if not isinstance(confidence, (int, float)) or isinstance(confidence, bool) or not 0 <= confidence <= 1:
        raise ValueError("model returned invalid confidence")
    if not isinstance(evidence, str):
        raise ValueError("model returned invalid evidence")
    return {
        "failure_detected": detected,
        "failure_reason": reason,
        "recovery_language_index": index,
        "confidence": float(confidence),
        "evidence": evidence,
    }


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
