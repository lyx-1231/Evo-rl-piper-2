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
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

LOGGER = logging.getLogger("recovery_vlm_service")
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
        result = _parse_and_validate(raw)
        language_id = result["recovery_language_id"]
        result["recovery_language"] = None if language_id is None else RECOVERY_LANGUAGES[language_id]
        result["raw_response"] = raw
        result["server_inference_s"] = round(time.monotonic() - started, 3)
        return result


def _validate_request(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("request body must be a JSON object")
    task = payload.get("task")
    frames = payload.get("frames")
    trigger_events = payload.get("trigger_events", [])
    max_new_tokens = payload.get("max_new_tokens", 160)
    if not isinstance(task, str) or not task.strip() or len(task) > 2000:
        raise ValueError("task must be a non-empty string of at most 2000 characters")
    if not isinstance(max_new_tokens, int) or isinstance(max_new_tokens, bool) or not 32 <= max_new_tokens <= 512:
        raise ValueError("max_new_tokens must be an integer between 32 and 512")
    if not isinstance(trigger_events, list):
        raise ValueError("trigger_events must be a list")
    if not isinstance(frames, list) or not 1 <= len(frames) <= 16:
        raise ValueError("frames must contain 1 to 16 timestamped head frames; restart the rollout client if it sends images.previous/current")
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
    return {
        "task": task,
        "trigger_events": trigger_events,
        "max_new_tokens": max_new_tokens,
        "frames": frames,
    }


def _build_content(request: dict[str, Any]) -> list[dict[str, Any]]:
    """Describe diagnosis rules and a chronological clip without loading the model."""
    reasons = "\n".join([
        "KETTLE_GRASP_FAILED: grasp/lift was attempted but the kettle was not securely lifted with the gripper",
        "KETTLE_TIPPED_OVER: the kettle is visibly tipped over",
        "KETTLE_PLACEMENT_MISALIGNED: placement was attempted but the kettle is off the center of the green plate",
        "NO_CLEAR_FAILURE: clear positive evidence of normal task progress or successful placement",
        "UNCERTAIN_FAILURE: an intervention was triggered but the visual cause is not established",
    ])
    languages = "\n".join(f"{key}: {value}" for key, value in RECOVERY_LANGUAGES.items())
    prompt = (
        "你是机器人把水壶放到绿色盘子中间任务的失败原因分析器。"
        "VLAC/SAM2 已触发干预；只分析原因和选择恢复指令，不重新决定是否触发。\n"
        f"原始任务：{request['task']}\n"
        f"触发事件上下文：{json.dumps(request['trigger_events'], ensure_ascii=False)}\n"
        "输入是按时间排序的近期 head 图像序列，每帧附 episode 时间。"
        "必须沿整段序列追踪水壶的位置、底部是否离开桌面、姿态及其与夹爪和绿色盘子的关系。"
        "重点判断水壶是否随着夹爪一起抬升、是否仍留在抓取前的位置；不能只比较首尾画面或泛泛描述画面有无变化。\n"
        "场景 A：VLAC 长期无进展或进展回退。检查序列是否出现夹爪接近/尝试夹取水壶后抬升或退回，"
        "而水壶仍在原处、仍受桌面支撑、没有随夹爪被稳定提起。若这些证据清楚，判为 KETTLE_GRASP_FAILED，"
        "选择 REGRASP_KETTLE_FROM_ABOVE。夹爪离开而水壶未离开原位就是重要失败证据，"
        "不能因为水壶位置未变就说没有失败。若清楚看到提起后脱离夹爪并落回桌面，且水壶直立，"
        "也使用该重新抓取指令，并在 evidence 中说明滑落。"
        "仅有 VLAC 停滞告警或静止水壶、没有看到抓取尝试，不能强行断言抓取失败；"
        "短暂等待、遮挡或序列未覆盖抓取动作时应为 UNCERTAIN_FAILURE。\n"
        "场景 B：观察到水壶姿态异常。无论由哪种事件触发，检查水壶是否侧倒、横躺、底部不再正常支撑，"
        "并用序列判断翻倒过程或持续侧倒姿态。明确翻倒时判为 KETTLE_TIPPED_OVER，"
        "选择 UPRIGHT_KETTLE_THEN_REGRASP；不能把倾斜视角、遮挡、正常抓持倾斜误判成侧倒。"
        "明确侧倒优先于重新抓取或调整放置，因为必须先扶正。此场景是视觉诊断分支，不代表新增姿态触发器。\n"
        "场景 C：SAM2 判断放置偏移。结合 placement_misaligned 事件及序列，检查是否已发生放下/松爪，"
        "水壶是否落在盘外或偏离绿色盘子中心；证据支持时判为 KETTLE_PLACEMENT_MISALIGNED，"
        "选择 REGRASP_KETTLE_AND_REPLACE_ON_PLATE。若水壶仍在原抓取位置且有空抓证据，应按场景 A，"
        "不能仅因物体尚未到盘子上就判断放置失败。placement_tracking_lost 只表示定位丢失，"
        "不等于放置偏移；仍在搬运途中、盘子被遮挡或图像与检测冲突且无法辨别时为 UNCERTAIN_FAILURE。\n"
        "三类场景必须由可见证据区分，告警只提供上下文。图像平面上的高度变化本身不证明实际抬升。"
        "序列太短、物体/夹爪不可见或动作阶段不明时保留不确定，不能编造抓取动作。"
        "NO_CLEAR_FAILURE 仅用于有明确正常进展或成功放置的正面证据，"
        "不能以‘前后画面没变’或‘没有看到翻倒’作为该结论。\n"
        f"固定失败原因 ID：\n{reasons}\n"
        f"固定恢复 language ID 和英文文本（只能选择 ID，不得改写文本）：\n{languages}\n"
        "KETTLE_GRASP_FAILED 必须对应 REGRASP_KETTLE_FROM_ABOVE；"
        "KETTLE_TIPPED_OVER 必须对应 UPRIGHT_KETTLE_THEN_REGRASP；"
        "KETTLE_PLACEMENT_MISALIGNED 必须对应 REGRASP_KETTLE_AND_REPLACE_ON_PLATE。"
        "NO_CLEAR_FAILURE 或 UNCERTAIN_FAILURE 的 recovery_language_id 必须为 null，failure_detected 必须为 false。"
        "只输出单个 JSON 对象，不要 Markdown，字段为：failure_detected (boolean), failure_reason_id, "
        "recovery_language_id (string or null), confidence (0到1), evidence (简短中文，"
        "说明关键帧时间、水壶位置/姿态与夹爪或盘子的关系，证据不足时说明缺失什么)。"
    )
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for index, frame in enumerate(request["frames"], start=1):
        content.extend([
            {"type": "text", "text": f"head 第 {index}/{len(request['frames'])} 帧，episode t={frame['elapsed_s']:.3f}s："},
            {"type": "image", "image": _decode_image(frame["image"])},
        ])
    return content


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


def _parse_and_validate(text: str) -> dict[str, Any]:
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
    reason_id = result.get("failure_reason_id")
    language_id = result.get("recovery_language_id")
    confidence = result.get("confidence")
    evidence = result.get("evidence", "")
    if not isinstance(detected, bool) or reason_id not in FAILURE_REASONS:
        raise ValueError("model returned invalid detection fields")
    if detected:
        if reason_id not in REASON_TO_LANGUAGE or language_id != REASON_TO_LANGUAGE[reason_id]:
            raise ValueError("model returned an invalid reason/language mapping")
    elif reason_id not in {"NO_CLEAR_FAILURE", "UNCERTAIN_FAILURE"} or language_id is not None:
        raise ValueError("non-failure response must use a null recovery language")
    if not isinstance(confidence, (int, float)) or isinstance(confidence, bool) or not 0 <= confidence <= 1:
        raise ValueError("model returned invalid confidence")
    if not isinstance(evidence, str):
        raise ValueError("model returned invalid evidence")
    return {
        "failure_detected": detected,
        "failure_reason_id": reason_id,
        "recovery_language_id": language_id,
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
