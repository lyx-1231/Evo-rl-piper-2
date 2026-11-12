#!/usr/bin/env python3
"""Standalone DeepSeek single-image recovery diagnosis benchmark.

This script is intentionally independent from the robot rollout and the Qwen service.
It calls an OpenAI-compatible DeepSeek Chat Completions endpoint with one local image.
The prompt, response parser, failure reasons, and recovery-language mapping are shared
with ``scripts/qwen_single_image_benchmark.py`` through ``recovery_vlm_single_image``.

Example:
    export DEEPSEEK_API_KEY='YOUR_DEEPSEEK_API_KEY'
    python scripts/deepseek_single_image_benchmark.py \
        --image head-image-test/1.png \
        --output outputs/deepseek_single_image_test.json
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from recovery_vlm_single_image import (
    RECOVERY_LANGUAGES,
    REASON_TO_LANGUAGE,
    TRIGGERS,
    build_prompt,
    parse_result,
)


DEFAULT_BASE_URL = "https://api.deepseek.com/v1"
DEFAULT_MODEL = "deepseek-flash"
# Keep the key out of source control. Set DEEPSEEK_API_KEY in the shell or pass --api-key.
API_KEY_PLACEHOLDER = "YOUR_DEEPSEEK_API_KEY"
MAX_RESPONSE_BYTES = 16 * 1024 * 1024


class DiagnosisParseError(ValueError):
    """Keep the provider response available when structured diagnosis parsing fails."""

    def __init__(self, message: str, raw_text: str, metadata: dict[str, Any]):
        super().__init__(message)
        self.raw_text = raw_text
        self.metadata = metadata


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return number


def save_report(report: dict[str, Any], output: Path | None) -> None:
    if output is None:
        return
    output = output.expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def encode_image(image: Image.Image, image_format: str = "JPEG") -> str:
    buffer = io.BytesIO()
    image.save(buffer, format=image_format, quality=95, optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    mime = "image/jpeg" if image_format.upper() == "JPEG" else "image/png"
    return f"data:{mime};base64,{encoded}"


def chat_completions_url(base_url: str) -> str:
    return base_url.rstrip("/") + "/chat/completions"


def extract_content(response: dict[str, Any]) -> str:
    try:
        message = response["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("DeepSeek response does not contain choices[0].message.content") from exc

    if not isinstance(message, dict):
        raise ValueError("DeepSeek response message is not an object")
    content = message.get("content")
    if isinstance(content, str):
        if content.strip():
            return content
    # Reasoning-capable OpenAI-compatible endpoints may put the answer in
    # reasoning_content when content is empty. Use it as a compatibility
    # fallback; parse_result still validates the fixed diagnosis schema.
    reasoning = message.get("reasoning_content")
    if isinstance(reasoning, str) and reasoning.strip():
        return reasoning
    # Some OpenAI-compatible providers return content blocks instead of one string.
    if isinstance(content, list):
        text_parts = [
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and isinstance(block.get("text", ""), str)
        ]
        if all(isinstance(part, str) for part in text_parts):
            joined = "".join(text_parts)
            if joined.strip():
                return joined
    finish_reason = (
        response.get("choices", [{}])[0].get("finish_reason")
        if isinstance(response.get("choices"), list) and response.get("choices")
        else None
    )
    raise ValueError(f"DeepSeek response content is empty (finish_reason={finish_reason!r})")


def request_diagnosis(
    *,
    api_key: str,
    base_url: str,
    model: str,
    prompt: str,
    image: Image.Image,
    max_new_tokens: int,
    timeout_s: float,
    thinking: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    image_data_url = encode_image(image)

    def call(messages: list[dict[str, Any]], token_limit: int) -> tuple[str, dict[str, Any]]:
        payload = {
            "model": model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": token_limit,
            # This task is a short fixed-label classification. DeepSeek Flash
            # enables thinking by default; disabling it keeps max_tokens for
            # the JSON answer instead of consuming the whole budget in
            # reasoning_tokens.
            "thinking": {"type": thinking},
            # The shared prompt also explicitly requests JSON. This API option
            # makes the provider enforce that contract instead of returning prose.
            "response_format": {"type": "json_object"},
            "stream": False,
        }
        request = urllib.request.Request(
            chat_completions_url(base_url),
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            method="POST",
        )
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=timeout_s) as response:
                raw_body = response.read(MAX_RESPONSE_BYTES + 1)
                if len(raw_body) > MAX_RESPONSE_BYTES:
                    raise ValueError("DeepSeek response exceeds 16 MiB")
                decoded = json.loads(raw_body.decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:2000]
            raise RuntimeError(f"DeepSeek API returned HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"DeepSeek API request failed: {exc.reason}") from exc

        if not isinstance(decoded, dict):
            raise ValueError("DeepSeek API response must be a JSON object")
        metadata = {
            "api_response_id": decoded.get("id"),
            "api_model": decoded.get("model"),
            "usage": decoded.get("usage"),
            "finish_reason": (
                decoded.get("choices", [{}])[0].get("finish_reason")
                if isinstance(decoded.get("choices"), list) and decoded.get("choices")
                else None
            ),
            "request_s": round(time.perf_counter() - started, 3),
        }
        try:
            raw_text = extract_content(decoded)
        except ValueError as exc:
            # Keep the response metadata and let the structured-output retry
            # below handle empty content or provider-specific response shapes.
            metadata["content_error"] = str(exc)
            raw_text = ""
        metadata["raw_response"] = raw_text
        return raw_text, metadata

    messages = [{
        "role": "user",
        "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": image_data_url}},
        ],
    }]
    raw_text, metadata = call(messages, max_new_tokens)
    try:
        return parse_result(raw_text), metadata
    except Exception as first_exc:
        # A few DeepSeek-compatible deployments return prose or an empty final
        # content field on the first request. Retry with the same image and a
        # compact instruction so the requested JSON object fits the output budget.
        retry_prompt = (
            prompt
            + "\n\n这是结构化输出重试。只输出一个完整、合法、单层 JSON 对象，"
            "不要输出分析过程、Markdown、代码围栏或任何 JSON 之外的文字。"
        )
        retry_messages = [{
            "role": "user",
            "content": [
                {"type": "text", "text": retry_prompt},
                {"type": "image_url", "image_url": {"url": image_data_url}},
            ],
        }]
        try:
            retry_text, retry_metadata = call(retry_messages, max(max_new_tokens, 1024))
            result = parse_result(retry_text)
            retry_metadata["retry_after_parse_error"] = True
            retry_metadata["first_attempt"] = {
                "raw_response": metadata.get("raw_response"),
                "finish_reason": metadata.get("finish_reason"),
                "request_s": metadata.get("request_s"),
            }
            retry_metadata["request_s"] = round(
                float(metadata.get("request_s", 0)) + float(retry_metadata.get("request_s", 0)), 3
            )
            return result, retry_metadata
        except Exception as retry_exc:
            combined = (
                f"first attempt: {type(first_exc).__name__}: {first_exc}; "
                f"retry: {type(retry_exc).__name__}: {retry_exc}"
            )
            retry_metadata = locals().get("retry_metadata", metadata)
            retry_raw = locals().get("retry_text", "")
            combined_raw = f"[first attempt]\n{metadata.get('raw_response', '')}\n[retry]\n{retry_raw}"
            retry_metadata = dict(retry_metadata)
            retry_metadata["first_attempt"] = metadata
            raise DiagnosisParseError(combined, combined_raw, retry_metadata) from retry_exc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True, help="One local head RGB still image")
    parser.add_argument(
        "--api-key",
        default=os.environ.get("DEEPSEEK_API_KEY", API_KEY_PLACEHOLDER),
        help="DeepSeek API key; defaults to DEEPSEEK_API_KEY",
    )
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--thinking",
        choices=("disabled", "enabled"),
        default="disabled",
        help="DeepSeek thinking mode; disabled is recommended for short JSON classification",
    )
    parser.add_argument("--task", default="Put the kettle in the center of the green plate.")
    parser.add_argument("--trigger", choices=tuple(TRIGGERS), default="none")
    parser.add_argument("--context", default="", help="Known facts only; omit for a pure single-image test")
    parser.add_argument("--max-image-side", type=positive_int, default=640)
    # Leave enough output budget for reasoning-capable DeepSeek deployments to
    # finish the JSON object instead of stopping before message.content.
    parser.add_argument("--max-new-tokens", type=positive_int, default=1024)
    parser.add_argument("--timeout-s", type=float, default=120.0)
    parser.add_argument("--repeat", type=positive_int, default=1)
    parser.add_argument("--output", type=Path, help="Optional JSON report; overwritten on each run")
    parser.add_argument("--dry-run", action="store_true", help="Print the shared prompt without calling DeepSeek")
    args = parser.parse_args()

    if args.max_new_tokens < 32:
        parser.error("--max-new-tokens must be >= 32")
    if args.timeout_s <= 0:
        parser.error("--timeout-s must be > 0")
    if not args.dry_run and (not args.api_key or args.api_key == API_KEY_PLACEHOLDER):
        parser.error("set DEEPSEEK_API_KEY or pass --api-key before running inference")

    started = time.perf_counter()
    image_path = args.image.expanduser().resolve()
    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    original_size = image.size
    image.thumbnail((args.max_image_side, args.max_image_side), Image.Resampling.LANCZOS)
    prompt = build_prompt(args.task, args.trigger, args.context)
    report: dict[str, Any] = {
        "created_at": datetime.now().astimezone().isoformat(),
        "image": str(image_path),
        "original_size": list(original_size),
        "input_image_size": list(image.size),
        "task": args.task,
        "trigger": args.trigger,
        "context": args.context,
        "base_url": args.base_url,
        "model": args.model,
        "thinking": args.thinking,
        "max_new_tokens": args.max_new_tokens,
        "prompt": prompt,
        "recovery_languages": RECOVERY_LANGUAGES,
        "reason_to_language": REASON_TO_LANGUAGE,
        "runs": [],
    }

    print(f"输入单张图像：{image_path}\n原始尺寸：{original_size}；传入 API：{image.size}", flush=True)
    if args.dry_run:
        report["dry_run"] = True
        print(prompt, flush=True)
        save_report(report, args.output)
        return 0

    exit_code = 0
    for index in range(args.repeat):
        print(f"开始 DeepSeek 单图推理 {index + 1}/{args.repeat} …", flush=True)
        run: dict[str, Any] = {"index": index + 1}
        run_started = time.perf_counter()
        try:
            result, metadata = request_diagnosis(
                api_key=args.api_key,
                base_url=args.base_url,
                model=args.model,
                prompt=prompt,
                image=image,
                max_new_tokens=args.max_new_tokens,
                timeout_s=args.timeout_s,
                thinking=args.thinking,
            )
            run.update(metadata, result=result)
            print(f"模型原始输出：\n{metadata['raw_response']}", flush=True)
            print(
                f"失败原因：{result['failure_reason_id']}；自评置信度：{result['confidence']:.2f}\n"
                f"证据：{result['evidence']}\n恢复 ID：{result['recovery_language_id']}\n"
                f"Recovery language：{result['recovery_language']}",
                flush=True,
            )
        except Exception as exc:
            run["error"] = f"{type(exc).__name__}: {exc}"
            if isinstance(exc, DiagnosisParseError):
                run.update(exc.metadata)
                run["raw_response"] = exc.raw_text
            print(f"本次测试失败：{run['error']}", flush=True)
            exit_code = 1
        run["total_s"] = round(time.perf_counter() - run_started, 3)
        report["runs"].append(run)
        report["total_wall_s"] = round(time.perf_counter() - started, 3)
        save_report(report, args.output)
        print(f"本次总耗时：{run['total_s']:.2f}s；API 请求耗时：{run.get('request_s', 0):.2f}s", flush=True)

    if args.output:
        print(f"测试报告：{args.output.expanduser().resolve()}", flush=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
