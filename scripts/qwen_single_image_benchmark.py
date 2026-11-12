#!/usr/bin/env python3
"""Standalone single-image Qwen3-VL diagnosis; no camera, HTTP or robot required.

Run with the qwenvl Python environment. The prompt, parser and vocabulary are shared
with the HTTP service, so standalone and rollout diagnosis use the same rules.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from recovery_vlm_single_image import RECOVERY_LANGUAGES, REASON_TO_LANGUAGE, TRIGGERS, build_prompt, parse_result

DEFAULT_MODEL = Path.home() / ".cache/huggingface/hub/models--unsloth--Qwen3-VL-4B-Instruct"


def resolve_model_path(path: Path) -> Path:
    path = path.expanduser().resolve()
    if (path / "config.json").is_file():
        return path
    snapshots = path / "snapshots"
    candidates = [p for p in snapshots.iterdir() if (p / "config.json").is_file()] if snapshots.is_dir() else []
    if not candidates:
        raise FileNotFoundError(f"No local model config.json under {path}")
    return max(candidates, key=lambda p: p.stat().st_mtime)


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return number


def save_report(report: dict[str, Any], output: Path | None) -> None:
    if output is not None:
        output = output.expanduser()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True, help="One local head RGB still image")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--device-map", default="cpu", choices=("cpu", "auto", "cuda:0"))
    parser.add_argument("--dtype", default="auto", choices=("auto", "float32", "float16", "bfloat16"))
    parser.add_argument("--task", default="Put the kettle in the center of the green plate.")
    parser.add_argument("--trigger", choices=tuple(TRIGGERS), default="none", help="Optional known detector context")
    parser.add_argument("--context", default="", help="Known facts only; omit for a pure single-image test")
    parser.add_argument("--max-image-side", type=positive_int, default=640, help="Resize down only, preserving aspect ratio")
    parser.add_argument("--max-new-tokens", type=positive_int, default=512)
    parser.add_argument("--repeat", type=positive_int, default=1, help="Repeated inference on the same image; model loads once")
    parser.add_argument("--output", type=Path, help="Optional standalone JSON report (overwrites this file)")
    parser.add_argument("--dry-run", action="store_true", help="Validate image and print prompt without loading model")
    args = parser.parse_args()
    started = time.perf_counter()
    image_path = args.image.expanduser().resolve()
    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    original_size = image.size
    image.thumbnail((args.max_image_side, args.max_image_side), Image.Resampling.LANCZOS)
    prompt = build_prompt(args.task, args.trigger, args.context)
    report: dict[str, Any] = {
        "created_at": datetime.now().astimezone().isoformat(),
        "image": str(image_path), "original_size": list(original_size), "input_image_size": list(image.size),
        "task": args.task, "trigger": args.trigger, "context": args.context,
        "device_map": args.device_map, "dtype": args.dtype, "model_path": str(args.model_path),
        "max_new_tokens": args.max_new_tokens, "prompt": prompt,
        "recovery_languages": RECOVERY_LANGUAGES, "reason_to_language": REASON_TO_LANGUAGE, "runs": [],
    }
    print(f"输入单张图像：{image_path}\n原始尺寸：{original_size}；传入 processor：{image.size}", flush=True)
    if args.dry_run:
        report["dry_run"] = True
        print(prompt, flush=True)
        save_report(report, args.output)
        return 0

    print(f"加载本地模型，device_map={args.device_map}，dtype={args.dtype} …", flush=True)
    load_started = time.perf_counter()
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    model_path = resolve_model_path(args.model_path)
    if args.device_map == "cuda:0" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; use --device-map cpu")
    processor = AutoProcessor.from_pretrained(str(model_path), local_files_only=True)
    dtype = args.dtype if args.dtype == "auto" else getattr(torch, args.dtype)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(model_path), dtype=dtype, device_map=args.device_map, local_files_only=True
    ).eval()
    report.update(model_path=str(model_path), model_load_s=time.perf_counter() - load_started,
                  actual_dtype=str(model.dtype), model_device=str(model.device),
                  torch_version=torch.__version__)
    print(f"模型加载耗时：{report['model_load_s']:.2f}s；实际 dtype：{model.dtype}", flush=True)
    messages = [{"role": "user", "content": [{"type": "text", "text": prompt}, {"type": "image", "image": image}]}]

    def synchronize() -> None:
        if args.device_map != "cpu" and torch.cuda.is_available():
            torch.cuda.synchronize()

    exit_code = 0
    for index in range(args.repeat):
        print(f"开始单图推理 {index + 1}/{args.repeat} …", flush=True)
        run: dict[str, Any] = {"index": index + 1}
        run_started = time.perf_counter()
        try:
            inputs = processor.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
            ).to(model.device)
            synchronize()
            generation_started = time.perf_counter()
            run["preprocess_s"] = generation_started - run_started
            run["input_tokens"] = int(inputs.input_ids.shape[-1])
            grid = inputs.get("image_grid_thw")
            run["image_grid_thw"] = grid.tolist() if grid is not None else None
            with torch.inference_mode():
                generated = model.generate(**inputs, do_sample=False, max_new_tokens=args.max_new_tokens)
            synchronize()
            run["generation_s"] = time.perf_counter() - generation_started
            trimmed = generated[:, inputs.input_ids.shape[-1]:]
            run["output_tokens"] = int(trimmed.shape[-1])
            run["output_tokens_per_s"] = run["output_tokens"] / max(run["generation_s"], 1e-9)
            run["hit_token_limit"] = run["output_tokens"] >= args.max_new_tokens
            raw = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
            run["raw_response"] = raw
            print(f"模型原始输出：\n{raw}", flush=True)
            result = parse_result(raw)
            run["result"] = result
            print(f"失败原因：{result['failure_reason_id']}；自评置信度：{result['confidence']:.2f}\n"
                  f"证据：{result['evidence']}\n恢复 ID：{result['recovery_language_id']}\n"
                  f"Recovery language：{result['recovery_language']}", flush=True)
        except Exception as exc:
            run["error"] = f"{type(exc).__name__}: {exc}"
            print(f"本次测试失败：{run['error']}", flush=True)
            exit_code = 1
        run["total_s"] = time.perf_counter() - run_started
        report["runs"].append(run)
        report["total_wall_s"] = time.perf_counter() - started
        save_report(report, args.output)
        print(f"本次总耗时：{run['total_s']:.2f}s；生成耗时：{run.get('generation_s', 0):.2f}s；"
              f"输出 token 数：{run.get('output_tokens', 0)}", flush=True)
    if args.output:
        print(f"测试报告：{args.output.expanduser().resolve()}", flush=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
