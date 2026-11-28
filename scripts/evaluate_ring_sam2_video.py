#!/usr/bin/env python3
"""Render current ring-on-peg SAM2 decisions over an offline head video."""

from __future__ import annotations

import argparse
import base64
from collections import Counter
from dataclasses import asdict
from datetime import datetime
import json
import os
from pathlib import Path
import select
import subprocess
import time

import cv2
import numpy as np

from lerobot.scripts.placement_verifier import PlacementConfig, PlacementMonitor
from lerobot.utils.task_profiles import (
    apply_task_profile_to_placement_config,
    get_task_profile,
)


DEFAULT_VLAC_ROOT = "/home/zhiyu/project/VLAC"
DEFAULT_GROUNDED_SAM_ROOT = "/home/zhiyu/project/Grounded-SAM-2"
DEFAULT_PYTHON = "/home/zhiyu/miniconda3/envs/grounded_sam2/bin/python"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, help="Input raw head-camera video")
    parser.add_argument(
        "--output",
        default="",
        help="Output MP4 path (default: outputs/sam2_monitor/<video-stem>.mp4)",
    )
    parser.add_argument("--start-s", type=float, default=0.0)
    parser.add_argument("--end-s", type=float, default=None)
    parser.add_argument(
        "--sample-interval-s",
        type=float,
        default=1.0,
        help="Interval between SAM2 inference frames; decisions are held between samples.",
    )
    parser.add_argument(
        "--ground-truth",
        choices=("unknown", "success", "failure"),
        default="unknown",
        help="Optional episode outcome used for FP/FN classification.",
    )
    parser.add_argument("--python-executable", default=DEFAULT_PYTHON)
    parser.add_argument("--grounded-sam-root", default=DEFAULT_GROUNDED_SAM_ROOT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument(
        "--config-json",
        default="",
        help="Optional JSON object overriding PlacementConfig fields.",
    )
    parser.add_argument("--no-debug-images", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    if args.start_s < 0:
        parser.error("--start-s must be non-negative")
    if args.end_s is not None and args.end_s <= args.start_s:
        parser.error("--end-s must be greater than --start-s")
    if args.sample_interval_s <= 0:
        parser.error("--sample-interval-s must be positive")
    if args.max_samples < 0:
        parser.error("--max-samples must be non-negative")
    return args


def build_config(args: argparse.Namespace, debug_dir: Path) -> PlacementConfig:
    config = PlacementConfig(enable=True)
    apply_task_profile_to_placement_config(
        config,
        get_task_profile("insert_ring_onto_peg"),
        default_config=PlacementConfig(),
    )
    overrides = {}
    if args.config_json:
        loaded = json.loads(args.config_json)
        if not isinstance(loaded, dict):
            raise ValueError("--config-json must decode to an object")
        overrides = loaded
    for key, value in overrides.items():
        if not hasattr(config, key):
            raise ValueError(f"Unknown PlacementConfig field in --config-json: {key}")
        setattr(config, key, value)
    config.enable = True
    config.device = args.device
    config.grounded_sam_root = args.grounded_sam_root
    config.python_executable = args.python_executable
    config.debug_dir = "" if args.no_debug_images else str(debug_dir)
    return config


class RingWorkerClient:
    def __init__(
        self,
        *,
        config: PlacementConfig,
        grounded_sam_root: Path,
        output_dir: Path,
        timeout_s: float,
    ):
        self.config = config
        self.timeout_s = timeout_s
        self.worker_path = Path(config.worker_path).expanduser().resolve()
        self.python = Path(config.python_executable).expanduser().resolve()
        if not self.worker_path.is_file():
            raise FileNotFoundError(f"Ring worker not found: {self.worker_path}")
        if not self.python.is_file():
            raise FileNotFoundError(f"Grounded SAM Python not found: {self.python}")
        if not grounded_sam_root.is_dir():
            raise FileNotFoundError(f"Grounded SAM root not found: {grounded_sam_root}")

        self.log_path = output_dir / "sam2_worker.log"
        self._log = self.log_path.open("wb")
        env = {
            **os.environ,
            "PYTHONDONTWRITEBYTECODE": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
        self.process = subprocess.Popen(
            [str(self.python), "-u", str(self.worker_path)],
            cwd=str(grounded_sam_root),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._log,
            env=env,
            bufsize=0,
            start_new_session=True,
        )
        payload = {
            **asdict(config),
            "grounded_sam_root": str(grounded_sam_root.resolve()),
        }
        self._send(payload)
        ready = self._receive()
        if ready.get("type") != "ready":
            raise RuntimeError(ready.get("error", f"Unexpected worker reply: {ready}"))
        metadata = {
            "type": "ready",
            "decision_method": ready.get("decision_method"),
            "protocol_version": ready.get("protocol_version"),
        }
        if metadata["decision_method"] != "ring_on_peg":
            raise RuntimeError(f"Unexpected worker method: {metadata}")

    def _send(self, payload: dict) -> None:
        assert self.process.stdin is not None
        self.process.stdin.write(
            (json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n").encode()
        )
        self.process.stdin.flush()

    def _receive(self) -> dict:
        assert self.process.stdout is not None
        deadline = time.monotonic() + self.timeout_s
        chunks = bytearray()
        while b"\n" not in chunks:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"SAM2 worker did not respond within {self.timeout_s}s")
            ready, _, _ = select.select([self.process.stdout], [], [], remaining)
            if not ready:
                raise TimeoutError(f"SAM2 worker did not respond within {self.timeout_s}s")
            chunk = os.read(self.process.stdout.fileno(), 65536)
            if not chunk:
                raise RuntimeError(f"SAM2 worker exited with code {self.process.poll()}")
            chunks.extend(chunk)
        line, _, remainder = chunks.partition(b"\n")
        if remainder:
            raise RuntimeError("Unexpected extra SAM2 worker output")
        payload = json.loads(line)
        if payload.get("type") == "error":
            raise RuntimeError(payload.get("error", "SAM2 worker error"))
        return payload

    def infer(
        self,
        frame_rgb: np.ndarray,
        *,
        sample_id: int,
        timestamp_s: float,
    ) -> dict:
        frame = np.ascontiguousarray(frame_rgb, dtype=np.uint8)
        self._send(
            {
                "generation": 1,
                "sample_id": sample_id,
                "episode_id": 0,
                "preserve_target": False,
                "timestamp": timestamp_s,
                "verify": False,
                "frame": {
                    "shape": list(frame.shape),
                    "data": base64.b64encode(frame.tobytes()).decode("ascii"),
                },
            }
        )
        return self._receive()

    def close(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
        for stream in (self.process.stdin, self.process.stdout):
            if stream is not None:
                stream.close()
        self._log.close()


def draw_monitoring_overlay(
    frame: np.ndarray,
    result: dict,
    *,
    monitor_state: str,
    success_confirmed: bool,
    video_time_s: float,
    sample_time_s: float | None,
) -> np.ndarray:
    image = frame.copy()
    height, width = image.shape[:2]
    if result:
        bbox = result.get("ring_bbox")
        center = result.get("ring_center")
        peg_x = result.get("peg_center_x")
        peg_top = result.get("peg_top_y")
        seat_y = result.get("seat_y")
        if peg_x is not None and peg_top is not None and seat_y is not None:
            px = int(round(float(peg_x)))
            py1 = int(round(float(peg_top)))
            py2 = int(round(float(seat_y)))
            cv2.line(image, (px, py1), (px, py2), (0, 255, 255), 2)
            cv2.line(
                image,
                (max(0, px - 90), py2),
                (min(width - 1, px + 90), py2),
                (0, 255, 0),
                2,
            )
        if bbox is not None:
            x1, y1, x2, y2 = (int(round(float(v))) for v in bbox)
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 165, 255), 2)
        if center is not None:
            cx, cy = (int(round(float(v))) for v in center)
            cv2.circle(image, (cx, cy), 5, (0, 255, 255), -1)

    if success_confirmed:
        color = (0, 255, 0)
        monitor_text = "SUCCESS CONFIRMED"
    elif monitor_state == "verifying":
        color = (0, 255, 255)
        monitor_text = "VERIFYING"
    elif monitor_state in {"reacquiring", "tracking_lost"}:
        color = (0, 0, 255)
        monitor_text = monitor_state.upper()
    else:
        color = (255, 255, 0)
        monitor_text = monitor_state.upper()

    lines = [f"t={video_time_s:6.2f}s  {monitor_text}"]
    if result:
        verdict = str(result.get("verdict", "unknown"))
        source = str(result.get("source_status", "unknown"))
        lines.append(f"SAM2 {verdict} | {source}")
        if result.get("valid"):
            lines.append(
                "dx={:.1f}px  seat={:.1f}px  seated={}".format(
                    float(result.get("horizontal_offset", float("nan"))),
                    float(result.get("seat_clearance", float("nan"))),
                    result.get("seated"),
                )
            )
        else:
            lines.append("ring mask unavailable")
        if sample_time_s is not None:
            lines.append(f"last SAM2 sample: {sample_time_s:.2f}s")
    else:
        lines.append("waiting for first SAM2 sample")

    panel_w = min(width - 12, 520)
    panel_h = 18 + 25 * len(lines)
    overlay = image.copy()
    cv2.rectangle(overlay, (6, 6), (6 + panel_w, 6 + panel_h), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.72, image, 0.28, 0, image)
    for index, line in enumerate(lines):
        cv2.putText(
            image,
            line,
            (14, 31 + index * 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            color if index == 0 else (245, 245, 245),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            image,
            line,
            (14, 31 + index * 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            color if index == 0 else (30, 30, 30),
            1,
            cv2.LINE_AA,
        )
    return image


def evaluate(args: argparse.Namespace) -> int:
    video_path = Path(args.video).expanduser().resolve()
    if not video_path.is_file():
        raise FileNotFoundError(f"Input video not found: {video_path}")
    stem = video_path.stem
    output_path = (
        Path(args.output).expanduser()
        if args.output
        else Path("outputs") / "sam2_monitor" / f"{stem}_sam2.mp4"
    ).resolve()
    output_dir = output_path.with_name(f"{output_path.stem}_artifacts")
    debug_dir = output_dir / "debug_frames"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not args.no_debug_images:
        debug_dir.mkdir(parents=True, exist_ok=True)

    config = build_config(args, debug_dir)
    monitor = PlacementMonitor(config)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0 or width <= 0 or height <= 0:
        capture.release()
        raise RuntimeError("Invalid input video metadata")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"Cannot create output video: {output_path}")

    start_frame = max(0, int(round(args.start_s * fps)))
    end_frame = (
        total_frames
        if args.end_s is None
        else min(total_frames, int(round(args.end_s * fps)))
    )
    sample_step = max(1, int(round(args.sample_interval_s * fps)))
    samples_path = output_dir / "samples.jsonl"
    client = None
    previous_result = {}
    previous_sample_time = None
    success_confirmed = False
    first_seated_time = None
    first_success_time = None
    sample_count = 0
    source_counts = Counter()
    valid_count = 0
    seated_count = 0
    started = time.monotonic()
    try:
        client = RingWorkerClient(
            config=config,
            grounded_sam_root=Path(args.grounded_sam_root).expanduser(),
            output_dir=output_dir,
            timeout_s=config.inference_timeout_s,
        )
        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        with samples_path.open("w", encoding="utf-8") as samples_file:
            for frame_index in range(total_frames):
                ok, bgr = capture.read()
                if not ok:
                    raise RuntimeError(f"Failed decoding frame {frame_index}")
                if frame_index < start_frame:
                    continue
                if frame_index >= end_frame:
                    break

                video_time_s = frame_index / fps
                should_sample = (frame_index - start_frame) % sample_step == 0
                if should_sample:
                    sample_count += 1
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    result = client.infer(
                        rgb,
                        sample_id=sample_count,
                        timestamp_s=video_time_s,
                    )
                    monitor_state = monitor.update(result)
                    previous_result = result
                    previous_sample_time = video_time_s
                    source_counts[str(result.get("source_status", "unknown"))] += 1
                    if result.get("valid"):
                        valid_count += 1
                    if result.get("seated"):
                        seated_count += 1
                        if first_seated_time is None:
                            first_seated_time = video_time_s
                    if monitor_state == "success" and not success_confirmed:
                        success_confirmed = True
                        first_success_time = video_time_s
                    record = {
                        "video_time_s": video_time_s,
                        "sample_id": sample_count,
                        "monitor_state": monitor_state,
                        "success_confirmed": success_confirmed,
                        **result,
                    }
                    samples_file.write(
                        json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
                    )
                    samples_file.flush()
                    if not args.quiet:
                        print(
                            f"[{sample_count:04d}] t={video_time_s:7.2f}s "
                            f"state={monitor_state:12s} "
                            f"valid={result.get('valid')} seated={result.get('seated')} "
                            f"dx={result.get('horizontal_offset', '-')} "
                            f"seat={result.get('seat_clearance', '-')}",
                            flush=True,
                        )
                    if args.max_samples and sample_count >= args.max_samples:
                        end_frame = frame_index + 1

                rendered = draw_monitoring_overlay(
                    bgr,
                    previous_result,
                    monitor_state=monitor.state,
                    success_confirmed=success_confirmed,
                    video_time_s=video_time_s,
                    sample_time_s=previous_sample_time,
                )
                writer.write(rendered)
                if args.max_samples and sample_count >= args.max_samples:
                    break
    finally:
        if client is not None:
            client.close()
        writer.release()
        capture.release()

    elapsed_s = time.monotonic() - started
    ground_truth = args.ground_truth
    if ground_truth == "success":
        outcome = "true_positive" if success_confirmed else "false_negative"
    elif ground_truth == "failure":
        outcome = "false_positive" if success_confirmed else "true_negative"
    else:
        outcome = "detected_success" if success_confirmed else "no_success_detected"
    summary = {
        "generated_at": datetime.now().astimezone().isoformat(),
        "input_video": str(video_path),
        "output_video": str(output_path.resolve()),
        "ground_truth": ground_truth,
        "outcome": outcome,
        "success_confirmed": success_confirmed,
        "first_seated_time_s": first_seated_time,
        "first_success_time_s": first_success_time,
        "samples": sample_count,
        "valid_geometry_samples": valid_count,
        "seated_samples": seated_count,
        "source_status_counts": dict(source_counts),
        "elapsed_s": elapsed_s,
        "config": asdict(config),
        "samples_jsonl": str(samples_path.resolve()),
        "debug_frames": str(debug_dir.resolve()) if not args.no_debug_images else None,
        "worker_log": str(client.log_path.resolve()) if client is not None else None,
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    report_path = output_dir / "report.md"
    report_path.write_text(
        "\n".join(
            [
                "# Ring-on-peg SAM2 offline evaluation",
                "",
                f"- Input: `{video_path}`",
                f"- Output video: `{output_path.resolve()}`",
                f"- Ground truth: `{ground_truth}`",
                f"- Outcome: **{outcome}**",
                f"- Success confirmed: `{success_confirmed}`",
                f"- First seated sample: `{first_seated_time}`",
                f"- First success sample: `{first_success_time}`",
                f"- Samples: `{sample_count}`",
                f"- Valid geometry: `{valid_count}`",
                f"- Seated samples: `{seated_count}`",
                f"- Source statuses: `{dict(source_counts)}`",
                f"- Debug frames: `{debug_dir.resolve()}`",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    return evaluate(parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
