#!/usr/bin/env python3
"""删除 MP4 视频的最后一帧，需要系统已安装 ffmpeg 和 ffprobe。

用法：python3 remove_last_frame.py input.mp4 [output.mp4]
"""

import argparse
import json
import shutil
import subprocess
from decimal import Decimal
from pathlib import Path


def remove_last_frame(input_path: str | Path, output_path: str | Path | None = None) -> Path:
    """重新编码视频，保留除最后一帧以外的画面及音轨，输出为新文件。"""
    source = Path(input_path).expanduser().resolve()
    target = (
        Path(output_path).expanduser().resolve()
        if output_path is not None
        else source.with_name(f"{source.stem}_trimmed.mp4")
    )

    if not source.is_file():
        raise ValueError(f"输入文件不存在：{source}")
    if source.suffix.lower() != ".mp4" or target.suffix.lower() != ".mp4":
        raise ValueError("输入和输出文件都必须为 .mp4 文件。")
    if source == target:
        raise ValueError("输出路径不能与输入路径相同。")
    if target.exists():
        raise ValueError(f"输出文件已存在：{target}")
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            raise ValueError(f"未找到 {tool}，请先安装 FFmpeg 并加入 PATH。")

    # 实际解码并读取每帧的时间戳，兼容可变帧率视频。
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_frames", "-show_entries",
            "frame=best_effort_timestamp_time:format=start_time",
            "-of", "json", str(source),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    metadata = json.loads(probe.stdout)
    frames = metadata.get("frames", [])
    frame_count = len(frames)
    if frame_count < 2:
        raise ValueError("视频至少需要两帧，删除最后一帧后才能生成有效视频。")
    last_timestamp = frames[-1].get("best_effort_timestamp_time")
    start_timestamp = metadata.get("format", {}).get("start_time", "0")
    if last_timestamp is None or start_timestamp == "N/A":
        raise ValueError("无法读取视频时间戳。")
    cutoff = Decimal(last_timestamp) - Decimal(start_timestamp)
    if cutoff <= 0:
        raise ValueError("视频时间戳异常，无法确定裁剪位置。")

    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-n",
            "-i", str(source),
            "-map", "0:v:0", "-map", "0:a?",
            # end_frame 是不包含的结束位置；例如 100 帧保留索引 0～98。
            "-vf", f"trim=end_frame={frame_count - 1}",
            "-vsync", "0",  # 保留时间戳，防止自动补帧。
            "-c:v", "libx264", "-crf", "18", "-preset", "medium",
            # 音频裁剪到被删除帧的起始时间，避免短音轨提前截断视频。
            "-c:a", "aac", "-t", str(cutoff), "-movflags", "+faststart",
            str(target),
        ],
        check=True,
    )
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="删除 MP4 视频的最后一帧，保存为新文件。")
    parser.add_argument("input", help="输入 MP4 文件路径")
    parser.add_argument("output", nargs="?", help="输出路径，默认：原文件名_trimmed.mp4")
    args = parser.parse_args()
    try:
        target = remove_last_frame(args.input, args.output)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        detail = exc.stderr if isinstance(exc, subprocess.CalledProcessError) and exc.stderr else str(exc)
        parser.exit(1, f"处理失败：{detail}\n")
    print(f"已删除最后一帧，保存至：{target}")


if __name__ == "__main__":
    main()
