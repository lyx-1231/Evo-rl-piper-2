#!/usr/bin/env python3
"""Remove the final video frame from one or more MP4 files in place.

With no positional arguments, recursively process:
datas/insert_rings_demo100-taskerror/videos/

The default mode preserves backups and uses FFmpeg stream copy, so the retained
frames are not re-encoded.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET_ROOT = PROJECT_ROOT / "datas" / "insert_rings_demo100-taskerror"
DEFAULT_VIDEO_ROOT = DEFAULT_DATASET_ROOT / "videos"
DEFAULT_BACKUP_ROOT = DEFAULT_DATASET_ROOT / "video_backup_before_last_frame"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="删除 MP4 的最后一帧；无参数时批量处理默认数据集视频。"
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        help="MP4 文件或目录；不提供时使用默认 taskerror 视频目录",
    )
    parser.add_argument(
        "--backup-dir",
        default=str(DEFAULT_BACKUP_ROOT),
        help="原视频备份目录",
    )
    parser.add_argument("--no-backup", action="store_true", help="不保留原视频备份")
    parser.add_argument("--dry-run", action="store_true", help="只检查，不修改文件")
    parser.add_argument("--jobs", type=int, default=1, help="并行处理的视频数")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be >= 1")
    return args


def discover_videos(inputs: list[str]) -> tuple[list[Path], list[Path]]:
    requested = [Path(item).expanduser().resolve() for item in inputs]
    roots_and_files = requested or [DEFAULT_VIDEO_ROOT.resolve()]
    videos: set[Path] = set()
    roots: list[Path] = []
    for item in roots_and_files:
        if item.is_file():
            if item.suffix.lower() != ".mp4":
                raise ValueError(f"不是 MP4 文件: {item}")
            videos.add(item)
            roots.append(item.parent)
        elif item.is_dir():
            roots.append(item)
            videos.update(path.resolve() for path in item.rglob("*.mp4") if path.is_file())
        else:
            raise FileNotFoundError(f"输入路径不存在: {item}")
    if not videos:
        raise FileNotFoundError("未找到任何 MP4 视频")
    return sorted(videos), roots


def frame_count(path: Path) -> int:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_read_frames",
            "-of",
            "default=nokey=1:noprint_wrappers=1",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    value = result.stdout.strip()
    if not value.isdigit():
        raise RuntimeError(f"无法读取帧数: {path}: {value!r}")
    return int(value)


def backup_path_for(video: Path, roots: list[Path], backup_root: Path) -> Path:
    candidates = []
    for root in roots:
        try:
            candidates.append(video.relative_to(root))
        except ValueError:
            continue
    relative = min(candidates, key=lambda path: len(path.parts)) if candidates else Path(video.name)
    return backup_root / relative


def remove_last_frame(
    video: Path,
    *,
    roots: list[Path],
    backup_root: Path,
    no_backup: bool,
    dry_run: bool,
) -> dict:
    started = time.monotonic()
    original_frames = frame_count(video)
    if original_frames < 2:
        raise RuntimeError(f"视频不足两帧: {video}")
    target_frames = original_frames - 1
    backup = backup_path_for(video, roots, backup_root)
    record = {
        "video": str(video),
        "original_frames": original_frames,
        "target_frames": target_frames,
        "backup": None if no_backup else str(backup),
    }
    if dry_run:
        record["status"] = "dry_run"
        return record

    with tempfile.NamedTemporaryFile(
        prefix=f".{video.stem}.trim-",
        suffix=".mp4",
        dir=video.parent,
        delete=False,
    ) as temporary:
        temporary_path = Path(temporary.name)
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-y",
                "-i",
                str(video),
                "-map",
                "0:v:0",
                "-map",
                "0:a?",
                "-frames:v",
                str(target_frames),
                "-c",
                "copy",
                "-shortest",
                "-movflags",
                "+faststart",
                str(temporary_path),
            ],
            check=True,
        )
        produced_frames = frame_count(temporary_path)
        if produced_frames != target_frames:
            raise RuntimeError(
                f"帧数校验失败: expected={target_frames}, got={produced_frames}, video={video}"
            )
        record["new_frames"] = produced_frames
        if not no_backup:
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(video, backup)
        os.replace(temporary_path, video)
        record["status"] = "updated"
    finally:
        temporary_path.unlink(missing_ok=True)
    record["elapsed_s"] = time.monotonic() - started
    return record


def main() -> int:
    args = parse_args()
    for executable in ("ffmpeg", "ffprobe"):
        if shutil.which(executable) is None:
            raise SystemExit(f"未找到 {executable}，请先安装 FFmpeg")

    videos, roots = discover_videos(args.inputs)
    backup_root = Path(args.backup_dir).expanduser().resolve()
    print(f"找到 {len(videos)} 个 MP4 视频")
    if not args.no_backup and not args.dry_run:
        print(f"原视频备份目录: {backup_root}")
    if args.dry_run:
        print("DRY RUN：不会修改文件")

    results = []
    failures = []

    def run(video: Path) -> dict:
        return remove_last_frame(
            video,
            roots=roots,
            backup_root=backup_root,
            no_backup=args.no_backup,
            dry_run=args.dry_run,
        )

    if args.jobs == 1:
        for index, video in enumerate(videos, start=1):
            try:
                record = run(video)
                results.append(record)
                print(
                    f"[{index}/{len(videos)}] "
                    f"{record['original_frames']} -> {record['target_frames']} "
                    f"{video}"
                )
            except Exception as error:
                failures.append({"video": str(video), "error": str(error)})
                print(f"[{index}/{len(videos)}] FAILED {video}: {error}")
    else:
        with ThreadPoolExecutor(max_workers=args.jobs) as executor:
            futures = {executor.submit(run, video): video for video in videos}
            for index, future in enumerate(as_completed(futures), start=1):
                video = futures[future]
                try:
                    record = future.result()
                    results.append(record)
                    print(
                        f"[{index}/{len(videos)}] "
                        f"{record['original_frames']} -> {record['target_frames']} "
                        f"{video}"
                    )
                except Exception as error:
                    failures.append({"video": str(video), "error": str(error)})
                    print(f"[{index}/{len(videos)}] FAILED {video}: {error}")

    summary_root = backup_root if not args.no_backup else DEFAULT_DATASET_ROOT
    summary_root.mkdir(parents=True, exist_ok=True)
    summary_path = summary_root / "remove_last_frame_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "dry_run": args.dry_run,
                "processed": len(results),
                "failed": len(failures),
                "results": sorted(results, key=lambda item: item["video"]),
                "failures": failures,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"处理完成: success={len(results)}, failed={len(failures)}")
    print(f"汇总: {summary_path}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
