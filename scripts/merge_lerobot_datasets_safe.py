#!/usr/bin/env python
"""Merge LeRobot datasets with a DTS-safe video concatenation fallback.

The existing aggregate path uses stream-copy concatenation. This script first
tries that path for speed. If the muxer reports non-monotonic DTS, it decodes
all frames in display order, assigns sequential PTS values, and re-encodes the
whole accumulated video with the source codec, pixel format, resolution and FPS.

Example:
    python scripts/merge_lerobot_datasets_safe.py \
        --root ./datas \
        --sources \
            eval_kettle_recovery_4 eval_kettle_recovery_5 \
            eval_kettle_recovery_6 eval_kettle_recovery_7 \
            eval_kettle_recovery_8 eval_kettle_recovery_9 \
        --output-repo-id eval_kettle_recovery_merge_1121
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import av

from lerobot.datasets import aggregate
from lerobot.datasets.dataset_tools import merge_datasets
from lerobot.datasets.lerobot_dataset import VALID_VIDEO_CODECS, LeRobotDataset
from lerobot.datasets.video_utils import concatenate_video_files
from lerobot.scripts.lerobot_validate_dataset import DatasetValidator


def parse_sources(values: list[str]) -> list[str]:
    sources = [source.strip() for value in values for source in value.split(",") if source.strip()]
    if len(sources) < 2:
        raise argparse.ArgumentTypeError("At least two source datasets are required.")
    if len(set(sources)) != len(sources):
        raise argparse.ArgumentTypeError(f"Duplicate source datasets: {sources}")
    return sources


def validate_dataset(root: Path) -> dict:
    report = DatasetValidator(root).validate()
    if not report["valid"]:
        details = "\n".join(
            f"  - {issue['code']}: {issue['message']}" for issue in report["errors"]
        )
        raise RuntimeError(f"Dataset validation failed for {root}:\n{details}")
    return report


def reencode_concatenate(
    input_paths: list[Path],
    output_path: Path,
    *,
    vcodec: str,
    pix_fmt: str,
    fps: int,
) -> None:
    """Concatenate videos by decoding every frame and assigning sequential PTS."""
    if not input_paths:
        raise ValueError("No input videos provided.")
    temp_path = output_path.with_name(f".{output_path.stem}.{uuid4().hex}.mp4")
    inputs: list[av.container.InputContainer] = []
    output: av.container.OutputContainer | None = None
    written_frames = 0
    try:
        for input_path in input_paths:
            container = av.open(str(input_path), mode="r")
            if not container.streams.video:
                container.close()
                raise ValueError(f"No video stream found: {input_path}")
            inputs.append(container)

        first_stream = inputs[0].streams.video[0]
        width = first_stream.codec_context.width
        height = first_stream.codec_context.height
        for input_path, container in zip(input_paths, inputs, strict=True):
            stream = container.streams.video[0]
            if (stream.codec_context.width, stream.codec_context.height) != (width, height):
                raise ValueError(
                    f"Video dimensions differ at {input_path}: "
                    f"{(stream.codec_context.width, stream.codec_context.height)} vs {(width, height)}"
                )

        output = av.open(str(temp_path), mode="w", options={"movflags": "faststart"})
        output_stream = output.add_stream(vcodec, rate=Fraction(fps).limit_denominator(1000))
        output_stream.width = width
        output_stream.height = height
        output_stream.pix_fmt = pix_fmt
        output_stream.time_base = Fraction(1, fps)
        output.start_encoding()

        for input_path, container in zip(input_paths, inputs, strict=True):
            stream = container.streams.video[0]
            for packet in container.demux(stream):
                for frame in packet.decode():
                    output_frame = frame.reformat(width=width, height=height, format=pix_fmt)
                    output_frame.pts = written_frames
                    output_frame.time_base = Fraction(1, fps)
                    for output_packet in output_stream.encode(output_frame):
                        output.mux(output_packet)
                    written_frames += 1
            logging.debug("Decoded %d frames for %s", written_frames, input_path)

        for output_packet in output_stream.encode():
            output.mux(output_packet)
        output.close()
        output = None
        if written_frames == 0:
            raise RuntimeError("Re-encoded concatenation produced no frames.")
        os.replace(temp_path, output_path)
        logging.info(
            "DTS-safe re-encode completed: %s (%d frames, %s/%s, %dx%d@%dfps)",
            output_path,
            written_frames,
            vcodec,
            pix_fmt,
            width,
            height,
            fps,
        )
    finally:
        if output is not None:
            output.close()
        for container in inputs:
            container.close()
        if temp_path.exists():
            temp_path.unlink()


def make_safe_concatenate(*, vcodec: str, pix_fmt: str, fps: int):
    force_reencode: set[Path] = set()

    def safe_concatenate(
        input_video_paths: list[Path | str],
        output_video_path: Path,
        overwrite: bool = True,
    ) -> None:
        input_paths = [Path(path) for path in input_video_paths]
        output_path = Path(output_video_path)
        if output_path not in force_reencode:
            try:
                concatenate_video_files(input_paths, output_path, overwrite=overwrite)
                return
            except Exception as exc:
                logging.warning(
                    "Stream-copy concatenation failed for %s; switching this destination "
                    "to frame-preserving re-encode. Error: %s",
                    output_path,
                    exc,
                )
                force_reencode.add(output_path)
        reencode_concatenate(
            input_paths,
            output_path,
            vcodec=vcodec,
            pix_fmt=pix_fmt,
            fps=fps,
        )

    return safe_concatenate


def resolve_encoding(datasets: list[LeRobotDataset], vcodec: str | None, pix_fmt: str | None):
    codecs: set[str] = set()
    pixel_formats: set[str] = set()
    for dataset in datasets:
        for key in dataset.meta.video_keys:
            info = dataset.features[key].get("info", {})
            codecs.add(str(info.get("video.codec", "")))
            pixel_formats.add(str(info.get("video.pix_fmt", "")))
    codecs.discard("")
    pixel_formats.discard("")
    if vcodec is None:
        if len(codecs) != 1:
            raise ValueError(f"Cannot infer one source codec from {sorted(codecs)}; pass --vcodec.")
        vcodec = next(iter(codecs))
    if pix_fmt is None:
        if len(pixel_formats) != 1:
            raise ValueError(
                f"Cannot infer one source pixel format from {sorted(pixel_formats)}; pass --pix-fmt."
            )
        pix_fmt = next(iter(pixel_formats))
    fps_values = {dataset.fps for dataset in datasets}
    if len(fps_values) != 1:
        raise ValueError(f"Source datasets have different FPS values: {sorted(fps_values)}")
    return vcodec, pix_fmt, next(iter(fps_values))


def merge(args: argparse.Namespace) -> None:
    root = args.root.expanduser().resolve()
    source_ids = parse_sources(args.sources)
    output_root = (
        args.output_root.expanduser().resolve()
        if args.output_root is not None
        else (root / args.output_repo_id).resolve()
    )
    if output_root.exists():
        raise FileExistsError(f"Output directory already exists: {output_root}")

    source_roots = [root / source_id for source_id in source_ids]
    for source_id, source_root in zip(source_ids, source_roots, strict=True):
        if not source_root.is_dir():
            raise FileNotFoundError(f"Source dataset does not exist: {source_root}")
        logging.info("Validating source dataset: %s", source_id)
        validate_dataset(source_root)

    datasets = [
        LeRobotDataset(source_id, root=source_root, download_videos=False)
        for source_id, source_root in zip(source_ids, source_roots, strict=True)
    ]
    vcodec, pix_fmt, fps = resolve_encoding(datasets, args.vcodec, args.pix_fmt)
    logging.info(
        "Merging %d datasets into %s using %s/%s at %d FPS",
        len(datasets),
        output_root,
        vcodec,
        pix_fmt,
        fps,
    )

    try:
        with patch.object(
            aggregate,
            "concatenate_video_files",
            side_effect=make_safe_concatenate(vcodec=vcodec, pix_fmt=pix_fmt, fps=fps),
        ):
            merged = merge_datasets(
                datasets,
                output_repo_id=args.output_repo_id,
                output_dir=output_root,
            )
            merged.finalize()
        report = validate_dataset(output_root)
    except Exception:
        if output_root.exists():
            shutil.rmtree(output_root)
        raise

    logging.info(
        "Merged dataset validation passed: %s (%d episodes, %d frames)",
        output_root,
        report["summary"]["episodes"],
        report["summary"]["frames"],
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Directory containing source datasets")
    parser.add_argument(
        "--sources",
        nargs="+",
        required=True,
        help="Source repo/directory names, separated by spaces or commas",
    )
    parser.add_argument("--output-repo-id", required=True, help="Name of the merged dataset")
    parser.add_argument(
        "--output-root",
        type=Path,
        help="Explicit output directory; defaults to <root>/<output-repo-id>",
    )
    parser.add_argument(
        "--vcodec",
        choices=sorted(VALID_VIDEO_CODECS),
        help="Codec for DTS-safe re-encoding; defaults to source metadata",
    )
    parser.add_argument(
        "--pix-fmt",
        help="Pixel format for DTS-safe re-encoding; defaults to source metadata",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    merge(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
