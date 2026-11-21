#!/usr/bin/env python
"""Delete selected episodes from a LeRobot v3 dataset.

By default the source dataset is replaced atomically after the resulting
dataset passes full validation. Video files containing a deleted episode are
re-encoded with the source codec and pixel format; unaffected video files are
copied without re-encoding.

Examples:
    python scripts/delete_lerobot_episodes.py \
        --dataset datas/eval_kettle_recovery_5 \
        --episodes 0

    python scripts/delete_lerobot_episodes.py \
        --dataset datas/eval_kettle_recovery_8 \
        --episodes 0 1 8 \
        --keep-backup
"""

from __future__ import annotations

import argparse
import logging
import shutil
from fractions import Fraction
from pathlib import Path
from uuid import uuid4

import av

from lerobot.datasets.dataset_tools import (
    _copy_and_reindex_data,
    _copy_and_reindex_episodes_metadata,
)
from lerobot.datasets.lerobot_dataset import (
    VALID_VIDEO_CODECS,
    LeRobotDataset,
    LeRobotDatasetMetadata,
)
from lerobot.scripts.lerobot_validate_dataset import DatasetValidator


def parse_episode_indices(values: list[str]) -> list[int]:
    """Parse whitespace- or comma-separated episode indices."""
    indices: list[int] = []
    for value in values:
        for token in value.split(","):
            token = token.strip()
            if not token:
                continue
            try:
                indices.append(int(token))
            except ValueError as exc:
                raise argparse.ArgumentTypeError(
                    f"Invalid episode index {token!r}; use integers separated by spaces or commas."
                ) from exc
    if not indices:
        raise argparse.ArgumentTypeError("At least one episode index is required.")
    if len(set(indices)) != len(indices):
        raise argparse.ArgumentTypeError(f"Duplicate episode indices: {indices}")
    return indices


def resolve_video_encoding(
    dataset: LeRobotDataset,
    vcodec: str | None,
    pix_fmt: str | None,
) -> tuple[str, str]:
    if not dataset.meta.video_keys:
        return vcodec or "h264", pix_fmt or "yuv420p"
    codecs = {
        str(dataset.features[key].get("info", {}).get("video.codec", ""))
        for key in dataset.meta.video_keys
    }
    pixel_formats = {
        str(dataset.features[key].get("info", {}).get("video.pix_fmt", ""))
        for key in dataset.meta.video_keys
    }
    codecs.discard("")
    pixel_formats.discard("")

    if vcodec is None:
        if len(codecs) != 1:
            raise ValueError(
                f"Cannot infer one source video codec from {sorted(codecs)}; pass --vcodec explicitly."
            )
        vcodec = next(iter(codecs))
    if pix_fmt is None:
        if len(pixel_formats) != 1:
            raise ValueError(
                f"Cannot infer one source pixel format from {sorted(pixel_formats)}; "
                "pass --pix-fmt explicitly."
            )
        pix_fmt = next(iter(pixel_formats))
    return vcodec, pix_fmt


def validate_dataset(root: Path) -> dict:
    report = DatasetValidator(root).validate()
    if not report["valid"]:
        errors = "\n".join(
            f"  - {issue['code']}: {issue['message']}" for issue in report["errors"]
        )
        raise RuntimeError(f"Dataset validation failed for {root}:\n{errors}")
    return report


def copy_videos_by_episode_frame_counts(
    source: LeRobotDataset,
    new_meta: LeRobotDatasetMetadata,
    episode_mapping: dict[int, int],
    *,
    vcodec: str,
    pix_fmt: str,
) -> dict[int, dict]:
    """Copy or re-encode videos using exact per-episode frame counts.

    Episode metadata timestamps can be a frame off around float boundaries.
    Counting frames sequentially avoids assigning a boundary frame to the
    wrong adjacent episode and also removes stale tail frames from kept runs.
    """
    metadata: dict[int, dict] = {new_idx: {} for new_idx in episode_mapping.values()}
    if not source.meta.video_keys:
        return metadata
    fps = source.fps
    fps_fraction = Fraction(fps).limit_denominator(1000)

    for video_key in source.meta.video_keys:
        prefix = f"videos/{video_key}"
        file_to_all_episodes: dict[tuple[int, int], list[int]] = {}
        for episode_index in range(source.meta.total_episodes):
            episode = source.meta.episodes[episode_index]
            file_key = (
                int(episode[f"{prefix}/chunk_index"]),
                int(episode[f"{prefix}/file_index"]),
            )
            file_to_all_episodes.setdefault(file_key, []).append(episode_index)

        for (chunk_index, file_index), all_episode_indices in sorted(
            file_to_all_episodes.items()
        ):
            kept_episode_indices = [
                episode_index
                for episode_index in all_episode_indices
                if episode_index in episode_mapping
            ]
            if not kept_episode_indices:
                continue
            all_episode_indices = sorted(
                all_episode_indices,
                key=lambda episode_index: float(
                    source.meta.episodes[episode_index][f"{prefix}/from_timestamp"]
                ),
            )
            source_counts: list[int] = []
            desired_counts: list[int] = []
            for episode_index in all_episode_indices:
                episode = source.meta.episodes[episode_index]
                from_timestamp = float(episode[f"{prefix}/from_timestamp"])
                to_timestamp = float(episode[f"{prefix}/to_timestamp"])
                source_counts.append(round((to_timestamp - from_timestamp) * fps))
                desired_counts.append(int(episode["length"]))

            source_path = source.root / source.meta.video_path.format(
                video_key=video_key,
                chunk_index=chunk_index,
                file_index=file_index,
            )
            destination_path = new_meta.root / new_meta.video_path.format(
                video_key=video_key,
                chunk_index=chunk_index,
                file_index=file_index,
            )
            destination_path.parent.mkdir(parents=True, exist_ok=True)

            input_container = av.open(str(source_path), mode="r")
            source_stream = input_container.streams.video[0]
            actual_frames = int(source_stream.frames)
            if actual_frames <= 0:
                input_container.close()
                raise ValueError(f"Cannot determine frame count for source video: {source_path}")
            count_delta = actual_frames - sum(source_counts)
            if abs(count_delta) > 1:
                input_container.close()
                raise ValueError(
                    f"Video frame metadata mismatch for {source_path}: "
                    f"stream={actual_frames}, segment sum={sum(source_counts)}."
                )
            source_counts[-1] += count_delta
            if sum(desired_counts) > sum(source_counts):
                input_container.close()
                raise ValueError(
                    f"Kept episodes need more frames than the source video contains: {source_path}"
                )

            delete_file = any(
                episode_index not in episode_mapping for episode_index in all_episode_indices
            )
            stale_tails = any(
                source_count != desired_count
                for source_count, desired_count in zip(source_counts, desired_counts, strict=True)
            )
            if not delete_file and not stale_tails:
                input_container.close()
                shutil.copy2(source_path, destination_path)
                cumulative_timestamp = 0.0
                for episode_index in kept_episode_indices:
                    new_episode_index = episode_mapping[episode_index]
                    episode_duration = source.meta.episodes[episode_index]["length"] / fps
                    metadata[new_episode_index].update(
                        {
                            f"{prefix}/chunk_index": chunk_index,
                            f"{prefix}/file_index": file_index,
                            f"{prefix}/from_timestamp": cumulative_timestamp,
                            f"{prefix}/to_timestamp": cumulative_timestamp + episode_duration,
                        }
                    )
                    cumulative_timestamp += episode_duration
                continue

            output_container = av.open(str(destination_path), mode="w")
            output_stream = output_container.add_stream(vcodec, rate=fps_fraction)
            output_stream.width = source_stream.codec_context.width
            output_stream.height = source_stream.codec_context.height
            output_stream.pix_fmt = pix_fmt
            output_stream.time_base = Fraction(1, int(fps))
            output_container.start_encoding()

            segment_index = 0
            frame_in_segment = 0
            written_frames = 0
            decoded_frames = 0
            for packet in input_container.demux(source_stream):
                for frame in packet.decode():
                    while (
                        segment_index < len(source_counts)
                        and frame_in_segment >= source_counts[segment_index]
                    ):
                        segment_index += 1
                        frame_in_segment = 0
                    if segment_index >= len(source_counts):
                        break
                    decoded_frames += 1
                    source_episode_index = all_episode_indices[segment_index]
                    if (
                        source_episode_index in episode_mapping
                        and frame_in_segment < desired_counts[segment_index]
                    ):
                        output_frame = frame.reformat(
                            width=output_stream.width,
                            height=output_stream.height,
                            format=pix_fmt,
                        )
                        output_frame.pts = written_frames
                        output_frame.time_base = Fraction(1, int(fps))
                        for output_packet in output_stream.encode(output_frame):
                            output_container.mux(output_packet)
                        written_frames += 1
                    frame_in_segment += 1
                if segment_index >= len(source_counts):
                    break

            for output_packet in output_stream.encode():
                output_container.mux(output_packet)
            output_container.close()
            input_container.close()

            expected_written = sum(
                desired_counts[index]
                for index, episode_index in enumerate(all_episode_indices)
                if episode_index in episode_mapping
            )
            if decoded_frames != actual_frames or written_frames != expected_written:
                raise RuntimeError(
                    f"Video frame transfer mismatch for {source_path}: "
                    f"decoded={decoded_frames}/{actual_frames}, "
                    f"written={written_frames}/{expected_written}."
                )

            cumulative_timestamp = 0.0
            for episode_index in all_episode_indices:
                if episode_index not in episode_mapping:
                    continue
                new_episode_index = episode_mapping[episode_index]
                episode_duration = source.meta.episodes[episode_index]["length"] / fps
                metadata[new_episode_index].update(
                    {
                        f"{prefix}/chunk_index": chunk_index,
                        f"{prefix}/file_index": file_index,
                        f"{prefix}/from_timestamp": cumulative_timestamp,
                        f"{prefix}/to_timestamp": cumulative_timestamp + episode_duration,
                    }
                )
                cumulative_timestamp += episode_duration
    return metadata


def build_reduced_dataset(
    source_root: Path,
    output_root: Path,
    remove_indices: list[int],
    *,
    vcodec: str | None,
    pix_fmt: str | None,
) -> None:
    source = LeRobotDataset(
        "local/episode_delete_source",
        root=source_root,
        download_videos=False,
        video_backend="pyav",
    )
    total_episodes = source.meta.total_episodes
    invalid = sorted(set(remove_indices) - set(range(total_episodes)))
    if invalid:
        raise ValueError(
            f"Invalid episode indices {invalid}; dataset has episodes 0..{total_episodes - 1}."
        )
    keep_indices = [
        episode_index
        for episode_index in range(total_episodes)
        if episode_index not in set(remove_indices)
    ]
    if not keep_indices:
        raise ValueError("Refusing to delete every episode from the dataset.")

    resolved_vcodec, resolved_pix_fmt = resolve_video_encoding(source, vcodec, pix_fmt)
    logging.info(
        "Deleting %d episode(s): %s; keeping %d.",
        len(remove_indices),
        sorted(remove_indices),
        len(keep_indices),
    )
    logging.info("Video encoding: %s / %s", resolved_vcodec, resolved_pix_fmt)

    new_meta = LeRobotDatasetMetadata.create(
        repo_id=source.repo_id,
        fps=source.fps,
        features=source.features,
        robot_type=source.meta.robot_type,
        root=output_root,
        use_videos=bool(source.meta.video_keys),
    )
    episode_mapping = {
        old_index: new_index for new_index, old_index in enumerate(keep_indices)
    }
    video_metadata = None
    if source.meta.video_keys:
        video_metadata = copy_videos_by_episode_frame_counts(
            source,
            new_meta,
            episode_mapping,
            vcodec=resolved_vcodec,
            pix_fmt=resolved_pix_fmt,
        )
    data_metadata = _copy_and_reindex_data(source, new_meta, episode_mapping)
    _copy_and_reindex_episodes_metadata(
        source,
        new_meta,
        episode_mapping,
        data_metadata,
        video_metadata,
    )
    output = LeRobotDataset(
        source.repo_id,
        root=output_root,
        download_videos=False,
        video_backend="pyav",
    )
    output.finalize()


def delete_episodes(args: argparse.Namespace) -> None:
    source_root = args.dataset.expanduser().resolve()
    if not source_root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {source_root}")
    remove_indices = parse_episode_indices(args.episodes)

    source = LeRobotDataset(
        "local/episode_delete_probe",
        root=source_root,
        download_videos=False,
        video_backend="pyav",
    )
    invalid = sorted(set(remove_indices) - set(range(source.meta.total_episodes)))
    if invalid:
        raise ValueError(
            f"Invalid episode indices {invalid}; dataset has episodes "
            f"0..{source.meta.total_episodes - 1}."
        )
    if len(remove_indices) >= source.meta.total_episodes:
        raise ValueError("Refusing to delete every episode from the dataset.")

    logging.info(
        "Dataset: %s (%d episodes, %d frames)",
        source_root,
        source.meta.total_episodes,
        source.meta.total_frames,
    )
    logging.info("Episodes to delete: %s", remove_indices)
    if args.dry_run:
        return

    if args.output_root is not None:
        output_root = args.output_root.expanduser().resolve()
        if output_root.exists():
            raise FileExistsError(f"Output directory already exists: {output_root}")
        try:
            build_reduced_dataset(
                source_root,
                output_root,
                remove_indices,
                vcodec=args.vcodec,
                pix_fmt=args.pix_fmt,
            )
            report = validate_dataset(output_root)
        except Exception:
            if output_root.exists():
                shutil.rmtree(output_root)
            raise
        logging.info(
            "Created validated dataset: %s (%d episodes, %d frames)",
            output_root,
            report["summary"]["episodes"],
            report["summary"]["frames"],
        )
        return

    suffix = uuid4().hex
    temporary_root = source_root.with_name(f".{source_root.name}.delete_tmp_{suffix}")
    backup_root = source_root.with_name(f".{source_root.name}.delete_backup_{suffix}")
    if temporary_root.exists() or backup_root.exists():
        raise FileExistsError("Temporary deletion path already exists; retry the command.")
    replacement_installed = False
    try:
        build_reduced_dataset(
            source_root,
            temporary_root,
            remove_indices,
            vcodec=args.vcodec,
            pix_fmt=args.pix_fmt,
        )
        report = validate_dataset(temporary_root)
        source_root.rename(backup_root)
        try:
            temporary_root.rename(source_root)
            replacement_installed = True
        except Exception:
            backup_root.rename(source_root)
            raise
        validate_dataset(source_root)

        if args.keep_backup:
            logging.info("Original dataset retained at: %s", backup_root)
        else:
            shutil.rmtree(backup_root)
        logging.info(
            "Deleted episodes %s from %s; result: %d episodes, %d frames.",
            remove_indices,
            source_root,
            report["summary"]["episodes"],
            report["summary"]["frames"],
        )
    except Exception:
        if temporary_root.exists():
            shutil.rmtree(temporary_root)
        if source_root.exists() and backup_root.exists():
            shutil.rmtree(source_root)
        if replacement_installed and source_root.exists() and not backup_root.exists():
            raise RuntimeError(
                f"Dataset validation failed and the original backup is unavailable: {source_root}"
            )
        if backup_root.exists() and not source_root.exists():
            backup_root.rename(source_root)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="LeRobot dataset root")
    parser.add_argument(
        "--episodes",
        nargs="+",
        required=True,
        help="Episode indices separated by spaces or commas, e.g. --episodes 0 1,8",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        help="Write a separate reduced dataset instead of replacing the source",
    )
    parser.add_argument(
        "--vcodec",
        choices=sorted(VALID_VIDEO_CODECS),
        help="Codec for re-encoded mixed video files; defaults to source metadata",
    )
    parser.add_argument(
        "--pix-fmt",
        help="Pixel format for re-encoded mixed video files; defaults to source metadata",
    )
    parser.add_argument(
        "--keep-backup",
        action="store_true",
        help="When replacing in place, retain the original dataset beside the result",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate episode indices and print the operation without writing data",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    delete_episodes(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
