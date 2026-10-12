"""Save a copy of demo_100 with the same features as eval_t1.

Usage from the repository root:
    python examples/dataset/remove_extra_features.py --dry-run
    python examples/dataset/remove_extra_features.py

The default output is datas/demo_100_nodepth_noeef. Source datasets are kept,
RGB videos are copied without re-encoding, and depth sidecars are not copied.
"""

import argparse
import json
from pathlib import Path


def read_info(root: Path) -> dict:
    with (root / "meta" / "info.json").open(encoding="utf-8") as stream:
        return json.load(stream)


def find_extra_features(source_info: dict, reference_info: dict) -> list[str]:
    for key in ("codebase_version", "fps", "robot_type"):
        if source_info[key] != reference_info[key]:
            raise ValueError(f"Dataset metadata differs for {key!r}.")
    if source_info["codebase_version"] != "v3.0":
        raise ValueError("This script requires LeRobot v3.0 datasets.")

    source_features = source_info["features"]
    reference_features = reference_info["features"]
    missing = sorted(reference_features.keys() - source_features.keys())
    if missing:
        raise ValueError(f"Source is missing reference features: {missing}")

    mismatched = [
        name for name in reference_features if source_features[name] != reference_features[name]
    ]
    if mismatched:
        raise ValueError(f"Shared feature definitions differ: {mismatched}")

    return sorted(source_features.keys() - reference_features.keys())


def clean_episode_metadata(root: Path, removed_features: list[str]) -> None:
    import pandas as pd

    prefixes = tuple(
        f"{category}/{feature}/" for feature in removed_features for category in ("stats", "videos")
    )
    for path in sorted((root / "meta" / "episodes").rglob("*.parquet")):
        episodes = pd.read_parquet(path)
        removed_columns = [name for name in episodes.columns if name.startswith(prefixes)]
        if removed_columns:
            episodes.drop(columns=removed_columns).to_parquet(path, index=False)


def save_filtered_dataset(source: Path, reference: Path, output: Path, dry_run: bool = False) -> None:
    source = source.expanduser().resolve()
    reference = reference.expanduser().resolve()
    output = output.expanduser().resolve()
    if output.is_relative_to(source) or output.is_relative_to(reference):
        raise ValueError("Output must be outside both input dataset directories.")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")

    source_info = read_info(source)
    reference_info = read_info(reference)
    removed_features = find_extra_features(source_info, reference_info)

    print(f"Source: {source}")
    print(f"Reference: {reference}")
    print(f"Output: {output}")
    print(f"Removing {len(removed_features)} features:")
    for name in removed_features:
        print(f"  {name}")
    if (source / "depth").exists():
        print("The depth sidecar directory will not be copied.")
    if dry_run:
        print("Dry run complete; no dataset was written.")
        return

    from lerobot.datasets.dataset_tools import remove_feature
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    dataset = LeRobotDataset(repo_id=source.name, root=source)
    filtered = remove_feature(
        dataset,
        feature_names=removed_features,
        output_dir=output,
        repo_id=output.name,
    )
    clean_episode_metadata(output, removed_features)

    output_info = read_info(output)
    if output_info["features"] != reference_info["features"]:
        raise ValueError("Output features do not match the reference dataset.")
    for key in ("total_episodes", "total_frames", "total_tasks", "splits"):
        if output_info[key] != source_info[key]:
            raise ValueError(f"Output changed source metadata: {key}")
    if len(filtered) != source_info["total_frames"]:
        raise ValueError("Output frame count does not match the source dataset.")

    print(
        f"Saved {output_info['total_episodes']} episodes, {output_info['total_frames']} frames, "
        f"and {len(output_info['features'])} features to {output}"
    )


def main() -> None:
    data_root = Path(__file__).resolve().parents[2] / "datas"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=data_root / "demo_100")
    parser.add_argument("--reference", type=Path, default=data_root / "eval_t1")
    parser.add_argument("--output", type=Path, default=data_root / "demo_100_nodepth_noeef")
    parser.add_argument("--dry-run", action="store_true", help="Show feature differences without writing.")
    args = parser.parse_args()
    save_filtered_dataset(args.source, args.reference, args.output, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
