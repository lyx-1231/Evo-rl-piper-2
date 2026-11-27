#!/usr/bin/env python
"""Convert RoboTwin 2.0 HDF5 episodes into an Evo-RL-compatible LeRobot v3.0 dataset.

Run inside the `evo-rl` conda environment:
    python scripts/robotwin_bench/convert_robotwin_hdf5_to_lerobot.py \
        --hdf5-dir ./RoboTwin/data/demo_clean_cup_init30/place_empty_cup/aloha_agilex/data \
        --output-root ./datas/rt_cup_init30 \
        --repo-id local/rt_cup_init30 \
        --task "Place the empty cup on the coaster." \
        --max-episodes 30

Populates all `complementary_info.*` columns so the converted dataset can be merged
directly with rollout datasets (`D_G2` / `D_G3`) via `scripts/merge_lerobot_datasets_safe.py`
and processed by `lerobot-value-train`, `lerobot-value-infer`, and `lerobot-train`.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
ROBOTWIN_DATA_DIR = REPO_ROOT / "RoboTwin" / "data"
if str(ROBOTWIN_DATA_DIR) not in sys.path:
    sys.path.insert(0, str(ROBOTWIN_DATA_DIR))

from decode_image_bit import decode_image_bit  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402

ALOHA_14_NAMES = [
    "left_joint_1.pos",
    "left_joint_2.pos",
    "left_joint_3.pos",
    "left_joint_4.pos",
    "left_joint_5.pos",
    "left_joint_6.pos",
    "left_gripper.pos",
    "right_joint_1.pos",
    "right_joint_2.pos",
    "right_joint_3.pos",
    "right_joint_4.pos",
    "right_joint_5.pos",
    "right_joint_6.pos",
    "right_gripper.pos",
]

HDF5_CAMERA_MAP = {
    "cam_head": "observation.images.head",
    "cam_left_wrist": "observation.images.left_wrist",
    "cam_right_wrist": "observation.images.right_wrist",
}


def build_robotwin_lerobot_features(image_shapes: dict[str, tuple[int, int, int]]) -> dict[str, dict[str, Any]]:
    features: dict[str, dict[str, Any]] = {
        "action": {
            "dtype": "float32",
            "shape": (14,),
            "names": ALOHA_14_NAMES,
        },
        "observation.state": {
            "dtype": "float32",
            "shape": (14,),
            "names": ALOHA_14_NAMES,
        },
        "complementary_info.policy_action": {
            "dtype": "float32",
            "shape": (14,),
            "names": ALOHA_14_NAMES,
        },
        "complementary_info.is_intervention": {
            "dtype": "float32",
            "shape": (1,),
            "names": ["is_intervention"],
        },
        "complementary_info.state": {
            "dtype": "float32",
            "shape": (1,),
            "names": ["state"],
        },
        "complementary_info.is_recoverypolicy": {
            "dtype": "float32",
            "shape": (1,),
            "names": ["is_recoverypolicy"],
        },
        "complementary_info.recovery_attempt_id": {
            "dtype": "int64",
            "shape": (1,),
            "names": ["recovery_attempt_id"],
        },
        "complementary_info.is_recovery_success": {
            "dtype": "int64",
            "shape": (1,),
            "names": ["is_recovery_success"],
        },
        "complementary_info.recovery_language_id": {
            "dtype": "string",
            "shape": (1,),
            "names": ["recovery_language_id"],
        },
        "complementary_info.recovery_language": {
            "dtype": "string",
            "shape": (1,),
            "names": ["recovery_language"],
        },
        "complementary_info.collector_policy_id": {
            "dtype": "string",
            "shape": (1,),
            "names": ["collector_policy_id"],
        },
    }
    for lr_key, shape in image_shapes.items():
        features[lr_key] = {
            "dtype": "video",
            "shape": shape,
            "names": ["height", "width", "channels"],
        }
    return features


def _read_joint_14d(group: h5py.Group) -> np.ndarray:
    la = np.asarray(group["left_arm_joint_states"], dtype=np.float32)
    lg = np.asarray(group["left_ee_joint_states"], dtype=np.float32)
    ra = np.asarray(group["right_arm_joint_states"], dtype=np.float32)
    rg = np.asarray(group["right_ee_joint_states"], dtype=np.float32)
    if lg.ndim == 1:
        lg = lg[:, None]
    if rg.ndim == 1:
        rg = rg[:, None]
    return np.concatenate([la, lg, ra, rg], axis=-1).astype(np.float32)


def _probe_hdf5_schema(hdf5_path: Path) -> tuple[dict[str, tuple[int, int, int]], int]:
    with h5py.File(hdf5_path, "r") as f:
        fps = int(np.asarray(f["additional_info"]["frequency"]).item()) if "additional_info" in f else 15
        image_shapes: dict[str, tuple[int, int, int]] = {}
        vision = f["vision"]
        for hdf5_cam, lr_key in HDF5_CAMERA_MAP.items():
            if hdf5_cam in vision and "colors" in vision[hdf5_cam]:
                first_img = decode_image_bit(vision[hdf5_cam]["colors"][0])
                h, w, c = first_img.shape
                image_shapes[lr_key] = (int(h), int(w), int(c))
    if not image_shapes:
        raise ValueError(f"No supported RGB camera streams found in {hdf5_path}")
    return image_shapes, fps


def convert_hdf5_dir(
    *,
    hdf5_dir: Path,
    output_root: Path,
    repo_id: str,
    task: str,
    fps_override: int | None = None,
    max_episodes: int | None = None,
    overwrite: bool = False,
) -> None:
    hdf5_paths = sorted(hdf5_dir.glob("episode_*.hdf5"))
    if not hdf5_paths:
        raise FileNotFoundError(f"No episode_*.hdf5 files found under {hdf5_dir}")
    if max_episodes is not None:
        hdf5_paths = hdf5_paths[:max_episodes]

    if output_root.exists():
        if not overwrite:
            raise FileExistsError(f"Output directory already exists: {output_root} (pass --overwrite to replace)")
        shutil.rmtree(output_root)

    image_shapes, detected_fps = _probe_hdf5_schema(hdf5_paths[0])
    fps = int(fps_override) if fps_override is not None else int(detected_fps)
    features = build_robotwin_lerobot_features(image_shapes)

    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        fps=fps,
        root=output_root,
        robot_type="aloha_agilex",
        features=features,
        use_videos=True,
    )

    total_frames = 0
    for ep_idx, path in enumerate(hdf5_paths):
        with h5py.File(path, "r") as f:
            states = _read_joint_14d(f["state"])
            actions = _read_joint_14d(f["action"])
            num_frames = min(len(states), len(actions))
            vision = f["vision"]
            cam_buffers = {
                lr_key: vision[hdf5_cam]["colors"]
                for hdf5_cam, lr_key in HDF5_CAMERA_MAP.items()
                if lr_key in image_shapes
            }
            for t in range(num_frames):
                frame: dict[str, Any] = {
                    "action": actions[t],
                    "observation.state": states[t],
                    "complementary_info.policy_action": actions[t],
                    "complementary_info.is_intervention": np.array([0.0], dtype=np.float32),
                    "complementary_info.state": np.array([1.0], dtype=np.float32),
                    "complementary_info.is_recoverypolicy": np.array([0.0], dtype=np.float32),
                    "complementary_info.recovery_attempt_id": np.array([0], dtype=np.int64),
                    "complementary_info.is_recovery_success": np.array([-1], dtype=np.int64),
                    "complementary_info.recovery_language_id": "",
                    "complementary_info.recovery_language": "",
                    "complementary_info.collector_policy_id": "robotwin_oracle_demo",
                    "task": task,
                }
                for lr_key, buf in cam_buffers.items():
                    frame[lr_key] = decode_image_bit(buf[t])
                dataset.add_frame(frame)
            dataset.save_episode(extra_episode_metadata={"episode_success": "success"})
            total_frames += num_frames
            logging.info("Converted episode %d/%d (%s, %d frames)", ep_idx + 1, len(hdf5_paths), path.name, num_frames)

    dataset.finalize()
    logging.info("Finished conversion: %d episodes, %d frames -> %s", len(hdf5_paths), total_frames, output_root)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Convert RoboTwin 2.0 HDF5 data to Evo-RL LeRobot v3.0 dataset")
    parser.add_argument("--hdf5-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--repo-id", type=str, required=True)
    parser.add_argument("--task", type=str, default="Place the empty cup on the coaster.")
    parser.add_argument("--fps", type=int, default=None, help="Override FPS (defaults to HDF5 frequency, usually 15)")
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    convert_hdf5_dir(
        hdf5_dir=args.hdf5_dir,
        output_root=args.output_root,
        repo_id=args.repo_id,
        task=args.task,
        fps_override=args.fps,
        max_episodes=args.max_episodes,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
