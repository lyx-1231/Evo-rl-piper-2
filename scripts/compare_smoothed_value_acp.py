#!/usr/bin/env python3
"""Read-only A/B comparison of 15-frame (0.5s @ 30fps) moving-median Value smoothing.

- Keeps ALL other ACP logic/hyperparameters 100% identical (`n_step=30`, `positive_ratio=0.3`,
  `force_intervention_positive=True`, single global threshold).
- Strictly READ-ONLY on the dataset by default (does NOT modify any parquet or info.json unless
  `--write-to-dataset` is explicitly passed, in which case it writes to separate `*_s15` columns).
- Exports comparison PNG plots and MP4 videos to `outputs/value_crossfit/kettle_r1_180_5fold/viz_smooth15`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.lib.stride_tricks import sliding_window_view

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402
from lerobot.scripts.lerobot_value_infer import (  # noqa: E402
    _binarize_advantages,
    _build_episode_info,
    _compute_dense_rewards_from_targets,
    _compute_n_step_advantages,
    _compute_task_thresholds,
    _write_columns_in_place,
)
from lerobot.values.pistar06.modeling_pistar06 import compute_normalized_value_targets  # noqa: E402
from viz_value_infer import (  # noqa: E402
    decode_episode_frames,
    parse_episodes_arg,
    render_episode_video,
    render_static_plot,
)


def moving_median_1d(v: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(v) <= 1:
        return v.astype(np.float32, copy=True)
    L = len(v)
    half_left = (window - 1) // 2
    half_right = window - half_left
    out = np.empty(L, dtype=np.float32)
    if L >= window:
        right_trim = window - 1 - half_left
        end_idx = L - right_trim
        out[half_left:end_idx] = np.median(sliding_window_view(v, window), axis=1).astype(np.float32)
        for t in range(0, half_left):
            out[t] = float(np.median(v[0 : min(L, t + half_right)]))
        for t in range(end_idx, L):
            out[t] = float(np.median(v[max(0, t - half_left) : L]))
    else:
        for t in range(L):
            out[t] = float(np.median(v[max(0, t - half_left) : min(L, t + half_right)]))
    return out


def print_summary_block(
    title: str,
    val: np.ndarray,
    adv: np.ndarray,
    ind: np.ndarray,
    inter_mask: np.ndarray,
    is_succ: np.ndarray,
    thresholds: dict[int, float] | None = None,
) -> None:
    th_str = f" | thresholds={thresholds}" if thresholds is not None else ""
    print(f"[{title}]{th_str}")
    print(f"  value      : min={val.min():.4f}, p50={np.median(val):.4f}, max={val.max():.4f}")
    print(f"  advantage  : min={adv.min():.4f}, p50={np.median(adv):.4f}, max={adv.max():.4f}")
    print(f"  indicator=1: overall={ind.mean():.4f}")
    if np.any(inter_mask):
        print(
            f"  inter      : ind=1 on inter={ind[inter_mask].mean():.4f} | "
            f"ind=1 on non-inter={ind[~inter_mask].mean():.4f}"
        )
    for label, m in [("success", is_succ), ("failure", ~is_succ)]:
        if np.any(m):
            print(
                f"  [{label:7s}]  : frames={int(m.sum()):6d} | "
                f"val_mean={val[m].mean():.4f} | adv_mean={adv[m].mean():+.4f} | ind=1: {ind[m].mean():.4f}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Read-only A/B comparison of 15-frame moving-median Value smoothing.")
    parser.add_argument("--repo-id", type=str, default="local/kettle_demo100androllout80_180")
    parser.add_argument("--dataset-root", type=Path, default=Path("./datas/kettle_demo100androllout80_180"))
    parser.add_argument("--smooth-window", type=int, default=15, help="Moving median window in frames (15 = 0.5s @ 30fps).")
    parser.add_argument("--n-step", type=int, default=30)
    parser.add_argument("--positive-ratio", type=float, default=0.3)
    parser.add_argument("--c-fail-coef", type=float, default=1.0)
    parser.add_argument("--source-value-field", type=str, default="complementary_info.value_r1_cf5")
    parser.add_argument("--source-advantage-field", type=str, default="complementary_info.advantage_r1_cf5")
    parser.add_argument("--source-indicator-field", type=str, default="complementary_info.acp_indicator_r1_cf5")
    parser.add_argument("--episodes", type=str, default="0,1,100,105,110,120", help="Episodes to render for visual comparison.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/value_crossfit/kettle_r1_180_5fold/viz_smooth15"),
    )
    parser.add_argument("--no-video", action="store_true", help="Only render PNG plots (skip MP4 video rendering).")
    parser.add_argument(
        "--target-suffix",
        type=str,
        default="",
        help="Optional suffix for plot labels / --write-to-dataset columns (auto-derived if empty).",
    )
    parser.add_argument(
        "--write-to-dataset",
        action="store_true",
        help="Optional: also persist new columns into dataset parquets (default: False, 100% read-only).",
    )
    args = parser.parse_args()

    root = args.dataset_root.resolve()
    dataset = LeRobotDataset(repo_id=args.repo_id, root=root, download_videos=False)
    raw_frames = dataset.hf_dataset.with_format(None)
    frame_count = len(raw_frames)

    for col in (args.source_value_field, args.source_advantage_field, args.source_indicator_field):
        if col not in raw_frames.column_names:
            raise KeyError(f"Column '{col}' not found in dataset!")

    absolute_indices = np.asarray(raw_frames["index"], dtype=np.int64)
    task_indices = np.asarray(raw_frames["task_index"], dtype=np.int64)
    episode_indices = np.asarray(raw_frames["episode_index"], dtype=np.int64)
    frame_indices = np.asarray(raw_frames["frame_index"], dtype=np.int64)
    timestamps = np.asarray(raw_frames["timestamp"], dtype=np.float32)

    raw_val = np.asarray(raw_frames[args.source_value_field], dtype=np.float32).reshape(-1)
    raw_adv = np.asarray(raw_frames[args.source_advantage_field], dtype=np.float32).reshape(-1)
    raw_ind = np.asarray(raw_frames[args.source_indicator_field], dtype=np.int64).reshape(-1)

    if "complementary_info.is_intervention" in raw_frames.column_names:
        interventions = np.asarray(raw_frames["complementary_info.is_intervention"], dtype=np.float32).reshape(-1)
    else:
        interventions = np.zeros(frame_count, dtype=np.float32)

    cpid_arr: np.ndarray | None = None
    if "complementary_info.collector_policy_id" in raw_frames.column_names:
        raw_cpid = raw_frames["complementary_info.collector_policy_id"]
        cpid_arr = np.array([x[0] if isinstance(x, list) else x for x in raw_cpid])

    order = np.lexsort((frame_indices, episode_indices))
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(frame_count)

    ep_sorted = episode_indices[order]
    fr_sorted = frame_indices[order]
    tk_sorted = task_indices[order]
    val_sorted = raw_val[order]
    int_sorted = interventions[order]

    # ONLY CHANGE: per-episode 15-frame moving median smoothing on predicted Value
    smooth_val_sorted = np.empty_like(val_sorted, dtype=np.float32)
    split_pts = np.flatnonzero(np.diff(ep_sorted) != 0) + 1
    starts = np.concatenate(([0], split_pts))
    ends = np.concatenate((split_pts, [frame_count]))
    for s, e in zip(starts, ends):
        smooth_val_sorted[s:e] = moving_median_1d(val_sorted[s:e], args.smooth_window)

    episode_info, task_max_lengths = _build_episode_info(
        dataset=dataset,
        success_field="episode_success",
        default_success="failure",
    )
    value_targets = compute_normalized_value_targets(
        episode_indices=ep_sorted,
        frame_indices=fr_sorted,
        episode_info=episode_info,
        task_max_lengths=task_max_lengths,
        c_fail_coef=args.c_fail_coef,
        clip_min=-1.0,
        clip_max=0.0,
    )
    rewards = _compute_dense_rewards_from_targets(value_targets, ep_sorted, fr_sorted)
    smooth_adv_sorted = _compute_n_step_advantages(
        rewards=rewards,
        values=smooth_val_sorted,
        episode_indices=ep_sorted,
        frame_indices=fr_sorted,
        n_step=args.n_step,
    )
    thresholds = _compute_task_thresholds(
        task_indices=tk_sorted,
        advantages=smooth_adv_sorted,
        positive_ratio=args.positive_ratio,
    )
    smooth_ind_sorted = _binarize_advantages(
        task_indices=tk_sorted,
        advantages=smooth_adv_sorted,
        thresholds=thresholds,
        interventions=int_sorted,
        force_intervention_positive=True,
    )

    smooth_val = smooth_val_sorted[inv_order].astype(np.float32)
    smooth_adv = smooth_adv_sorted[inv_order].astype(np.float32)
    smooth_ind = smooth_ind_sorted[inv_order].astype(np.int64)

    inter_mask = interventions > 0.5
    is_succ = np.array([episode_info[int(e)].success for e in episode_indices], dtype=np.bool_)

    suffix_parts: list[str] = []
    if args.n_step != 30:
        suffix_parts.append(f"n{args.n_step}")
    if args.smooth_window > 1:
        suffix_parts.append(f"s{args.smooth_window}")
    if abs(args.positive_ratio - 0.3) > 1e-6:
        suffix_parts.append(f"p{int(round(args.positive_ratio * 100))}")
    auto_suffix = "_" + "_".join(suffix_parts) if suffix_parts else "_cmp"
    suffix = args.target_suffix if args.target_suffix else auto_suffix

    print("=" * 80)
    print(
        f"A/B Comparison: Raw 5-Fold OOF (p=0.30, w=1) vs "
        f"(positive_ratio={args.positive_ratio:.2f}, smooth_window={args.smooth_window} [{args.smooth_window/30.0:.2f}s])"
    )
    print("=" * 80)
    print_summary_block("BEFORE (Raw _r1_cf5, p=0.30)", raw_val, raw_adv, raw_ind, inter_mask, is_succ)
    print("-" * 80)
    print_summary_block(
        f"AFTER  (p={args.positive_ratio:.2f}, w={args.smooth_window})",
        smooth_val,
        smooth_adv,
        smooth_ind,
        inter_mask,
        is_succ,
        thresholds=thresholds,
    )
    print("-" * 80)

    # Load video metadata for visualization
    info = json.loads((root / "meta/info.json").read_text())
    fps = float(info.get("fps", 30))
    ep_files = sorted((root / "meta/episodes").glob("**/*.parquet"))
    ep_table = pa.concat_tables([pq.read_table(p) for p in ep_files])
    ep_cols = set(ep_table.column_names)
    has_head_vid = "videos/observation.images.head/chunk_index" in ep_cols
    has_wrist_vid = "videos/observation.images.wrist/chunk_index" in ep_cols

    ep_meta: dict[int, dict[str, Any]] = {}
    for i in range(len(ep_table)):
        e = int(ep_table["episode_index"][i].as_py())
        m: dict[str, Any] = {"success": episode_info[e].success}
        if has_head_vid:
            m["head_chunk"] = int(ep_table["videos/observation.images.head/chunk_index"][i].as_py())
            m["head_file"] = int(ep_table["videos/observation.images.head/file_index"][i].as_py())
            m["head_from"] = float(ep_table["videos/observation.images.head/from_timestamp"][i].as_py())
        if has_wrist_vid:
            m["wrist_chunk"] = int(ep_table["videos/observation.images.wrist/chunk_index"][i].as_py())
            m["wrist_file"] = int(ep_table["videos/observation.images.wrist/file_index"][i].as_py())
            m["wrist_from"] = float(ep_table["videos/observation.images.wrist/from_timestamp"][i].as_py())
        ep_meta[e] = m

    available_eps = sorted(ep_meta.keys())
    target_eps = parse_episodes_arg(args.episodes, available_eps)

    print("Selected Episodes pos(1) Comparison:")
    for e_id in target_eps:
        m = episode_indices == e_id
        outcome_tag = "SUCC" if ep_meta[e_id]["success"] else "FAIL"
        inter_pct = 100.0 * float(inter_mask[m].mean())
        before_pct = 100.0 * float((raw_ind[m] == 1).mean())
        after_pct = 100.0 * float((smooth_ind[m] == 1).mean())
        print(
            f"  Ep {e_id:3d} [{outcome_tag}] (inter={inter_pct:4.1f}%): "
            f"BEFORE pos(1)={before_pct:5.1f}%  -->  AFTER pos(1)={after_pct:5.1f}%  ({after_pct - before_pct:+5.1f}%)"
        )
    print("=" * 80)

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    val_label = f"{args.source_value_field}{suffix}"
    ind_label = f"{args.source_indicator_field}{suffix}"

    for e_id in target_eps:
        mask = episode_indices == e_id
        ep_ord = np.argsort(frame_indices[mask])
        e_fr = frame_indices[mask][ep_ord]
        e_ts = timestamps[mask][ep_ord]
        e_val = smooth_val[mask][ep_ord]
        e_adv = smooth_adv[mask][ep_ord]
        e_ind = smooth_ind[mask][ep_ord]
        e_inter = inter_mask[mask][ep_ord]
        e_cpid = cpid_arr[mask][ep_ord] if cpid_arr is not None else None
        meta = ep_meta[e_id]

        out_png = out_dir / f"ep_{e_id:03d}_value_plot.png"
        render_static_plot(
            out_png=out_png,
            e_id=e_id,
            fps=fps,
            succ=meta["success"],
            e_fr=e_fr,
            e_val=e_val,
            e_adv=e_adv,
            e_ind=e_ind,
            e_inter=e_inter,
            e_cpid=e_cpid,
            val_col=val_label,
            ind_col=ind_label,
        )
        print(f"  [PNG] {out_png}")

        if not args.no_video and has_head_vid:
            head_vid = root / f"videos/observation.images.head/chunk-{meta['head_chunk']:03d}/file-{meta['head_file']:03d}.mp4"
            head_frames = decode_episode_frames(head_vid, meta["head_from"], e_ts)
            wrist_frames = None
            if has_wrist_vid:
                wrist_vid = (
                    root / f"videos/observation.images.wrist/chunk-{meta['wrist_chunk']:03d}/file-{meta['wrist_file']:03d}.mp4"
                )
                wrist_frames = decode_episode_frames(wrist_vid, meta["wrist_from"], e_ts)
            out_mp4 = out_dir / f"ep_{e_id:03d}_value_viz.mp4"
            render_episode_video(
                out_mp4=out_mp4,
                e_id=e_id,
                fps=fps,
                succ=meta["success"],
                e_ts=e_ts,
                e_val=e_val,
                e_adv=e_adv,
                e_ind=e_ind,
                e_inter=e_inter,
                e_cpid=e_cpid,
                head_frames=head_frames,
                wrist_frames=wrist_frames,
            )
            print(f"  [MP4] {out_mp4} ({out_mp4.stat().st_size / 1e6:.2f} MB)")

    if args.write_to_dataset:
        adv_label = f"{args.source_advantage_field}{suffix}"
        _write_columns_in_place(
            dataset_root=root,
            absolute_indices=absolute_indices,
            columns={
                val_label: smooth_val,
                adv_label: smooth_adv,
                ind_label: smooth_ind,
            },
            feature_infos={
                val_label: {"dtype": "float32", "shape": (1,), "names": None},
                adv_label: {"dtype": "float32", "shape": (1,), "names": None},
                ind_label: {"dtype": "int64", "shape": (1,), "names": None},
            },
        )
        print(f"[Written] Added new columns ({val_label}, {adv_label}, {ind_label}) to {root}")
    else:
        print(f"[Read-Only] Dataset files were NOT modified (pass --write-to-dataset to save *{suffix} columns).")


if __name__ == "__main__":
    main()
