#!/usr/bin/env python3
"""Compute global n-step advantages and 0/1 ACP indicators from stitched K-fold out-of-fold values.

Supports optional per-episode moving-median smoothing (`--smooth-window`, default 15 = 0.5s @ 30fps)
and global quantile thresholding (`--positive-ratio`, default 0.4).
Reuses the exact functions from `lerobot.scripts.lerobot_value_infer` and `modeling_pistar06`
without modifying any existing codebase files, ensuring 100% compatibility with `lerobot-train --acp.enable=true`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.scripts.lerobot_value_infer import (
    _binarize_advantages,
    _build_episode_info,
    _compute_dense_rewards_from_targets,
    _compute_n_step_advantages,
    _compute_task_thresholds,
    _write_columns_in_place,
)
from lerobot.values.pistar06.modeling_pistar06 import compute_normalized_value_targets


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Finalize global ACP advantage and 0/1 indicator after K-fold OOF value_infer.")
    parser.add_argument("--repo-id", type=str, default="local/kettle_demo100androllout80_180")
    parser.add_argument("--dataset-root", type=Path, default=Path("./datas/kettle_demo100androllout80_180"))
    parser.add_argument("--success-field", type=str, default="episode_success")
    parser.add_argument("--default-success", type=str, default="failure")
    parser.add_argument("--task-index-feature", type=str, default="task_index")
    parser.add_argument("--intervention-field", type=str, default="complementary_info.is_intervention")
    parser.add_argument(
        "--raw-value-field",
        type=str,
        default="complementary_info.value_r1_cf5",
        help="Input stitched raw out-of-fold value column written by per-fold lerobot-value-infer.",
    )
    parser.add_argument(
        "--value-field",
        type=str,
        default="complementary_info.value_r1_cf5_s15_p40",
        help="Output final (smoothed) value column.",
    )
    parser.add_argument("--advantage-field", type=str, default="complementary_info.advantage_r1_cf5_s15_p40")
    parser.add_argument("--indicator-field", type=str, default="complementary_info.acp_indicator_r1_cf5_s15_p40")
    parser.add_argument("--smooth-window", type=int, default=15, help="Per-episode moving median window (15 = 0.5s @ 30fps; 1 = no smoothing).")
    parser.add_argument("--n-step", type=int, default=30)
    parser.add_argument("--positive-ratio", type=float, default=0.4)
    parser.add_argument("--c-fail-coef", type=float, default=1.0)
    parser.add_argument("--bin-min", type=float, default=-1.0)
    parser.add_argument("--bin-max", type=float, default=0.0)
    parser.add_argument(
        "--force-intervention-positive",
        type=lambda s: s.lower() in {"1", "true", "yes"},
        default=True,
    )
    args = parser.parse_args()

    dataset = LeRobotDataset(
        repo_id=args.repo_id,
        root=args.dataset_root,
        download_videos=False,
    )
    raw_frames = dataset.hf_dataset.with_format(None)
    frame_count = len(raw_frames)
    source_val_col = args.raw_value_field or args.value_field
    if source_val_col not in raw_frames.column_names:
        raise KeyError(f"Stitched OOF value column '{source_val_col}' not found in dataset!")

    absolute_indices = np.asarray(raw_frames["index"], dtype=np.int64)
    task_indices = np.asarray(raw_frames[args.task_index_feature], dtype=np.int64)
    episode_indices = np.asarray(raw_frames["episode_index"], dtype=np.int64)
    frame_indices = np.asarray(raw_frames["frame_index"], dtype=np.int64)
    raw_predicted_values = np.asarray(raw_frames[source_val_col], dtype=np.float32).reshape(-1)

    bad_mask = ~np.isfinite(raw_predicted_values)
    if bool(np.any(bad_mask)):
        bad_eps = sorted(np.unique(episode_indices[bad_mask]).tolist())
        raise RuntimeError(
            f"Found {int(np.sum(bad_mask))} NaN/Inf frames in '{source_val_col}' "
            f"(affected episodes: {bad_eps}). Make sure all K folds finished inference!"
        )

    if args.intervention_field in raw_frames.column_names:
        interventions = np.asarray(raw_frames[args.intervention_field], dtype=np.float32).reshape(-1)
    else:
        interventions = np.zeros(frame_count, dtype=np.float32)

    # Sort chronologically by (episode_index, frame_index) before per-episode smoothing & n-step lookahead
    order = np.lexsort((frame_indices, episode_indices))
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(frame_count)

    ep_sorted = episode_indices[order]
    fr_sorted = frame_indices[order]
    tk_sorted = task_indices[order]
    raw_val_sorted = raw_predicted_values[order]
    int_sorted = interventions[order]

    val_sorted = np.empty_like(raw_val_sorted, dtype=np.float32)
    split_pts = np.flatnonzero(np.diff(ep_sorted) != 0) + 1
    starts = np.concatenate(([0], split_pts))
    ends = np.concatenate((split_pts, [frame_count]))
    for s, e in zip(starts, ends):
        val_sorted[s:e] = moving_median_1d(raw_val_sorted[s:e], args.smooth_window)

    episode_info, task_max_lengths = _build_episode_info(
        dataset=dataset,
        success_field=args.success_field,
        default_success=args.default_success,
    )
    value_targets = compute_normalized_value_targets(
        episode_indices=ep_sorted,
        frame_indices=fr_sorted,
        episode_info=episode_info,
        task_max_lengths=task_max_lengths,
        c_fail_coef=args.c_fail_coef,
        clip_min=args.bin_min,
        clip_max=args.bin_max,
    )
    rewards = _compute_dense_rewards_from_targets(value_targets, ep_sorted, fr_sorted)
    adv_sorted = _compute_n_step_advantages(
        rewards=rewards,
        values=val_sorted,
        episode_indices=ep_sorted,
        frame_indices=fr_sorted,
        n_step=args.n_step,
    )
    thresholds = _compute_task_thresholds(
        task_indices=tk_sorted,
        advantages=adv_sorted,
        positive_ratio=args.positive_ratio,
    )
    ind_sorted = _binarize_advantages(
        task_indices=tk_sorted,
        advantages=adv_sorted,
        thresholds=thresholds,
        interventions=int_sorted,
        force_intervention_positive=args.force_intervention_positive,
    )

    final_values = val_sorted[inv_order].astype(np.float32)
    advantages = adv_sorted[inv_order].astype(np.float32)
    indicators = ind_sorted[inv_order].astype(np.int64)

    columns = {
        args.value_field: final_values,
        args.advantage_field: advantages,
        args.indicator_field: indicators,
    }
    feature_infos = {
        args.value_field: {"dtype": "float32", "shape": (1,), "names": None},
        args.advantage_field: {"dtype": "float32", "shape": (1,), "names": None},
        args.indicator_field: {"dtype": "int64", "shape": (1,), "names": None},
    }
    _write_columns_in_place(
        dataset_root=Path(dataset.root),
        absolute_indices=absolute_indices,
        columns=columns,
        feature_infos=feature_infos,
    )

    print("=" * 76)
    print(f"5-Fold Cross-Fitted ACP Annotations Written to: {dataset.root}")
    print(f"  raw_value_field: {source_val_col}")
    print(f"  value_field    : {args.value_field} (smooth_window={args.smooth_window})")
    print(f"  advantage_field: {args.advantage_field} (n_step={args.n_step}, positive_ratio={args.positive_ratio}, thresholds={thresholds})")
    print(f"  indicator_field: {args.indicator_field} (unique={np.unique(indicators).tolist()})")
    print("-" * 76)
    print(f"Total frames: {frame_count} | NaN/Inf: val={bool(np.any(~np.isfinite(final_values)))}, adv={bool(np.any(~np.isfinite(advantages)))}")
    print(f"value       : min={final_values.min():.4f}, p50={np.median(final_values):.4f}, max={final_values.max():.4f}")
    print(f"advantage   : min={advantages.min():.4f}, p50={np.median(advantages):.4f}, max={advantages.max():.4f}")
    print(f"indicator=1 : overall={indicators.mean():.4f}")

    inter_mask = interventions > 0.5
    if np.any(inter_mask):
        print(
            f"intervention: frames={int(inter_mask.sum())} ({inter_mask.mean():.2%}) | "
            f"ind=1 on inter={indicators[inter_mask].mean():.4f} | "
            f"ind=1 on non-inter={indicators[~inter_mask].mean():.4f}"
        )

    is_succ = np.array([episode_info[int(e)].success for e in episode_indices], dtype=np.bool_)
    for label, m in [("success", is_succ), ("failure", ~is_succ)]:
        if np.any(m):
            print(
                f"[{label:7s}] frames={int(m.sum()):6d} | "
                f"val_mean={final_values[m].mean():.4f} | "
                f"adv_mean={advantages[m].mean():+.4f} | "
                f"ind=1: {indicators[m].mean():.4f}"
            )
    print("=" * 76)


if __name__ == "__main__":
    main()
