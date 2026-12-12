#!/usr/bin/env python3
"""Create a cleaned 0/1 ACP indicator column for grasp-skill rollouts (non-destructive).

Adds a NEW indicator column (default: `complementary_info.acp_indicator_r1_cf5_s15_p40_skillclean`)
to the merged dataset without modifying or deleting any existing columns, by cross-referencing
fine-grained recovery stage and outcome metadata from the raw rollout dataset.

Labeling rules (aligned with `lerobot_value_infer.py` + `pi05` chunk_size=50 kinematics):
1. Exclude artificial software thinking/waiting pauses from the `positive_ratio` (0.4) quantile pool
   and force them to `0`:
   - Pause 1 (at `q_obs` before grasp): `retreat_settle`, `vlm_diagnose`, `human_review`,
     `plan_head_coarse`, plus the final `<= arrival_tol_deg` (5.0 deg) deceleration frames of `retreat_to_obs`.
   - Pause 2 (at `q_look` above kettle): `wrist_look_settle`, `plan_wrist_grasp`, plus the final
     `<= arrival_tol_deg` (5.0 deg) deceleration frames of `wrist_look`.
   - Pause 3 (at `q_obs` after placement): `retreat_verify_settle`, `vlm_verify`, `verify_*_return`,
     plus the final `<= arrival_tol_deg` (5.0 deg) deceleration frames of `retreat_after_place`.
2. Compute the `(1 - positive_ratio)` quantile threshold across all remaining real physical frames
   (demos + base VLA + human interventions + grasp-skill motion frames), matching `lerobot_value_infer.py`.
3. Force `1 (positive)` on:
   - Manual human teleop interventions (`is_intervention > 0.5`).
   - Verified successful (`is_recovery_success == 1`) grasp-skill continuous motion segments:
     active `retreat_to_obs` (>5 deg), active `wrist_look` (>5 deg), full grasp-and-place chain
     (`open_gripper` through `place_lift_up`, including the three 0.25s mechanical gripper settles
     `close_settle`, `lift_verify_settle`, `release_settle`), and active `retreat_after_place` (>5 deg).
4. Force `0 (negative)` on all thinking/waiting pause frames and failed recovery blocks (`is_recovery_success != 1`).
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.scripts.lerobot_value_infer import (
    _update_feature_metadata,
    _write_columns_in_place,
)

PRE_GRASP_PAUSE_STAGES = {
    "recovery_hold:retreat_settle",
    "recovery_hold:vlm_diagnose",
    "recovery_hold:human_review",
    "recovery_hold:plan_head_coarse",
}
WRIST_THINK_PAUSE_STAGES = {
    "grasp_policy:wrist_look_settle",
    "grasp_policy:plan_wrist_grasp",
}
POST_PLACE_VERIFY_PAUSE_STAGES = {
    "grasp_policy:retreat_verify_settle",
    "recovery_hold:vlm_verify",
    "recovery_hold:verify_success_return",
    "recovery_hold:verify_failed_return",
    "recovery_hold:verify_error_return",
}
ALL_PAUSE_STAGES = PRE_GRASP_PAUSE_STAGES | WRIST_THINK_PAUSE_STAGES | POST_PLACE_VERIFY_PAUSE_STAGES

APPROACH_TO_PAUSE_STAGES = {
    "recovery_hold:retreat_to_obs",
    "grasp_policy:wrist_look",
    "grasp_policy:retreat_after_place",
}

CORE_GRASP_PLACE_STAGES = {
    "grasp_policy:open_gripper",
    "grasp_policy:pre_grasp",
    "grasp_policy:approach_grasp",
    "grasp_policy:close_gripper",
    "grasp_policy:close_settle",
    "grasp_policy:lift_object",
    "grasp_policy:lift_verify_settle",
    "grasp_policy:place_above",
    "grasp_policy:place_down",
    "grasp_policy:release_gripper",
    "grasp_policy:release_settle",
    "grasp_policy:place_lift_up",
}


def _find_contiguous_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return [start, end) index pairs for contiguous True runs in 1D boolean `mask`."""
    runs: list[tuple[int, int]] = []
    n = len(mask)
    i = 0
    while i < n:
        if mask[i]:
            j = i + 1
            while j < n and mask[j]:
                j += 1
            runs.append((i, j))
            i = j
        else:
            i += 1
    return runs


def main() -> None:
    parser = argparse.ArgumentParser(description="Write cleaned ACP 0/1 indicator column for grasp-skill dataset.")
    parser.add_argument("--repo-id", type=str, default="local/kettle_demo100and_graspskill_rollout80_180")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("/home/zhiyu/project/Evo-RL/datas/kettle_demo100and_graspskill_rollout80_180"),
    )
    parser.add_argument(
        "--raw-rollout-root",
        type=Path,
        default=Path("/home/zhiyu/project/Evo-RL/datas/eval_kettle_graspskill_rollout80"),
        help="Read-only raw rollout dataset containing fine-grained recovery_language_id and is_recovery_success.",
    )
    parser.add_argument("--demo-count", type=int, default=100)
    parser.add_argument("--advantage-field", type=str, default="complementary_info.advantage_r1_cf5_s15_p40")
    parser.add_argument("--base-indicator-field", type=str, default="complementary_info.acp_indicator_r1_cf5_s15_p40")
    parser.add_argument(
        "--new-indicator-field",
        type=str,
        default="complementary_info.acp_indicator_r1_cf5_s15_p40_skillclean",
    )
    parser.add_argument("--intervention-field", type=str, default="complementary_info.is_intervention")
    parser.add_argument("--collector-field", type=str, default="complementary_info.collector_policy_id")
    parser.add_argument("--task-index-feature", type=str, default="task_index")
    parser.add_argument("--positive-ratio", type=float, default=0.4)
    parser.add_argument(
        "--arrival-tol-deg",
        type=float,
        default=5.0,
        help="Max 6-joint L_inf distance (deg) to stationary waypoint treated as part of the pause arrival tail.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Compute and print comparison stats without writing.")
    args = parser.parse_args()

    if args.new_indicator_field == args.base_indicator_field:
        raise ValueError("--new-indicator-field must differ from --base-indicator-field to preserve existing labels!")

    m_files = sorted(glob.glob(str(args.dataset_root / "data/chunk-*/file-*.parquet")))
    r_files = sorted(glob.glob(str(args.raw_rollout_root / "data/chunk-*/file-*.parquet")))
    ep_files = sorted(glob.glob(str(args.dataset_root / "meta/episodes/**/*.parquet"), recursive=True))
    if not m_files or not r_files or not ep_files:
        raise FileNotFoundError("Missing parquet files in dataset-root or raw-rollout-root.")

    m_cols = [
        "index",
        "episode_index",
        "frame_index",
        args.task_index_feature,
        "observation.state",
        args.intervention_field,
        args.collector_field,
        args.advantage_field,
        args.base_indicator_field,
    ]
    r_cols = [
        "episode_index",
        "frame_index",
        "complementary_info.is_recovery_success",
        "complementary_info.recovery_language_id",
        "complementary_info.recovery_attempt_id",
    ]

    m_tbl = pa.concat_tables([pq.read_table(p, columns=m_cols) for p in m_files])
    r_tbl = pa.concat_tables([pq.read_table(p, columns=r_cols) for p in r_files])
    ep_tbl = pa.concat_tables([pq.read_table(p) for p in ep_files])

    # Sort chronologically by (episode_index, frame_index)
    m_ep = np.asarray(m_tbl["episode_index"].to_numpy(), dtype=np.int64)
    m_fr = np.asarray(m_tbl["frame_index"].to_numpy(), dtype=np.int64)
    m_ord = np.lexsort((m_fr, m_ep))
    inv_ord = np.empty_like(m_ord)
    inv_ord[m_ord] = np.arange(len(m_ord))

    abs_idx = np.asarray(m_tbl["index"].to_numpy(), dtype=np.int64)[m_ord]
    m_ep = m_ep[m_ord]
    m_fr = m_fr[m_ord]
    task_idx = np.asarray(m_tbl[args.task_index_feature].to_numpy(), dtype=np.int64)[m_ord]
    state = np.stack(m_tbl["observation.state"].to_numpy(zero_copy_only=False))[m_ord]
    inter = np.asarray(m_tbl[args.intervention_field].to_numpy(), dtype=np.float32).reshape(-1)[m_ord] > 0.5
    cid = np.array([str(x) for x in m_tbl[args.collector_field].to_pylist()], dtype=object)[m_ord]
    adv = np.asarray(m_tbl[args.advantage_field].to_numpy(), dtype=np.float32).reshape(-1)[m_ord]
    ind_before = np.asarray(m_tbl[args.base_indicator_field].to_numpy(), dtype=np.int64).reshape(-1)[m_ord]

    r_ep = np.asarray(r_tbl["episode_index"].to_numpy(), dtype=np.int64)
    r_fr = np.asarray(r_tbl["frame_index"].to_numpy(), dtype=np.int64)
    r_ord = np.lexsort((r_fr, r_ep))
    r_ep, r_fr = r_ep[r_ord], r_fr[r_ord]
    r_succ = np.asarray(r_tbl["complementary_info.is_recovery_success"].to_numpy(), dtype=np.int64).reshape(-1)[r_ord]
    r_lang = np.array([str(x) for x in r_tbl["complementary_info.recovery_language_id"].to_pylist()], dtype=object)[r_ord]

    # Strictly verify 1-to-1 frame alignment on rollout episodes
    rollout_mask = m_ep >= args.demo_count
    if int(np.sum(rollout_mask)) != len(r_ep):
        raise RuntimeError(f"Rollout frame count mismatch: merged={np.sum(rollout_mask)} vs raw={len(r_ep)}")
    if not np.array_equal(m_ep[rollout_mask] - args.demo_count, r_ep) or not np.array_equal(m_fr[rollout_mask], r_fr):
        raise RuntimeError("Rollout (episode_index, frame_index) alignment check failed!")

    n_total = len(m_ep)
    full_lang = np.full(n_total, "", dtype=object)
    full_rsucc = np.full(n_total, -1, dtype=np.int64)
    full_lang[rollout_mask] = r_lang
    full_rsucc[rollout_mask] = r_succ

    is_thinking_pause = np.zeros(n_total, dtype=bool)
    is_succ_skill_motion = np.zeros(n_total, dtype=bool)
    is_failed_recovery_block = np.zeros(n_total, dtype=bool)

    # Process each rollout episode's contiguous recovery blocks (`recovery_hold` + `grasp_policy`)
    for ep_id in np.unique(m_ep[rollout_mask]):
        ep_slice = np.where(m_ep == ep_id)[0]
        ep_is_rec = np.isin(cid[ep_slice], ["recovery_hold", "grasp_policy"])
        for b0_rel, b1_rel in _find_contiguous_runs(ep_is_rec):
            blk = ep_slice[b0_rel:b1_rel]
            blk_cids = cid[blk]
            blk_langs = full_lang[blk]
            blk_rsucc = full_rsucc[blk]

            # A recovery block succeeded iff its grasp_policy frames carry VLM-verified `is_recovery_success == 1`
            blk_succeeded = bool(np.any((blk_cids == "grasp_policy") & (blk_rsucc == 1)))

            # 1. Explicit thinking/waiting stages are always pauses (excluded from quantile pool & forced 0)
            pause_in_blk = np.isin(blk_langs, list(ALL_PAUSE_STAGES))

            # 2. Arrival deceleration tails (`<= arrival_tol_deg` from target waypoint) of the 3 approach-to-pause stages
            for stage_name in APPROACH_TO_PAUSE_STAGES:
                for s0_rel, s1_rel in _find_contiguous_runs(blk_langs == stage_name):
                    seg_global = blk[s0_rel:s1_rel]
                    # Reference stationary waypoint pose immediately at end of this segment
                    ref_idx = blk[s1_rel] if s1_rel < len(blk) else seg_global[-1]
                    waypoint_q = state[ref_idx, :6]
                    dist_deg = np.max(np.abs(state[seg_global, :6] - waypoint_q), axis=1)
                    tail_rel = dist_deg <= args.arrival_tol_deg
                    pause_in_blk[s0_rel:s1_rel] |= tail_rel

            is_thinking_pause[blk] |= pause_in_blk

            if not blk_succeeded:
                # Failed/aborted recovery attempt: non-pause frames are failed recovery motion (forced 0)
                is_failed_recovery_block[blk[~pause_in_blk]] = True
            else:
                # Verified successful recovery block: active bridge + grasp/place motions become positive skill frames
                active_skill_in_blk = (~pause_in_blk) & (
                    np.isin(blk_langs, list(CORE_GRASP_PLACE_STAGES | APPROACH_TO_PAUSE_STAGES))
                )
                # Sanity check: ensure no uncategorized stages exist inside a successful block
                uncategorized = (~pause_in_blk) & (~active_skill_in_blk)
                if np.any(uncategorized):
                    unknown_names = sorted(set(blk_langs[uncategorized].tolist()))
                    raise RuntimeError(f"Uncategorized recovery stage(s) in ep {ep_id}: {unknown_names}")
                is_succ_skill_motion[blk[active_skill_in_blk]] = True

    # Compute per-task (1 - positive_ratio) quantile threshold excluding ONLY artificial thinking pauses
    quantile = 1.0 - args.positive_ratio
    thresholds: dict[int, float] = {}
    real_pool_mask = ~is_thinking_pause
    for t_id in np.unique(task_idx):
        pool_adv = adv[(task_idx == t_id) & real_pool_mask]
        thresholds[int(t_id)] = float(np.quantile(pool_adv, quantile))

    # Binarize and apply deterministic overrides
    ind_after = np.zeros(n_total, dtype=np.int64)
    for t_id, thresh in thresholds.items():
        tm = task_idx == t_id
        ind_after[tm] = (adv[tm] >= thresh).astype(np.int64)

    ind_after[is_thinking_pause | is_failed_recovery_block] = 0
    ind_after[inter | is_succ_skill_motion] = 1

    # Summary comparison report
    succ_map = dict(zip(ep_tbl["episode_index"].to_pylist(), ep_tbl["episode_success"].to_pylist()))
    ep_succ = np.array([succ_map[int(e)] in (True, 1, "success", "Success") for e in m_ep])

    print("=" * 88)
    print("Grasp-Skill ACP 0/1 Re-Labeling Summary (Non-Destructive New Column)")
    print(f"  Dataset root       : {args.dataset_root}")
    print(f"  Existing column    : {args.base_indicator_field} (PRESERVED UNCHANGED)")
    print(f"  New column         : {args.new_indicator_field}")
    print(f"  Arrival buffer tol : <= {args.arrival_tol_deg:.1f} deg before thinking pauses")
    print(f"  New p{int(round(args.positive_ratio*100))} thresholds : {thresholds} (was ~0.000789)")
    print("-" * 88)
    print(f"  Total frames                       : {n_total:6d}")
    print(f"  Excluded thinking/arrival pauses   : {int(np.sum(is_thinking_pause)):6d} ({np.mean(is_thinking_pause):6.2%}) -> forced 0")
    print(f"  Failed recovery motion frames      : {int(np.sum(is_failed_recovery_block)):6d} ({np.mean(is_failed_recovery_block):6.2%}) -> forced 0")
    print(f"  Successful grasp-skill clean motion: {int(np.sum(is_succ_skill_motion)):6d} ({np.mean(is_succ_skill_motion):6.2%}) -> forced 1")
    print(f"  Manual human intervention frames   : {int(np.sum(inter)):6d} ({np.mean(inter):6.2%}) -> forced 1")
    print("-" * 88)

    groups = [
        ("ALL FRAMES (0..179)", np.ones(n_total, dtype=bool)),
        ("Initial Demos (0..99)", ~rollout_mask),
        ("Rollout Base VLA (autonomous)", rollout_mask & (cid == "pretrained_model")),
        ("Rollout Human Intervention", inter),
        ("Skill: Clean Active Motion (succ=1)", is_succ_skill_motion),
        ("Skill: Thinking/Arrival Pauses", is_thinking_pause),
        ("Skill: Failed Attempts (excl pause)", is_failed_recovery_block),
        ("Success Episodes (all frames)", ep_succ),
        ("Failure Episodes (all frames)", ~ep_succ),
    ]
    print(f"  {'Category':36s} | {'Frames':>7s} | {'BEFORE pos(1)':>15s} | {'AFTER pos(1)':>15s}")
    print("  " + "-" * 82)
    for label, mask in groups:
        cnt = int(np.sum(mask))
        b_p = float(np.mean(ind_before[mask])) if cnt else 0.0
        a_p = float(np.mean(ind_after[mask])) if cnt else 0.0
        print(f"  {label:36s} | {cnt:7d} | {b_p:6.2%} ({int(np.sum(ind_before[mask])):6d}) | {a_p:6.2%} ({int(np.sum(ind_after[mask])):6d})")
    print("=" * 88)

    if args.dry_run:
        print("[Dry-Run] No files were modified.")
        return

    # Snapshot existing columns before write to verify 100% preservation
    orig_ind_unsorted = ind_before[inv_ord].copy()
    new_ind_unsorted = ind_after[inv_ord]

    feature_infos = {
        args.new_indicator_field: {"dtype": "int64", "shape": (1,), "names": None},
    }
    _write_columns_in_place(
        dataset_root=args.dataset_root,
        absolute_indices=abs_idx[inv_ord],
        columns={args.new_indicator_field: new_ind_unsorted},
        feature_infos=feature_infos,
    )
    _update_feature_metadata(args.dataset_root, feature_infos)

    # Verify via LeRobotDataset reload that existing column is bit-identical and new column is valid
    ds_check = LeRobotDataset(repo_id=args.repo_id, root=args.dataset_root, download_videos=False)
    raw_check = ds_check.hf_dataset.with_format(None)
    reloaded_old = np.asarray(raw_check[args.base_indicator_field], dtype=np.int64).reshape(-1)
    reloaded_new = np.asarray(raw_check[args.new_indicator_field], dtype=np.int64).reshape(-1)

    if not np.array_equal(reloaded_old, orig_ind_unsorted):
        raise AssertionError(f"Existing column {args.base_indicator_field} changed unexpectedly!")
    if not np.array_equal(reloaded_new, new_ind_unsorted):
        raise AssertionError(f"New column {args.new_indicator_field} mismatch on reload!")
    if not set(np.unique(reloaded_new).tolist()).issubset({0, 1}):
        raise AssertionError(f"Invalid values in {args.new_indicator_field}: {np.unique(reloaded_new)}")

    print(f"[Verified] Existing column '{args.base_indicator_field}' is 100% bit-for-bit unchanged.")
    print(f"[Verified] New column '{args.new_indicator_field}' written and verified via LeRobotDataset ({len(reloaded_new)} frames).")


if __name__ == "__main__":
    main()
