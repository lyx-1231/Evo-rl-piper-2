#!/usr/bin/env python3
"""Prepare stratified episode-level K-fold splits for out-of-fold value cross-fitting.

Stratifies episodes by (data_source x has_intervention x episode_success) so each fold
receives an equal mix of initial demos, autonomous rollouts, intervened rollouts, and failures.
Does NOT modify the dataset.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def is_success_value(val: object) -> bool:
    return val in (True, 1, "success", "Success", "true", "True")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create stratified K-fold episode splits for value cross-fitting.")
    parser.add_argument("--dataset-root", type=Path, default=Path("./datas/kettle_demo100androllout80_180"))
    parser.add_argument("--num-folds", type=int, default=5)
    parser.add_argument("--demo-count", type=int, default=100, help="Episodes with index < demo_count are initial demos.")
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--success-field", type=str, default="episode_success")
    parser.add_argument("--intervention-field", type=str, default="complementary_info.is_intervention")
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("outputs/value_crossfit/kettle_r1_180_5fold/splits.json"),
    )
    args = parser.parse_args()

    if args.num_folds < 2:
        raise ValueError("--num-folds must be >= 2.")

    root = args.dataset_root.resolve()
    ep_files = sorted(glob.glob(str(root / "meta/episodes/**/*.parquet"), recursive=True))
    data_files = sorted(glob.glob(str(root / "data/chunk-*/file-*.parquet")))
    if not ep_files or not data_files:
        raise FileNotFoundError(f"Missing meta/episodes or data parquets under {root}")

    ep_tbl = pa.concat_tables([pq.read_table(p) for p in ep_files])
    if args.success_field not in ep_tbl.column_names:
        raise KeyError(f"Missing '{args.success_field}' in meta/episodes columns: {ep_tbl.column_names}")

    read_cols = ["episode_index"]
    sample_schema = pq.read_schema(data_files[0]).names
    has_inter_col = args.intervention_field in sample_schema
    if has_inter_col:
        read_cols.append(args.intervention_field)

    data_tbl = pa.concat_tables([pq.read_table(p, columns=read_cols) for p in data_files])
    data_ep = np.asarray(data_tbl["episode_index"].to_numpy(), dtype=np.int64)
    total_frames = int(len(data_ep))

    ep_has_inter: dict[int, bool] = {}
    if has_inter_col:
        inter_arr = np.asarray(data_tbl[args.intervention_field].to_numpy(), dtype=np.float32).reshape(-1) > 0.5
        for e in np.unique(data_ep):
            ep_has_inter[int(e)] = bool(np.any(inter_arr[data_ep == e]))

    ep_indices = [int(x) for x in ep_tbl["episode_index"].to_pylist()]
    ep_lengths = [int(x) for x in ep_tbl["length"].to_pylist()]
    ep_succs = [is_success_value(x) for x in ep_tbl[args.success_field].to_pylist()]

    ep_info: dict[int, dict[str, object]] = {}
    strata: dict[str, list[int]] = {
        "demo_success": [],
        "demo_failure": [],
        "rollout_auto_success": [],
        "rollout_inter_success": [],
        "rollout_auto_failure": [],
        "rollout_inter_failure": [],
    }

    for e, length, succ in sorted(zip(ep_indices, ep_lengths, ep_succs), key=lambda t: t[0]):
        is_demo = e < args.demo_count
        has_inter = ep_has_inter.get(e, False)
        if is_demo:
            stratum = "demo_success" if succ else "demo_failure"
        else:
            if succ:
                stratum = "rollout_inter_success" if has_inter else "rollout_auto_success"
            else:
                stratum = "rollout_inter_failure" if has_inter else "rollout_auto_failure"
        strata[stratum].append(e)
        ep_info[e] = {"length": length, "success": succ, "has_intervention": has_inter, "stratum": stratum}

    rng = np.random.default_rng(args.seed)
    fold_val: list[list[int]] = [[] for _ in range(args.num_folds)]
    cursor = 0
    for stratum_name, eps in strata.items():
        if not eps:
            continue
        shuffled = list(eps)
        rng.shuffle(shuffled)
        for e in shuffled:
            fold_val[cursor % args.num_folds].append(int(e))
            cursor += 1

    all_eps_sorted = sorted(ep_info.keys())
    all_eps_set = set(all_eps_sorted)

    folds_payload = []
    union_val: set[int] = set()
    for k in range(args.num_folds):
        val_eps = sorted(fold_val[k])
        val_set = set(val_eps)
        if union_val & val_set:
            raise AssertionError(f"Fold {k} overlaps with previous folds!")
        union_val |= val_set
        train_eps = sorted(all_eps_set - val_set)
        val_frames = sum(int(ep_info[e]["length"]) for e in val_eps)
        train_frames = sum(int(ep_info[e]["length"]) for e in train_eps)
        stratum_counts = {}
        for e in val_eps:
            s = str(ep_info[e]["stratum"])
            stratum_counts[s] = stratum_counts.get(s, 0) + 1
        folds_payload.append(
            {
                "fold": k,
                "num_train_episodes": len(train_eps),
                "num_val_episodes": len(val_eps),
                "train_frames": train_frames,
                "val_frames": val_frames,
                "val_strata": stratum_counts,
                "train_episodes": train_eps,
                "val_episodes": val_eps,
            }
        )

    if union_val != all_eps_set:
        raise AssertionError("Union of held-out folds does not match full episode set!")
    if sum(f["val_frames"] for f in folds_payload) != total_frames:
        raise AssertionError("Sum of held-out fold frames does not equal dataset total_frames!")

    payload = {
        "dataset_root": str(root),
        "total_episodes": len(all_eps_sorted),
        "total_frames": total_frames,
        "num_folds": args.num_folds,
        "demo_count": args.demo_count,
        "seed": args.seed,
        "strata_totals": {k: len(v) for k, v in strata.items() if v},
        "folds": folds_payload,
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"Saved {args.num_folds}-fold stratified splits to: {args.output_json}")
    print(f"Total episodes={len(all_eps_sorted)} | Total frames={total_frames} | Strata={payload['strata_totals']}")
    for f in folds_payload:
        print(
            f"  Fold {f['fold']}: train={f['num_train_episodes']} eps ({f['train_frames']} frames) | "
            f"held-out={f['num_val_episodes']} eps ({f['val_frames']} frames) | strata={f['val_strata']}"
        )


if __name__ == "__main__":
    main()
