#!/usr/bin/env python
"""Summarize RoboTwin 2.0 G0/G2/G3/G4 evaluation metrics and Oracle intervention cost.

Example:
    python scripts/robotwin_bench/summarize_robotwin_results.py \
        --g0-eval outputs/robotwin_metrics/eval_g0.jsonl \
        --g2-eval outputs/robotwin_metrics/eval_g2.jsonl \
        --g3-eval outputs/robotwin_metrics/eval_g3.jsonl \
        --g4-eval outputs/robotwin_metrics/eval_g4.jsonl \
        --g2-rollout outputs/robotwin_metrics/rollout_g2.jsonl \
        --g3-rollout outputs/robotwin_metrics/rollout_g3.jsonl \
        --rec-train-root datas/rt_cup_rec_segments
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _load_jsonl(path: Path | None) -> list[dict[str, Any]]:
    if path is None or not path.is_file():
        return []
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _eval_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"n": 0, "sr": 0.0, "mean_len_suc": 0.0, "mean_len_all": 0.0}
    n = len(rows)
    suc_rows = [r for r in rows if r.get("success")]
    sr = 100.0 * len(suc_rows) / n
    mean_len_suc = sum(r["episode_len"] for r in suc_rows) / len(suc_rows) if suc_rows else 0.0
    mean_len_all = sum(r["episode_len"] for r in rows) / n
    rec_attempts = sum(int(r.get("recovery_attempts", 0)) for r in rows)
    rec_suc = sum(int(r.get("recovery_successes", 0)) for r in rows)
    return {
        "n": n,
        "sr": sr,
        "mean_len_suc": mean_len_suc,
        "mean_len_all": mean_len_all,
        "rec_attempts": rec_attempts,
        "rec_suc": rec_suc,
    }


def _rollout_cost_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    n = len(rows)
    ep_with_oracle = sum(1 for r in rows if int(r.get("oracle_takeovers", 0)) > 0)
    total_takeovers = sum(int(r.get("oracle_takeovers", 0)) for r in rows)
    oracle_frames = sum(int(r.get("oracle_frames", 0)) for r in rows)
    total_frames = sum(int(r.get("total_frames", 0)) for r in rows)
    rec_frames = sum(int(r.get("recovery_frames", 0)) for r in rows)
    rec_attempts = sum(int(r.get("recovery_attempts", 0)) for r in rows)
    rec_suc = sum(int(r.get("recovery_successes", 0)) for r in rows)
    return {
        "n": n,
        "ep_oracle_rate": 100.0 * ep_with_oracle / n,
        "total_takeovers": total_takeovers,
        "oracle_frames": oracle_frames,
        "total_frames": total_frames,
        "oracle_frame_ratio": 100.0 * oracle_frames / max(total_frames, 1),
        "rec_frames": rec_frames,
        "rec_attempts": rec_attempts,
        "rec_suc": rec_suc,
    }


def _get_dataset_total_frames(root: Path | None) -> int:
    if root is None:
        return 0
    info_path = root / "meta" / "info.json"
    if not info_path.is_file():
        return 0
    info = json.loads(info_path.read_text(encoding="utf-8"))
    return int(info.get("total_frames", 0))


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize RoboTwin G0/G2/G3/G4 results")
    parser.add_argument("--g0-eval", type=Path, default=None)
    parser.add_argument("--g2-eval", type=Path, default=None)
    parser.add_argument("--g3-eval", type=Path, default=None)
    parser.add_argument("--g4-eval", type=Path, default=None)
    parser.add_argument("--g2-rollout", type=Path, default=None)
    parser.add_argument("--g3-rollout", type=Path, default=None)
    parser.add_argument("--rec-train-root", type=Path, default=None)
    args = parser.parse_args()

    print("## 1. Held-out Evaluation Summary (Claims 2, 3, 4)\n")
    print("| Group | Episodes | Success Rate (%) | Mean Success Steps | Mean All Steps | Recovery Suc / Att |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for label, path in [
        ("G0 (Base pi0.5)", args.g0_eval),
        ("G2 (Pure-Oracle RECAP)", args.g2_eval),
        ("G3 (Ours RECAP, single)", args.g3_eval),
        ("G4 (Ours RECAP + Recovery)", args.g4_eval),
    ]:
        s = _eval_summary(_load_jsonl(path))
        if s["n"] == 0:
            continue
        rec_str = f"{s['rec_suc']}/{s['rec_attempts']}" if s["rec_attempts"] > 0 else "-"
        print(
            f"| {label} | {s['n']} | **{s['sr']:.2f}%** | {s['mean_len_suc']:.1f} | {s['mean_len_all']:.1f} | {rec_str} |"
        )

    g2_cost = _rollout_cost_summary(_load_jsonl(args.g2_rollout))
    g3_cost = _rollout_cost_summary(_load_jsonl(args.g3_rollout))
    rec_train_frames = _get_dataset_total_frames(args.rec_train_root)

    if g2_cost or g3_cost:
        print("\n## 2. Rollout Oracle Intervention Cost (Claim 1)\n")
        print("| Rollout Group | Episodes | Ep w/ Oracle (%) | Total Oracle Takeovers | Oracle Frames / Total (%) | Recovery Suc / Att |")
        print("| :--- | :---: | :---: | :---: | :---: | :---: |")
        for label, c in [("G2 (Pure Oracle)", g2_cost), ("G3 (Ours + Fallback)", g3_cost)]:
            if not c:
                continue
            rec_str = f"{c['rec_suc']}/{c['rec_attempts']}" if c["rec_attempts"] > 0 else "-"
            print(
                f"| {label} | {c['n']} | {c['ep_oracle_rate']:.1f}% | {c['total_takeovers']} | "
                f"{c['oracle_frames']}/{c['total_frames']} ({c['oracle_frame_ratio']:.2f}%) | {rec_str} |"
            )

        if g2_cost and g3_cost:
            frame_red = 100.0 * (1.0 - g3_cost["oracle_frames"] / max(g2_cost["oracle_frames"], 1))
            takeover_red = 100.0 * (1.0 - g3_cost["total_takeovers"] / max(g2_cost["total_takeovers"], 1))
            print(f"\n- **Rollout Oracle Takeover Reduction (G3 vs G2)**: **{takeover_red:.1f}%**")
            print(f"- **Rollout Oracle Frame Reduction (G3 vs G2)**: **{frame_red:.1f}%**")
            if rec_train_frames > 0:
                g3_total_expert = rec_train_frames + g3_cost["oracle_frames"]
                total_red = 100.0 * (1.0 - g3_total_expert / max(g2_cost["oracle_frames"], 1))
                print(
                    f"- **Amortized Total Expert Frames (F_rec_train={rec_train_frames} + G3_oracle={g3_cost['oracle_frames']} = {g3_total_expert}) "
                    f"vs G2_oracle ({g2_cost['oracle_frames']})**: **{total_red:.1f}%**"
                )


if __name__ == "__main__":
    main()
