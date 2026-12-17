#!/usr/bin/env python3
"""Offline quantitative evaluator for Qwen Pre-Diagnosis Routing & Post-Execution Verification.

Directly calls `GraspDiagnosisVLM.diagnose` and `GraspDiagnosisVLM.verify_placement` from
`src/lerobot/scripts/grasp_recovery.py` (100% identical prompts & parsing logic as live rollouts)
over the exported benchmark manifests in `outputs/kettle_vlm_gate_eval/`.
"""

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from lerobot.scripts.grasp_recovery import (
    GraspDiagnosisVLM,
    GraspRecoveryConfig,
    infer_candidate_objects,
)


def load_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def binary_metrics(tp: int, fn: int, fp: int, tn: int) -> dict[str, float]:
    total = tp + fn + fp + tn
    recall = tp / max(1, tp + fn) * 100.0
    spec = tn / max(1, tn + fp) * 100.0
    prec = tp / max(1, tp + fp) * 100.0
    acc = (tp + tn) / max(1, total) * 100.0
    f1 = (2 * tp) / max(1, 2 * tp + fp + fn) * 100.0
    return {
        "TP": tp,
        "FN": fn,
        "FP": fp,
        "TN": tn,
        "total": total,
        "recall_pct": round(recall, 2),
        "specificity_pct": round(spec, 2),
        "precision_pct": round(prec, 2),
        "accuracy_pct": round(acc, 2),
        "f1_pct": round(f1, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--eval-dir",
        type=Path,
        default=Path("outputs/kettle_vlm_gate_eval"),
    )
    parser.add_argument(
        "--task",
        default="Put the kettle in the center of the green plate.",
    )
    parser.add_argument("--vlm-provider", choices=("qwen", "deepseek"), default="qwen")
    parser.add_argument("--vlm-service-url", default="http://127.0.0.1:8765/predict")
    parser.add_argument("--vlm-model", default="deepseek-chat")
    parser.add_argument("--vlm-timeout-s", type=float, default=120.0)
    parser.add_argument(
        "--exclude-ids",
        default="",
        help="Comma-separated sample_id or pair_id values to exclude after visual GT review.",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    excluded = {s.strip() for s in args.exclude_ids.split(",") if s.strip()}
    pre_csv = args.eval_dir / "pre_diagnose_manifest.csv"
    post_csv = args.eval_dir / "post_verify_manifest.csv"

    pre_rows = [
        r for r in csv.DictReader(pre_csv.open("r", encoding="utf-8")) if r["sample_id"] not in excluded
    ]
    post_rows = [
        r for r in csv.DictReader(post_csv.open("r", encoding="utf-8")) if r["pair_id"] not in excluded
    ]

    for r in pre_rows:
        if not Path(r["image_path"]).is_file():
            raise FileNotFoundError(r["image_path"])
    for r in post_rows:
        if not Path(r["before_path"]).is_file() or not Path(r["after_path"]).is_file():
            raise FileNotFoundError(f"{r['before_path']} / {r['after_path']}")

    n_pre_pos = sum(1 for r in pre_rows if r["gt_decision"] == "GRASP_RECOVERY")
    n_pre_neg = len(pre_rows) - n_pre_pos
    n_post_pos = sum(1 for r in post_rows if r["gt_completed"].lower() == "true")
    n_post_neg = len(post_rows) - n_post_pos

    if args.dry_run:
        print(
            f"[DRY RUN OK] Pre-Diagnose: {len(pre_rows)} ({n_pre_pos} pos / {n_pre_neg} neg) | "
            f"Post-Verify: {len(post_rows)} ({n_post_pos} pos / {n_post_neg} neg)"
        )
        return

    gr_cfg = GraspRecoveryConfig(
        vlm_provider=args.vlm_provider,
        vlm_service_url=args.vlm_service_url,
        vlm_model=args.vlm_model,
        vlm_timeout_s=args.vlm_timeout_s,
    )
    vlm = GraspDiagnosisVLM(gr_cfg, task=args.task)
    cand_objs = infer_candidate_objects(args.task)
    target_obj = cand_objs[0]

    out_dir = args.eval_dir / f"results_{args.vlm_provider}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Evaluate Pre-Diagnosis Routing
    pre_results: list[dict[str, Any]] = []
    tp1 = fn1 = fp1 = tn1 = 0
    subcat_stats: dict[str, list[bool]] = {}

    print(f"\n=== [1/2] Evaluating Pre-Diagnosis Routing ({len(pre_rows)} images) ===")
    for idx, row in enumerate(pre_rows, start=1):
        img = load_rgb(Path(row["image_path"]))
        t0 = time.monotonic()
        pred = vlm.diagnose(img, cand_objs, mode="place_reset")
        dt_s = round(time.monotonic() - t0, 3)

        gt_pos = row["gt_decision"] == "GRASP_RECOVERY"
        pred_pos = pred["decision"] == "GRASP_RECOVERY"
        correct = gt_pos == pred_pos
        subcat_stats.setdefault(row["subcategory"], []).append(correct)

        if gt_pos and pred_pos:
            tp1 += 1
        elif gt_pos and not pred_pos:
            fn1 += 1
        elif (not gt_pos) and pred_pos:
            fp1 += 1
        else:
            tn1 += 1

        rec = {**row, "pred": pred, "correct": correct, "latency_s": dt_s}
        pre_results.append(rec)
        print(
            f"  [{idx:02d}/{len(pre_rows)}] {row['sample_id']:34s} | GT={row['gt_decision']:16s} | "
            f"Pred={pred['decision']:16s} | ok={str(correct):5s} ({dt_s:.2f}s)"
        )

    # 2. Evaluate Post-Execution Verification
    post_results: list[dict[str, Any]] = []
    tp2 = fn2 = fp2 = tn2 = 0
    post_subcat_stats: dict[str, list[bool]] = {}

    print(f"\n=== [2/2] Evaluating Post-Execution Verification ({len(post_rows)} pairs) ===")
    for idx, row in enumerate(post_rows, start=1):
        bef = load_rgb(Path(row["before_path"]))
        aft = load_rgb(Path(row["after_path"]))
        t0 = time.monotonic()
        pred = vlm.verify_placement(aft, target_object=target_obj, before_image_rgb=bef)
        dt_s = round(time.monotonic() - t0, 3)

        gt_pos = row["gt_completed"].lower() == "true"
        pred_pos = bool(pred["completed"])
        correct = gt_pos == pred_pos
        post_subcat_stats.setdefault(row["subcategory"], []).append(correct)

        if gt_pos and pred_pos:
            tp2 += 1
        elif gt_pos and not pred_pos:
            fn2 += 1
        elif (not gt_pos) and pred_pos:
            fp2 += 1
        else:
            tn2 += 1

        rec = {**row, "pred": pred, "correct": correct, "latency_s": dt_s}
        post_results.append(rec)
        print(
            f"  [{idx:02d}/{len(post_rows)}] {row['pair_id']:34s} | GT={str(gt_pos):5s} | "
            f"Pred={str(pred_pos):5s} | ok={str(correct):5s} ({dt_s:.2f}s)"
        )

    m_pre = binary_metrics(tp1, fn1, fp1, tn1)
    m_post = binary_metrics(tp2, fn2, fp2, tn2)

    summary = {
        "provider": args.vlm_provider,
        "pre_diagnose": {
            "metrics": m_pre,
            "mean_latency_s": round(float(np.mean([r["latency_s"] for r in pre_results])), 3),
            "subcategory_accuracy": {
                k: f"{sum(v)}/{len(v)} ({sum(v)/len(v)*100:.2f}%)" for k, v in subcat_stats.items()
            },
        },
        "post_verify": {
            "metrics": m_post,
            "mean_latency_s": round(float(np.mean([r["latency_s"] for r in post_results])), 3),
            "subcategory_accuracy": {
                k: f"{sum(v)}/{len(v)} ({sum(v)/len(v)*100:.2f}%)" for k, v in post_subcat_stats.items()
            },
        },
    }

    (out_dir / "pre_diagnose_details.json").write_text(
        json.dumps(pre_results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "post_verify_details.json").write_text(
        json.dumps(post_results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "vlm_gate_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    md_table = "\n".join(
        [
            "| VLM 门控阶段 | 测试样本数（正 / 负） | 召回率 $\\text{Recall}$ / % ($\\uparrow$) | 拒识特异度 $\\text{Spec}$ / % ($\\uparrow$) | 精确率 $\\text{Prec}$ / % ($\\uparrow$) | 总体准确率 $\\text{Acc}$ / % ($\\uparrow$) | 平均耗时 / s |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            f"| **前置故障路由 (`diagnose`)** | {m_pre['total']} ({n_pre_pos} / {n_pre_neg}) | {m_pre['recall_pct']:.2f} ({m_pre['TP']}/{n_pre_pos}) | {m_pre['specificity_pct']:.2f} ({m_pre['TN']}/{n_pre_neg}) | {m_pre['precision_pct']:.2f} | {m_pre['accuracy_pct']:.2f} | {summary['pre_diagnose']['mean_latency_s']:.2f} |",
            f"| **后验完成核验 (`verify_placement`)** | {m_post['total']} ({n_post_pos} / {n_post_neg}) | {m_post['recall_pct']:.2f} ({m_post['TP']}/{n_post_pos}) | {m_post['specificity_pct']:.2f} ({m_post['TN']}/{n_post_neg}) | {m_post['precision_pct']:.2f} | {m_post['accuracy_pct']:.2f} | {summary['post_verify']['mean_latency_s']:.2f} |",
        ]
    )
    (out_dir / "vlm_gate_table.md").write_text(md_table + "\n", encoding="utf-8")
    print("\n--- Pre-Diagnose Subcategory Accuracy ---")
    for k, v in summary["pre_diagnose"]["subcategory_accuracy"].items():
        print(f"  {k:28s}: {v}")
    print("\n" + md_table + f"\n\n结果已保存至: {out_dir}\n")


if __name__ == "__main__":
    main()
