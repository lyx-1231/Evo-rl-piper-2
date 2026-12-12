#!/usr/bin/env python3
"""Unified 70-clip online anomaly detection ablation evaluator for the kettle task.

Supports the 3 approved ablation configurations on the exact same 70-clip clean benchmark
(`29 normal_success + 11 process_stall + 30 placement_misaligned`):
  1. `--mode=vlac_only`       : VLAC progress/stall monitoring only (`vlac.placement.enable=False`).
  2. `--mode=fixed_time_sam2` : Fixed-time Grounded SAM 2 verification without VLAC dynamic gating.
  3. `--mode=vlac_sam2`       : Full two-stage cascaded VLAC + Grounded SAM 2 detector.

Also supports `--mode=compare` to merge the 3 finished group summaries into a publication-ready
three-line comparison table (Markdown + JSON).
"""

import csv
import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np

from lerobot.configs import parser
from lerobot.scripts.placement_verifier import PlacementVerifier
from lerobot.scripts.vlac_intervention_detector import (
    VLACInterventionConfig,
    VLACInterventionDetector,
)

LOGGER = logging.getLogger("kettle-det-ablation")

VALID_GT_CLASSES = ("normal_success", "process_stall", "placement_misaligned")


@dataclass
class KettleDetAblationConfig:
    mode: str = "vlac_sam2"  # vlac_only | fixed_time_sam2 | vlac_sam2 | compare
    manifest_csv: str = "outputs/kettle_det_ablation/proposed_gt_labels.csv"
    output_root: str = "outputs/kettle_det_ablation/runs"
    run_name: str = ""  # Defaults to `mode`
    task: str = "Put the kettle in the center of the green plate."
    realtime_speed: float = 1.0
    flush_timeout_s: float = 5.0
    fixed_trigger_s: float = 13.5  # +3.0s grace = 16.5s (median normal completion duration)
    recovery_completion_confirm_s: float = 2.0
    resume: bool = True
    overwrite: bool = False
    dry_run: bool = False
    max_clips: int = 0  # 0 = all 70 clips
    log_level: str = "INFO"
    vlac: VLACInterventionConfig = field(default_factory=VLACInterventionConfig)

    def __post_init__(self) -> None:
        if self.mode not in {"vlac_only", "fixed_time_sam2", "vlac_sam2", "compare"}:
            raise ValueError("mode must be one of: vlac_only, fixed_time_sam2, vlac_sam2, compare")
        if self.realtime_speed <= 0:
            raise ValueError("realtime_speed must be positive")
        if self.flush_timeout_s < 0:
            raise ValueError("flush_timeout_s must be non-negative")
        if self.fixed_trigger_s < 0:
            raise ValueError("fixed_trigger_s must be non-negative")
        if not self.run_name.strip():
            self.run_name = self.mode


def load_clean_70_manifest(csv_path: Path, max_clips: int = 0) -> list[dict[str, Any]]:
    if not csv_path.is_file():
        raise FileNotFoundError(f"Manifest CSV not found: {csv_path}")
    rows = list(csv.DictReader(csv_path.open("r", encoding="utf-8")))
    selected = [r for r in rows if r.get("proposed_gt") in VALID_GT_CLASSES]
    for r in selected:
        p = Path(r["clip_path"])
        if not p.is_file():
            raise FileNotFoundError(f"Missing video clip for {r['clip_id']}: {p}")
    if max_clips > 0:
        selected = selected[:max_clips]
    return selected


def iter_head_frames(video_path: Path, *, realtime_speed: float) -> Iterator[tuple[float, np.ndarray]]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if fps <= 0:
            raise ValueError(f"Invalid FPS in video: {video_path}")
        start = time.monotonic()
        index = 0
        while True:
            target_wall_s = index / fps / realtime_speed
            remaining = target_wall_s - (time.monotonic() - start)
            if remaining > 0:
                time.sleep(remaining)
            ok, frame = capture.read()
            if not ok:
                return
            yield index / fps, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            index += 1
    finally:
        capture.release()


def configure_logging(run_dir: Path, level: str) -> None:
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    stream = logging.StreamHandler()
    stream.setFormatter(formatter)
    file_handler = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        handlers=[stream, file_handler],
        force=True,
    )


def is_actionable_event(ev: dict[str, Any]) -> bool:
    """Exclude warning-only tracking loss; count stalled / placement_misaligned / regression."""
    return str(ev.get("kind", "")).lower() != "placement_tracking_lost"


def replay_one_clip_vlac_detector(
    detector: VLACInterventionDetector,
    video_path: Path,
    *,
    realtime_speed: float,
    flush_timeout_s: float,
    event_stream: Any,
    clip_id: str,
) -> dict[str, Any]:
    detector.begin_episode()
    detector.begin_recovery_segment()
    all_events: list[dict[str, Any]] = []
    last_video_time_s = 0.0
    last_status_key: tuple[Any, ...] | None = None

    try:
        for video_time_s, frame in iter_head_frames(video_path, realtime_speed=realtime_speed):
            last_video_time_s = video_time_s
            detector.update({"head": frame}, policy_active=True)
            for ev in detector.drain_intervention_events():
                rec = {
                    "clip_id": clip_id,
                    "event": "intervention",
                    "video_time_s": round(video_time_s, 3),
                    **ev,
                }
                all_events.append(rec)
                event_stream.write(json.dumps(rec, ensure_ascii=False) + "\n")
                event_stream.flush()

            status = detector.get_runtime_status()
            s_key = (
                status.get("value_state"),
                status.get("placement_state"),
                status.get("completion", {}).get("confirmed"),
            )
            if s_key != last_status_key:
                last_status_key = s_key
                event_stream.write(
                    json.dumps(
                        {
                            "clip_id": clip_id,
                            "event": "status",
                            "video_time_s": round(video_time_s, 3),
                            **status,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                event_stream.flush()

        deadline = time.monotonic() + flush_timeout_s
        while time.monotonic() < deadline:
            detector.poll_pending()
            for ev in detector.drain_intervention_events():
                rec = {
                    "clip_id": clip_id,
                    "event": "intervention",
                    "video_time_s": round(last_video_time_s, 3),
                    **ev,
                }
                all_events.append(rec)
                event_stream.write(json.dumps(rec, ensure_ascii=False) + "\n")
                event_stream.flush()
            time.sleep(0.05)

        final_status = detector.get_runtime_status()
    finally:
        detector.end_episode()

    actionable = [e for e in all_events if is_actionable_event(e)]
    tracking_lost = [e for e in all_events if not is_actionable_event(e)]
    first = actionable[0] if actionable else None
    return {
        "duration_replayed_s": round(last_video_time_s, 3),
        "pred_intervene": bool(actionable),
        "first_alert_time_s": first["video_time_s"] if first else None,
        "first_alert_source": first.get("source") if first else None,
        "first_alert_kind": first.get("kind") if first else None,
        "actionable_event_count": len(actionable),
        "tracking_lost_count": len(tracking_lost),
        "final_value_state": final_status.get("value_state"),
        "final_placement_state": final_status.get("placement_state"),
        "task_completed_confirmed": bool(final_status.get("completion", {}).get("confirmed")),
        "events": all_events,
    }


def replay_one_clip_fixed_time_sam2(
    verifier: PlacementVerifier,
    generation: int,
    video_path: Path,
    *,
    fixed_trigger_s: float,
    realtime_speed: float,
    flush_timeout_s: float,
    event_stream: Any,
    clip_id: str,
) -> dict[str, Any]:
    verifier.reset(generation, preserve_target=False)
    all_events: list[dict[str, Any]] = []
    last_video_time_s = 0.0
    fail_latched = False
    lost_latched = False
    last_state = verifier.monitor.state

    def check_state_transitions(v_time_s: float) -> None:
        nonlocal fail_latched, lost_latched, last_state
        state = verifier.monitor.state
        if state != last_state:
            last_state = state
            event_stream.write(
                json.dumps(
                    {
                        "clip_id": clip_id,
                        "event": "status",
                        "video_time_s": round(v_time_s, 3),
                        "placement_state": state,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            event_stream.flush()
        if state == "fail":
            if not fail_latched:
                fail_latched = True
                rec = {
                    "clip_id": clip_id,
                    "event": "intervention",
                    "video_time_s": round(v_time_s, 3),
                    "source": "sam2",
                    "kind": "placement_misaligned",
                    "reason": verifier.get_failure_reason("placement_misaligned"),
                }
                all_events.append(rec)
                event_stream.write(json.dumps(rec, ensure_ascii=False) + "\n")
                event_stream.flush()
        else:
            fail_latched = False

        if state == "tracking_lost":
            if not lost_latched:
                lost_latched = True
                rec = {
                    "clip_id": clip_id,
                    "event": "intervention",
                    "video_time_s": round(v_time_s, 3),
                    "source": "sam2",
                    "kind": "placement_tracking_lost",
                    "reason": verifier.get_failure_reason("placement_tracking_lost"),
                }
                all_events.append(rec)
                event_stream.write(json.dumps(rec, ensure_ascii=False) + "\n")
                event_stream.flush()
        elif state != "reacquiring":
            lost_latched = False

    try:
        for video_time_s, frame in iter_head_frames(video_path, realtime_speed=realtime_speed):
            last_video_time_s = video_time_s
            now = time.monotonic()
            if video_time_s >= fixed_trigger_s and verifier.monitor.triggered_at is None:
                verifier.trigger(now)
            verifier.update(frame, now)
            check_state_transitions(video_time_s)

        # If clip ended slightly before fixed_trigger_s, do not trigger failure artificially;
        # flush any in-flight verification jobs if already triggered.
        deadline = time.monotonic() + flush_timeout_s
        while time.monotonic() < deadline:
            verifier.poll_results(time.monotonic())
            check_state_transitions(last_video_time_s)
            time.sleep(0.05)

        final_p_state = verifier.monitor.state
    finally:
        verifier.reset(generation + 100000, preserve_target=False)

    actionable = [e for e in all_events if is_actionable_event(e)]
    tracking_lost = [e for e in all_events if not is_actionable_event(e)]
    first = actionable[0] if actionable else None
    return {
        "duration_replayed_s": round(last_video_time_s, 3),
        "pred_intervene": bool(actionable),
        "first_alert_time_s": first["video_time_s"] if first else None,
        "first_alert_source": first.get("source") if first else None,
        "first_alert_kind": first.get("kind") if first else None,
        "actionable_event_count": len(actionable),
        "tracking_lost_count": len(tracking_lost),
        "final_value_state": "disabled",
        "final_placement_state": final_p_state,
        "task_completed_confirmed": final_p_state == "success",
        "events": all_events,
    }


def compute_five_metrics(records: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    stall_recs = [r for r in records if r["proposed_gt"] == "process_stall"]
    align_recs = [r for r in records if r["proposed_gt"] == "placement_misaligned"]
    succ_recs = [r for r in records if r["proposed_gt"] == "normal_success"]

    tp_stall = sum(1 for r in stall_recs if r["pred_intervene"])
    fn_stall = len(stall_recs) - tp_stall

    tp_align = sum(1 for r in align_recs if r["pred_intervene"])
    fn_align = len(align_recs) - tp_align

    fp_succ = sum(1 for r in succ_recs if r["pred_intervene"])
    tn_succ = len(succ_recs) - fp_succ

    tp = tp_stall + tp_align
    fn = fn_stall + fn_align
    fp = fp_succ
    tn = tn_succ
    total = tp + fn + fp + tn

    recall_stall = (tp_stall / len(stall_recs) * 100.0) if stall_recs else 0.0
    recall_align = (tp_align / len(align_recs) * 100.0) if align_recs else 0.0
    fpr = (fp_succ / len(succ_recs) * 100.0) if succ_recs else 0.0
    precision = (tp / (tp + fp) * 100.0) if (tp + fp) > 0 else 0.0
    acc = ((tp + tn) / total * 100.0) if total > 0 else 0.0
    f1 = (2 * tp / (2 * tp + fp + fn) * 100.0) if (2 * tp + fp + fn) > 0 else 0.0

    pos_alert_times = [
        float(r["first_alert_time_s"])
        for r in (stall_recs + align_recs)
        if r["pred_intervene"] and r["first_alert_time_s"] is not None
    ]
    stall_alert_times = [
        float(r["first_alert_time_s"])
        for r in stall_recs
        if r["pred_intervene"] and r["first_alert_time_s"] is not None
    ]
    align_alert_times = [
        float(r["first_alert_time_s"])
        for r in align_recs
        if r["pred_intervene"] and r["first_alert_time_s"] is not None
    ]

    return {
        "mode": mode,
        "total_clips": total,
        "counts": {
            "N_normal_success": len(succ_recs),
            "N_process_stall": len(stall_recs),
            "N_placement_misaligned": len(align_recs),
            "TP_stall": tp_stall,
            "FN_stall": fn_stall,
            "TP_align": tp_align,
            "FN_align": fn_align,
            "FP_normal": fp_succ,
            "TN_normal": tn_succ,
            "TP_total": tp,
            "FN_total": fn,
            "FP_total": fp,
            "TN_total": tn,
            "tracking_lost_episodes": sum(1 for r in records if r.get("tracking_lost_count", 0) > 0),
        },
        "metrics": {
            "1_recall_stall_pct": round(recall_stall, 2),
            "2_recall_align_pct": round(recall_align, 2),
            "3_fpr_normal_pct": round(fpr, 2),
            "4_precision_pct": round(precision, 2),
            "4_accuracy_pct": round(acc, 2),
            "4_f1_pct": round(f1, 2),
            "5_mean_alert_time_s": round(float(np.mean(pos_alert_times)), 2) if pos_alert_times else None,
            "5_mean_alert_time_stall_s": round(float(np.mean(stall_alert_times)), 2) if stall_alert_times else None,
            "5_mean_alert_time_align_s": round(float(np.mean(align_alert_times)), 2) if align_alert_times else None,
        },
    }


def format_single_run_report(summary: dict[str, Any]) -> str:
    c = summary["counts"]
    m = summary["metrics"]
    t_all = f"{m['5_mean_alert_time_s']:.2f}s" if m["5_mean_alert_time_s"] is not None else "N/A"
    t_st = f"{m['5_mean_alert_time_stall_s']:.2f}s" if m["5_mean_alert_time_stall_s"] is not None else "N/A"
    t_al = f"{m['5_mean_alert_time_align_s']:.2f}s" if m["5_mean_alert_time_align_s"] is not None else "N/A"
    lines = [
        f"======================================================================",
        f"  在线异常检测消融评测结果 | 配置组: {summary['mode']} (共 {summary['total_clips']} 段)",
        f"======================================================================",
        f"  1. 过程停滞检出率 (Recall_stall ↑) : {m['1_recall_stall_pct']:6.2f}%  ({c['TP_stall']}/{c['N_process_stall']})",
        f"  2. 终态偏移检出率 (Recall_align ↑) : {m['2_recall_align_pct']:6.2f}%  ({c['TP_align']}/{c['N_placement_misaligned']})",
        f"  3. 正常样本误报率 (FPR ↓)          : {m['3_fpr_normal_pct']:6.2f}%  ({c['FP_normal']}/{c['N_normal_success']})",
        f"  4. 总体精确率 / 准确率 / F1 (↑)    : Prec={m['4_precision_pct']:.2f}% | Acc={m['4_accuracy_pct']:.2f}% | F1={m['4_f1_pct']:.2f}%",
        f"  5. 平均告警触发时刻 (t_alert)      : 总体={t_all} (停滞类={t_st}, 偏移类={t_al})",
        f"  [附] 发生过 SAM2 定位丢失告警的轨迹数 : {c['tracking_lost_episodes']}",
        f"======================================================================",
    ]
    return "\n".join(lines)


def run_compare_table(output_root: Path) -> None:
    label_map = [
        ("vlac_only", "仅 VLAC 进度停滞监测 (`VLAC Only`)"),
        ("fixed_time_sam2", "定时 SAM2 几何核验 (`Fixed-Time SAM2`)"),
        ("vlac_sam2", "**本文双层协同检测 (`VLAC + SAM2`)**"),
    ]
    rows_md = [
        "| 检测方法配置 | 过程停滞检出率 $\\text{Recall}_{\\text{stall}}$ / % ($\\uparrow$) | 终态偏移检出率 $\\text{Recall}_{\\text{align}}$ / % ($\\uparrow$) | 正常样本误报率 $\\text{FPR}$ / % ($\\downarrow$) | 总体精确率 / 准确率 / $F_1$ / % ($\\uparrow$) | 平均告警时刻 $\\bar{t}_{\\text{alert}}$ / s |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    collected: dict[str, Any] = {}
    for key, display_name in label_map:
        sum_path = output_root / key / "metrics_summary.json"
        if not sum_path.is_file():
            print(f"[提示] 尚未找到 {sum_path}，跳过 {key}。")
            continue
        s = json.loads(sum_path.read_text(encoding="utf-8"))
        collected[key] = s
        c = s["counts"]
        m = s["metrics"]
        t_all = f"{m['5_mean_alert_time_s']:.2f}" if m["5_mean_alert_time_s"] is not None else "-"
        rows_md.append(
            f"| {display_name} | {m['1_recall_stall_pct']:.2f} ({c['TP_stall']}/{c['N_process_stall']}) | "
            f"{m['2_recall_align_pct']:.2f} ({c['TP_align']}/{c['N_placement_misaligned']}) | "
            f"{m['3_fpr_normal_pct']:.2f} ({c['FP_normal']}/{c['N_normal_success']}) | "
            f"{m['4_precision_pct']:.2f} / {m['4_accuracy_pct']:.2f} / {m['4_f1_pct']:.2f} | {t_all} |"
        )

    table_str = "\n".join(rows_md)
    out_md = output_root / "comparison_three_line_table.md"
    out_json = output_root / "comparison_all_groups.json"
    output_root.mkdir(parents=True, exist_ok=True)
    out_md.write_text(table_str + "\n", encoding="utf-8")
    out_json.write_text(json.dumps(collected, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n" + table_str + f"\n\n汇总表已保存至: {out_md}")


@parser.wrap()
def main(cfg: KettleDetAblationConfig) -> None:
    output_root = Path(cfg.output_root).expanduser()
    if cfg.mode == "compare":
        run_compare_table(output_root)
        return

    manifest = load_clean_70_manifest(Path(cfg.manifest_csv).expanduser(), max_clips=cfg.max_clips)
    run_dir = output_root / cfg.run_name
    if cfg.overwrite and run_dir.exists():
        for f in ("per_clip_results.jsonl", "events.jsonl", "metrics_summary.json", "metrics_report.md"):
            p = run_dir / f
            if p.exists():
                p.unlink()
    run_dir.mkdir(parents=True, exist_ok=True)
    configure_logging(run_dir, cfg.log_level)

    task = (cfg.vlac.task or cfg.task).strip()
    if cfg.mode == "vlac_only":
        cfg.vlac.enable = True
        cfg.vlac.placement.enable = False
    elif cfg.mode == "vlac_sam2":
        cfg.vlac.enable = True
        cfg.vlac.placement.enable = True
    elif cfg.mode == "fixed_time_sam2":
        cfg.vlac.enable = False
        cfg.vlac.placement.enable = True

    (run_dir / "run_config.json").write_text(
        json.dumps(asdict(cfg), ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )

    counts_by_gt = {
        gt: sum(1 for r in manifest if r["proposed_gt"] == gt) for gt in VALID_GT_CLASSES
    }
    LOGGER.info(
        "Loaded %d clean clips: %s | mode=%s | placement.enable=%s | metric=%s (ratio=%.3f, px=%.1f)",
        len(manifest),
        counts_by_gt,
        cfg.mode,
        cfg.vlac.placement.enable,
        cfg.vlac.placement.distance_metric,
        cfg.vlac.placement.center_distance_ratio_threshold,
        cfg.vlac.placement.center_distance_threshold_px,
    )

    if cfg.dry_run:
        print(f"[DRY RUN OK] mode={cfg.mode}, clips={len(manifest)}, breakdown={counts_by_gt}")
        return

    results_jsonl = run_dir / "per_clip_results.jsonl"
    completed_by_id: dict[str, dict[str, Any]] = {}
    if cfg.resume and results_jsonl.is_file():
        for line in results_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                completed_by_id[obj["clip_id"]] = obj
        if completed_by_id:
            LOGGER.info("Resuming: %d/%d clips already completed in %s", len(completed_by_id), len(manifest), results_jsonl)

    detector: VLACInterventionDetector | None = None
    verifier: PlacementVerifier | None = None
    try:
        if cfg.mode in {"vlac_only", "vlac_sam2"}:
            detector = VLACInterventionDetector(
                cfg.vlac,
                task=task,
                recovery_completion_confirm_s=cfg.recovery_completion_confirm_s,
            )
            detector.start()
        else:
            verifier = PlacementVerifier(cfg.vlac.placement, cfg.vlac.vlac_root)
            verifier.start()

        with (
            results_jsonl.open("a", encoding="utf-8") as res_stream,
            (run_dir / "events.jsonl").open("a", encoding="utf-8") as event_stream,
        ):
            for idx, item in enumerate(manifest, start=1):
                clip_id = item["clip_id"]
                if clip_id in completed_by_id:
                    continue
                video_path = Path(item["clip_path"])
                LOGGER.info(
                    "[%02d/%02d] Replaying %s (GT=%s, dur=%ss) ...",
                    idx,
                    len(manifest),
                    clip_id,
                    item["proposed_gt"],
                    item["duration_s"],
                )
                if detector is not None:
                    out = replay_one_clip_vlac_detector(
                        detector,
                        video_path,
                        realtime_speed=cfg.realtime_speed,
                        flush_timeout_s=cfg.flush_timeout_s,
                        event_stream=event_stream,
                        clip_id=clip_id,
                    )
                else:
                    assert verifier is not None
                    out = replay_one_clip_fixed_time_sam2(
                        verifier,
                        generation=idx,
                        video_path=video_path,
                        fixed_trigger_s=cfg.fixed_trigger_s,
                        realtime_speed=cfg.realtime_speed,
                        flush_timeout_s=cfg.flush_timeout_s,
                        event_stream=event_stream,
                        clip_id=clip_id,
                    )

                record = {
                    "clip_id": clip_id,
                    "dataset_tag": item["dataset_tag"],
                    "episode_index": int(item["episode_index"]),
                    "proposed_gt": item["proposed_gt"],
                    "duration_s": float(item["duration_s"]),
                    "clip_path": item["clip_path"],
                    **out,
                }
                completed_by_id[clip_id] = record
                res_stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                res_stream.flush()
                LOGGER.info(
                    "  -> pred_intervene=%s | alert_t=%s | src=%s | kind=%s | val_state=%s | place_state=%s",
                    record["pred_intervene"],
                    record["first_alert_time_s"],
                    record["first_alert_source"],
                    record["first_alert_kind"],
                    record["final_value_state"],
                    record["final_placement_state"],
                )
    finally:
        if detector is not None:
            detector.close()
        if verifier is not None:
            verifier.close()

    ordered_records = [completed_by_id[r["clip_id"]] for r in manifest if r["clip_id"] in completed_by_id]
    summary = compute_five_metrics(ordered_records, mode=cfg.mode)
    report_text = format_single_run_report(summary)
    (run_dir / "metrics_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (run_dir / "metrics_report.md").write_text(report_text + "\n", encoding="utf-8")
    print("\n" + report_text + f"\n结果文件已保存至: {run_dir}\n")


if __name__ == "__main__":
    main()
