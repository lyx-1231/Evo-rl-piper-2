#!/usr/bin/env python3
"""Read-only extraction of Section 2 exact statistics and curve data for paper figures.

Reads existing parquet and JSONL evaluation logs without modifying any dataset files,
and outputs `outputs/paper_sec2_plot_data.json` for table verification and figure plotting.
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent


def load_parquet_dir(ds_root: Path) -> dict[str, np.ndarray]:
    files = sorted((ds_root / "data").glob("**/*.parquet"))
    tables = [pq.read_table(f) for f in files]
    import pyarrow as pa

    full = pa.concat_tables(tables)
    out: dict[str, np.ndarray] = {}
    for col in full.column_names:
        if "image" in col:
            continue
        try:
            arr = full[col].to_numpy(zero_copy_only=False)
            out[col] = arr
        except Exception:
            pass
    return out


def load_parquet_from_zip(zip_path: Path) -> dict[str, np.ndarray]:
    import pyarrow as pa

    tables = []
    with zipfile.ZipFile(zip_path) as z:
        pnames = sorted([n for n in z.namelist() if "/data/" in n and n.endswith(".parquet")])
        for n in pnames:
            tables.append(pq.read_table(io.BytesIO(z.read(n))))
    full = pa.concat_tables(tables)
    out: dict[str, np.ndarray] = {}
    for col in full.column_names:
        if "image" in col:
            continue
        try:
            out[col] = full[col].to_numpy(zero_copy_only=False)
        except Exception:
            pass
    return out


def load_episodes_meta(ds_root: Path) -> list[dict[str, Any]]:
    ep_files = sorted((ds_root / "meta" / "episodes").glob("**/*.parquet"))
    if ep_files:
        import pyarrow as pa

        t = pa.concat_tables([pq.read_table(f) for f in ep_files])
        return t.to_pylist()
    jsonl_p = ds_root / "meta" / "episodes.jsonl"
    if jsonl_p.exists():
        return [json.loads(line) for line in open(jsonl_p)]
    return []


def is_succ_val(v: Any) -> bool:
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, float, np.number)):
        return float(v) > 0.5
    return str(v).strip().lower() in ("true", "1", "success", "yes")


def load_ep_success_map(ds_root: Path, demo_count: int = 0) -> dict[int, bool]:
    metas = load_episodes_meta(ds_root)
    out: dict[int, bool] = {}
    for m in metas:
        e = int(m["episode_index"])
        if "episode_success" in m and m["episode_success"] is not None:
            out[e] = is_succ_val(m["episode_success"])
        else:
            out[e] = e < demo_count
    return out


def compute_indicator_stats(
    ep_idx: np.ndarray,
    ind: np.ndarray,
    ep_success_map: dict[int, bool],
    demo_count: int = 100,
    pause_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    ind_bin = (np.asarray(ind, dtype=np.float32).reshape(-1) > 0.5).astype(np.int32)
    eps = np.unique(ep_idx)
    total_flips = 0
    for e in eps:
        m = ep_idx == e
        seq = ind_bin[m]
        if len(seq) > 1:
            total_flips += int(np.sum(np.abs(np.diff(seq))))
    total_frames = len(ind_bin)

    demo_mask = ep_idx < demo_count
    roll_succ_mask = np.array([e >= demo_count and ep_success_map.get(int(e), False) for e in ep_idx], dtype=bool)
    roll_fail_mask = np.array([e >= demo_count and not ep_success_map.get(int(e), False) for e in ep_idx], dtype=bool)

    res = {
        "total_frames": int(total_frames),
        "num_episodes": int(len(eps)),
        "pos_ratio_all_pct": round(float(np.mean(ind_bin) * 100.0), 2),
        "pos_ratio_demo_pct": round(float(np.mean(ind_bin[demo_mask]) * 100.0), 2) if np.any(demo_mask) else None,
        "pos_ratio_roll_succ_pct": round(float(np.mean(ind_bin[roll_succ_mask]) * 100.0), 2)
        if np.any(roll_succ_mask)
        else None,
        "pos_ratio_roll_fail_pct": round(float(np.mean(ind_bin[roll_fail_mask]) * 100.0), 2)
        if np.any(roll_fail_mask)
        else None,
        "total_flips": int(total_flips),
        "flips_per_episode": round(float(total_flips / max(1, len(eps))), 2),
        "flips_per_100_frames": round(float(total_flips / max(1, total_frames) * 100.0), 2),
    }
    if pause_mask is not None and np.any(pause_mask):
        res["pause_or_fail_rec_frames"] = int(np.sum(pause_mask))
        res["pause_or_fail_rec_pos_frames"] = int(np.sum(ind_bin[pause_mask]))
        res["pause_or_fail_rec_pos_pct"] = round(float(np.mean(ind_bin[pause_mask]) * 100.0), 2)
    return res


def compute_value_fit_stats(
    ep_idx: np.ndarray,
    val: np.ndarray,
    adv: np.ndarray,
    ep_success_map: dict[int, bool],
    c_fail_coef: float = 1.0,
) -> dict[str, Any]:
    val = np.asarray(val, dtype=np.float32).reshape(-1)
    adv = np.asarray(adv, dtype=np.float32).reshape(-1)
    eps = np.unique(ep_idx)
    max_len = max(int(np.sum(ep_idx == e)) for e in eps)
    c_fail = c_fail_coef * float(max_len)

    # Empirical normalized return target as in pistar06
    targets = np.zeros_like(val)
    for e in eps:
        m = np.where(ep_idx == e)[0]
        L = len(m)
        succ = ep_success_map.get(int(e), False)
        rem = (L - 1) - np.arange(L, dtype=np.float32)
        raw_ret = -rem if succ else -(rem + c_fail)
        targets[m] = np.clip(raw_ret / float(max_len), -1.0, 0.0)

    mae = float(np.mean(np.abs(val - targets)))
    corr = float(np.corrcoef(val, targets)[0, 1])
    roll_succ_mask = np.array([e >= 100 and ep_success_map.get(int(e), False) for e in ep_idx], dtype=bool)
    roll_fail_mask = np.array([e >= 100 and not ep_success_map.get(int(e), False) for e in ep_idx], dtype=bool)
    return {
        "max_ep_len": int(max_len),
        "mae_to_empirical_return": round(mae, 4),
        "corr_to_empirical_return": round(corr, 4),
        "adv_std": round(float(np.std(adv)), 4),
        "adv_iqr": round(float(np.percentile(adv, 75) - np.percentile(adv, 25)), 4),
        "mean_val_roll_succ": round(float(np.mean(val[roll_succ_mask])), 4) if np.any(roll_succ_mask) else None,
        "mean_val_roll_fail": round(float(np.mean(val[roll_fail_mask])), 4) if np.any(roll_fail_mask) else None,
    }


def main() -> None:
    report: dict[str, Any] = {}

    # 1. Human 180 In-Sample (6000 steps) vs 5-Fold OOF (6000 steps)
    hum_root = ROOT / "datas" / "kettle_demo100androllout80_180"
    hum_zip = ROOT / "datas" / "kettle_demo100androllout80_180-6000vf.zip"
    hum_data = load_parquet_dir(hum_root)
    hum_insample = load_parquet_from_zip(hum_zip)
    hum_eps_meta = load_episodes_meta(hum_root)

    ep_idx_hum = hum_data["episode_index"].astype(np.int32)
    hum_succ_map = load_ep_success_map(hum_root, demo_count=100)

    # Recompute n=30, p=0.40 on In-Sample value_r1 for apples-to-apples comparison with OOF (n=30, p=0.40)
    v_in = hum_insample["complementary_info.value_r1"].astype(np.float32).reshape(-1)
    eps_u = np.unique(ep_idx_hum)
    max_len_hum = max(int(np.sum(ep_idx_hum == e)) for e in eps_u)
    adv_in_n30 = np.zeros_like(v_in)
    for e in eps_u:
        idx = np.where(ep_idx_hum == e)[0]
        L = len(idx)
        succ = hum_succ_map.get(int(e), False)
        r = np.full(L, -1.0 / max_len_hum, dtype=np.float32)
        r[-1] = 0.0 if succ else -1.0
        for t in range(L):
            end = min(L, t + 30)
            r_sum = float(np.sum(r[t:end]))
            v_boot = float(v_in[idx[t + 30]]) if (t + 30) < L else 0.0
            adv_in_n30[idx[t]] = r_sum + v_boot - float(v_in[idx[t]])
    inter_hum = (hum_data["complementary_info.is_intervention"].astype(np.float32).reshape(-1) > 0.5)
    thr_in_p40 = float(np.quantile(adv_in_n30, 0.60))
    ind_in_p40 = ((adv_in_n30 > thr_in_p40) | inter_hum).astype(np.int32)

    report["human_180_comparison"] = {
        "in_sample_orig_n50_p30": {
            "fit": compute_value_fit_stats(ep_idx_hum, v_in, hum_insample["complementary_info.advantage_r1"], hum_succ_map),
            "ind": compute_indicator_stats(ep_idx_hum, hum_insample["complementary_info.acp_indicator_r1"], hum_succ_map),
        },
        "in_sample_matched_n30_p40": {
            "fit": compute_value_fit_stats(ep_idx_hum, v_in, adv_in_n30, hum_succ_map),
            "ind": compute_indicator_stats(ep_idx_hum, ind_in_p40, hum_succ_map),
        },
        "oof_5fold_raw_n30_p40": {
            "fit": compute_value_fit_stats(ep_idx_hum, hum_data["complementary_info.value_r1_cf5"], hum_data["complementary_info.advantage_r1_cf5"], hum_succ_map),
            "ind": compute_indicator_stats(ep_idx_hum, hum_data["complementary_info.acp_indicator_r1_cf5"], hum_succ_map),
        },
        "oof_5fold_s15_n30_p40": {
            "fit": compute_value_fit_stats(ep_idx_hum, hum_data["complementary_info.value_r1_cf5_s15_p40"], hum_data["complementary_info.advantage_r1_cf5_s15_p40"], hum_succ_map),
            "ind": compute_indicator_stats(ep_idx_hum, hum_data["complementary_info.acp_indicator_r1_cf5_s15_p40"], hum_succ_map),
        },
    }

    # Save Episode 105 curves (In-Sample vs OOF Raw vs OOF Smooth) for plotting!
    m105 = ep_idx_hum == 105
    report["ep105_human_curves"] = {
        "num_frames": int(np.sum(m105)),
        "is_intervention": inter_hum[m105].astype(int).tolist(),
        "v_insample": np.round(v_in[m105], 4).tolist(),
        "adv_insample_n30": np.round(adv_in_n30[m105], 4).tolist(),
        "ind_insample_p40": ind_in_p40[m105].tolist(),
        "v_oof_raw": np.round(hum_data["complementary_info.value_r1_cf5"].reshape(-1)[m105], 4).tolist(),
        "adv_oof_raw": np.round(hum_data["complementary_info.advantage_r1_cf5"].reshape(-1)[m105], 4).tolist(),
        "ind_oof_raw": (hum_data["complementary_info.acp_indicator_r1_cf5"].reshape(-1)[m105] > 0.5).astype(int).tolist(),
        "v_oof_s15": np.round(hum_data["complementary_info.value_r1_cf5_s15_p40"].reshape(-1)[m105], 4).tolist(),
        "adv_oof_s15": np.round(hum_data["complementary_info.advantage_r1_cf5_s15_p40"].reshape(-1)[m105], 4).tolist(),
        "ind_oof_s15": (hum_data["complementary_info.acp_indicator_r1_cf5_s15_p40"].reshape(-1)[m105] > 0.5).astype(int).tolist(),
    }

    # 2. GraspSkill 180 OOF Raw vs OOF Smooth vs OOF Smooth + SkillClean
    gs_root = ROOT / "datas" / "kettle_demo100and_graspskill_rollout80_180"
    gs_data = load_parquet_dir(gs_root)
    gs_roll_root = ROOT / "datas" / "eval_kettle_graspskill_rollout80"
    gs_roll = load_parquet_dir(gs_roll_root)

    ep_idx_gs = gs_data["episode_index"].astype(np.int32)
    gs_succ_map = load_ep_success_map(gs_root, demo_count=100)

    # Identify static pause & failed recovery mask on graspskill_180 (episodes 100..179 correspond to 0..79 of gs_roll)
    ind_raw_gs = (gs_data["complementary_info.acp_indicator_r1_cf5"].reshape(-1) > 0.5).astype(np.int32)
    ind_s15_gs = (gs_data["complementary_info.acp_indicator_r1_cf5_s15_p40"].reshape(-1) > 0.5).astype(np.int32)
    ind_clean_gs = (gs_data["complementary_info.acp_indicator_r1_cf5_s15_p40_skillclean"].reshape(-1) > 0.5).astype(np.int32)

    # Reconstruct exact pause/fail mask from gs_roll recovery_language & is_recovery_success
    rec_lang = gs_roll.get("complementary_info.recovery_language")
    is_rec = gs_roll["complementary_info.is_recoverypolicy"].reshape(-1) > 0.5
    is_rec_succ = gs_roll["complementary_info.is_recovery_success"].reshape(-1) > 0.5
    is_hum_gs = gs_roll["complementary_info.is_intervention"].reshape(-1) > 0.5

    # Exact pause/fail frames on graspskill_180
    demo_len = int(np.sum(ep_idx_gs < 100))
    pause_or_fail_mask_180 = np.zeros(len(ep_idx_gs), dtype=bool)
    if rec_lang is not None:
        langs = [str(x) for x in rec_lang]
        pause_or_fail_roll = np.array(
            [(s == "recovery_hold") or (rec_b and not succ_b) for s, rec_b, succ_b in zip(langs, is_rec, is_rec_succ)],
            dtype=bool,
        )
        if demo_len + len(pause_or_fail_roll) == len(ep_idx_gs):
            pause_or_fail_mask_180[demo_len:] = pause_or_fail_roll
    forced_zero_from_pos = (ind_s15_gs == 1) & (ind_clean_gs == 0)
    promoted_pos_from_zero = (ind_s15_gs == 0) & (ind_clean_gs == 1)

    report["graspskill_180_comparison"] = {
        "oof_5fold_raw": {
            "fit": compute_value_fit_stats(ep_idx_gs, gs_data["complementary_info.value_r1_cf5"], gs_data["complementary_info.advantage_r1_cf5"], gs_succ_map),
            "ind": compute_indicator_stats(ep_idx_gs, ind_raw_gs, gs_succ_map, pause_mask=pause_or_fail_mask_180),
        },
        "oof_5fold_s15": {
            "fit": compute_value_fit_stats(ep_idx_gs, gs_data["complementary_info.value_r1_cf5_s15_p40"], gs_data["complementary_info.advantage_r1_cf5_s15_p40"], gs_succ_map),
            "ind": compute_indicator_stats(ep_idx_gs, ind_s15_gs, gs_succ_map, pause_mask=pause_or_fail_mask_180),
        },
        "oof_5fold_s15_skillclean": {
            "ind": compute_indicator_stats(ep_idx_gs, ind_clean_gs, gs_succ_map, pause_mask=pause_or_fail_mask_180),
            "forced_zero_from_s15_pos": int(np.sum(forced_zero_from_pos)),
            "promoted_pos_from_s15_zero": int(np.sum(promoted_pos_from_zero)),
        },
    }

    # Save representative grasp-recovery episode curves from graspskill_180 (e.g. ep 120 = rollout ep 20, and ep 132 = rollout ep 32)
    for ep_id in [120, 124, 132]:
        m = ep_idx_gs == ep_id
        roll_m = gs_roll["episode_index"].astype(np.int32) == (ep_id - 100)
        langs_ep = [str(x) for x in rec_lang[roll_m]] if rec_lang is not None else []
        report[f"ep{ep_id}_graspskill_curves"] = {
            "num_frames": int(np.sum(m)),
            "episode_success": bool(gs_succ_map.get(ep_id, False)),
            "v_oof_raw": np.round(gs_data["complementary_info.value_r1_cf5"].reshape(-1)[m], 4).tolist(),
            "adv_oof_raw": np.round(gs_data["complementary_info.advantage_r1_cf5"].reshape(-1)[m], 4).tolist(),
            "ind_oof_raw": ind_raw_gs[m].tolist(),
            "v_oof_s15": np.round(gs_data["complementary_info.value_r1_cf5_s15_p40"].reshape(-1)[m], 4).tolist(),
            "adv_oof_s15": np.round(gs_data["complementary_info.advantage_r1_cf5_s15_p40"].reshape(-1)[m], 4).tolist(),
            "ind_oof_s15": ind_s15_gs[m].tolist(),
            "ind_skillclean": ind_clean_gs[m].tolist(),
            "is_recoverypolicy": is_rec[roll_m].astype(int).tolist(),
            "is_intervention": is_hum_gs[roll_m].astype(int).tolist(),
            "recovery_stages": langs_ep,
        }

    # 3. Recovery stage timing breakdown across 30 valid recovery attempts in eval_kettle_graspskill_rollout80
    if rec_lang is not None:
        from collections import Counter

        stage_frame_counts = Counter(str(x) for x in rec_lang if str(x) and str(x) != "none" and str(x) != "")
        report["recovery_stage_total_frames"] = dict(stage_frame_counts)

    # Per-episode control allocation timeline across all 80 episodes of graspskill_rollout80 vs human_rollout80
    ep_roll_gs = gs_roll["episode_index"].astype(np.int32)
    gs_ep_breakdown = []
    for e in sorted(np.unique(ep_roll_gs)):
        m = ep_roll_gs == e
        n_tot = int(np.sum(m))
        n_hum = int(np.sum(is_hum_gs[m]))
        if rec_lang is not None:
            st_e = [str(x) for x in rec_lang[m]]
            n_pause = sum(1 for s in st_e if s == "recovery_hold")
            n_rec_mot = sum(1 for s in st_e if s != "recovery_hold" and s != "none" and s != "")
        else:
            n_rec_all = int(np.sum(is_rec[m]))
            n_pause = 0
            n_rec_mot = n_rec_all
        n_vla = max(0, n_tot - n_hum - n_rec_mot - n_pause)
        gs_ep_breakdown.append({
            "ep": int(e),
            "success": bool(gs_succ_map.get(int(e) + 100, False)),
            "total": n_tot,
            "vla": n_vla,
            "rec_motion": n_rec_mot,
            "rec_pause": n_pause,
            "human": n_hum,
        })
    report["graspskill_80_episodes"] = gs_ep_breakdown

    hum_ep_breakdown = []
    for e in range(100, 180):
        m = ep_idx_hum == e
        n_tot = int(np.sum(m))
        n_hum = int(np.sum(inter_hum[m]))
        hum_ep_breakdown.append({
            "ep": int(e - 100),
            "success": bool(hum_succ_map.get(e, False)),
            "total": n_tot,
            "vla": max(0, n_tot - n_hum),
            "human": n_hum,
        })
    report["human_80_episodes"] = hum_ep_breakdown

    # 4. Completion time statistics (mean +/- std in seconds @ 30 Hz) for Table 4/5!
    # 4a. demo_100
    d100 = load_parquet_dir(ROOT / "datas" / "demo_100")
    d100_lens = [int(np.sum(d100["episode_index"] == e)) / 30.0 for e in np.unique(d100["episode_index"])]
    report["demo_100_time_s"] = {
        "n": len(d100_lens),
        "mean": round(float(np.mean(d100_lens)), 2),
        "std": round(float(np.std(d100_lens)), 2),
        "min": round(float(np.min(d100_lens)), 2),
        "max": round(float(np.max(d100_lens)), 2),
    }

    # 4b. Initial policy pi^(0) autonomous no-trigger successes across human_80 (ep 100..179 of hum_data) + graspskill_80
    pi0_auto_times = []
    for e in range(100, 180):
        m = ep_idx_hum == e
        if hum_succ_map.get(e, False) and not np.any(inter_hum[m]):
            pi0_auto_times.append(int(np.sum(m)) / 30.0)
    for item in gs_ep_breakdown:
        if item["success"] and item["human"] == 0 and item["rec_motion"] == 0 and item["rec_pause"] == 0:
            pi0_auto_times.append(item["total"] / 30.0)
    report["pi0_autonomous_success_time_s"] = {
        "n": len(pi0_auto_times),
        "mean": round(float(np.mean(pi0_auto_times)), 2) if pi0_auto_times else None,
        "std": round(float(np.std(pi0_auto_times)), 2) if pi0_auto_times else None,
    }

    # 4c. Round-1 human-baseline policy pi_hum^(1) blind/eval dataset: eval_kettle_round1_129_25000
    r1_root = ROOT / "datas" / "eval_kettle_round1_129_25000"
    r1_data = load_parquet_dir(r1_root)
    r1_ep = r1_data["episode_index"].astype(np.int32)
    r1_inter = r1_data["complementary_info.is_intervention"].reshape(-1) > 0.5
    r1_succ_map = load_ep_success_map(r1_root, demo_count=0)

    r1_pure_succ_times = []
    for e in sorted(np.unique(r1_ep)):
        m = r1_ep == e
        if r1_succ_map.get(int(e), False) and not np.any(r1_inter[m]):
            r1_pure_succ_times.append(int(np.sum(m)) / 30.0)
    report["pi_hum_r1_autonomous_success_time_s"] = {
        "n": len(r1_pure_succ_times),
        "mean": round(float(np.mean(r1_pure_succ_times)), 2) if r1_pure_succ_times else None,
        "std": round(float(np.std(r1_pure_succ_times)), 2) if r1_pure_succ_times else None,
    }

    out_path = ROOT / "outputs" / "paper_sec2_plot_data.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"Saved summary to {out_path}")
    for k in [
        "demo_100_time_s",
        "pi0_autonomous_success_time_s",
        "pi_hum_r1_autonomous_success_time_s",
        "human_180_comparison",
        "graspskill_180_comparison",
        "recovery_stage_total_frames",
    ]:
        print(f"=== {k} ===")
        print(json.dumps(report.get(k), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
