#!/usr/bin/env python3
"""Visualize value_infer outputs (head + wrist video + Value curve + 0/1 indicator).

Read-only on the source dataset. Supports any LeRobot v3 dataset after `lerobot-value-infer`.

Example:
    python scripts/viz_value_infer.py \
        --dataset-dir /home/zhiyu/project/Evo-RL/datas/round1_datas \
        --episodes 106,120,130
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import av
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def parse_episodes_arg(spec: str, available: list[int]) -> list[int]:
    spec = spec.strip().lower()
    if spec == "all":
        return list(available)
    available_set = set(available)
    selected: list[int] = []
    seen: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s.strip()), int(hi_s.strip())
            rng = range(lo, hi + 1) if lo <= hi else range(lo, hi - 1, -1)
            for e in rng:
                if e in available_set and e not in seen:
                    selected.append(e)
                    seen.add(e)
        else:
            e = int(part)
            if e not in available_set:
                raise ValueError(f"Episode {e} not found in dataset (available: {available[0]}..{available[-1]}).")
            if e not in seen:
                selected.append(e)
                seen.add(e)
    return selected


def resolve_dataset_root(dataset_dir: Path) -> Path:
    if (dataset_dir / "meta/info.json").is_file():
        return dataset_dir
    # Allow passing a wrapper directory containing a single LeRobot dataset subdirectory.
    subs = [p for p in dataset_dir.iterdir() if p.is_dir() and (p / "meta/info.json").is_file()]
    if len(subs) == 1:
        return subs[0]
    raise FileNotFoundError(f"Could not find meta/info.json under {dataset_dir}")


def auto_detect_column(columns: list[str], keyword: str, explicit: str | None) -> str | None:
    if explicit:
        if explicit not in columns:
            raise KeyError(f"Specified column '{explicit}' not found. Available: {columns}")
        return explicit
    matches = [c for c in columns if keyword in c and c.startswith("complementary_info.")]
    if not matches:
        matches = [c for c in columns if keyword in c]
    if not matches:
        return None
    # Prefer the last/latest round if multiple exist.
    return sorted(matches)[-1]


def decode_episode_frames(video_path: Path, from_ts: float, timestamps: np.ndarray) -> list[np.ndarray]:
    target_times = from_ts + timestamps.astype(np.float64)
    t_start = float(target_times[0])
    t_end = float(target_times[-1]) + 0.25
    frames: list[np.ndarray] = []
    frame_times: list[float] = []
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        tb = float(stream.time_base)
        seek_pts = max(0, int((t_start - 1.0) / tb))
        container.seek(seek_pts, stream=stream, backward=True)
        for frame in container.decode(stream):
            t_sec = frame.pts * tb if frame.pts is not None else 0.0
            if t_sec < t_start - 0.15:
                continue
            frames.append(frame.to_ndarray(format="rgb24"))
            frame_times.append(t_sec)
            if t_sec > t_end:
                break
    if not frames:
        raise RuntimeError(f"Failed to decode any frames from {video_path} around t={t_start:.2f}s")
    ft = np.asarray(frame_times, dtype=np.float64)
    idx = np.clip(np.searchsorted(ft, target_times), 0, len(frames) - 1)
    prev_idx = np.clip(idx - 1, 0, len(frames) - 1)
    use_prev = np.abs(ft[prev_idx] - target_times) < np.abs(ft[idx] - target_times)
    best_idx = np.where(use_prev, prev_idx, idx)
    return [frames[int(k)] for k in best_idx]


def find_intervention_spans(
    inter: np.ndarray,
    cpid: np.ndarray | None,
) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
    L = len(inter)
    in_seg = False
    start = 0
    src = ""
    for i in range(L + 1):
        cur_in = (i < L) and bool(inter[i])
        cur_src = str(cpid[i]) if (cur_in and cpid is not None) else ("intervention" if cur_in else "")
        if cur_in and not in_seg:
            in_seg, start, src = True, i, cur_src
        elif in_seg and ((not cur_in) or cur_src != src):
            spans.append((start, i, src))
            in_seg = cur_in
            if cur_in:
                start, src = i, cur_src
    return spans


def render_static_plot(
    out_png: Path,
    e_id: int,
    fps: float,
    succ: bool | None,
    e_fr: np.ndarray,
    e_val: np.ndarray,
    e_adv: np.ndarray | None,
    e_ind: np.ndarray,
    e_inter: np.ndarray,
    e_cpid: np.ndarray | None,
    val_col: str,
    ind_col: str,
) -> None:
    L = len(e_fr)
    spans = find_intervention_spans(e_inter, e_cpid)
    has_adv = e_adv is not None
    n_rows = 3 if has_adv else 2
    ratios = [2.0, 1.3, 0.7] if has_adv else [2.2, 0.7]

    fig, axes = plt.subplots(
        n_rows, 1, figsize=(15, 6.2 if has_adv else 4.6), dpi=140, sharex=True, gridspec_kw={"height_ratios": ratios}
    )
    if n_rows == 1:
        axes = [axes]

    def shade(ax: Any, add_legend: bool = False) -> None:
        seen: set[str] = set()
        for s, e, src in spans:
            if src == "human":
                color, lbl = "#ff9900", "Human Intervention"
            elif src == "pretrained_model":
                color, lbl = "#00b4d8", "Auto Skill Intervention"
            else:
                color, lbl = "#9b5de5", f"Intervention ({src})"
            ax.axvspan(s, e, color=color, alpha=0.22, label=(lbl if (add_legend and lbl not in seen) else None))
            ax.axvline(s, color=color, ls="--", lw=1.0, alpha=0.8)
            seen.add(lbl)

    # Row 0: Value
    ax_v = axes[0]
    ax_v.plot(e_fr, e_val, color="#1f77b4", lw=1.8, label=val_col)
    shade(ax_v, add_legend=True)
    succ_str = "Success" if succ is True else ("Failure" if succ is False else "Unknown")
    pos_pct = 100.0 * float(np.mean(e_ind == 1))
    ax_v.set_title(
        f"Episode {e_id} | {succ_str} | len={L} frames ({L/fps:.1f}s @ {fps:g}fps) | "
        f"pos(1)={pos_pct:.1f}% | inter={100.0*float(np.mean(e_inter)):.1f}%",
        fontsize=12,
        fontweight="bold",
    )
    ax_v.set_ylabel("Value")
    ax_v.set_xlim(0, max(1, L - 1))
    ax_v.grid(alpha=0.25)
    ax_v.legend(loc="lower right", fontsize=9)

    # Optional Row 1: Advantage
    if has_adv:
        ax_a = axes[1]
        ax_a.plot(e_fr, e_adv, color="#2a9d8f", lw=1.2, label="advantage")
        ax_a.axhline(0.0, color="gray", ls=":", lw=1.0)
        shade(ax_a, add_legend=False)
        ax_a.set_ylabel("Advantage")
        ax_a.grid(alpha=0.25)
        ax_a.legend(loc="upper right", fontsize=8.5)

    # Last Row: 0/1 indicator strip
    ax_i = axes[-1]
    ax_i.imshow(e_ind[None, :], aspect="auto", cmap="RdYlGn", vmin=0, vmax=1, interpolation="nearest")
    for s, _, _ in spans:
        ax_i.axvline(s, color="black", ls="--", lw=1.0)
    ax_i.set_yticks([])
    ax_i.set_ylabel("0/1\nLabel", fontsize=9)
    ax_i.set_xlabel(f"Frame Index ({ind_col}: Green = 1 Positive, Red = 0 Negative)")

    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def build_value_plot_canvas(
    e_val: np.ndarray,
    spans: list[tuple[int, int, str]],
    width: int,
    height: int,
) -> tuple[np.ndarray, float, float]:
    """Pre-render static Value curve image (RGB) for fast per-frame compositing."""
    L = len(e_val)
    canvas = np.full((height, width, 3), 30, dtype=np.uint8)
    v_min = float(np.min(e_val))
    v_max = float(np.max(e_val))
    pad = max(0.02, 0.08 * (v_max - v_min))
    y_lo, y_hi = v_min - pad, v_max + pad

    # Shade intervention spans
    for s, e, src in spans:
        x1 = int(s / max(1, L - 1) * (width - 1))
        x2 = int(e / max(1, L - 1) * (width - 1))
        col = np.array([255, 153, 0] if src == "human" else [0, 180, 216], dtype=np.float32)
        region = canvas[:, x1 : max(x1 + 1, x2)].astype(np.float32)
        canvas[:, x1 : max(x1 + 1, x2)] = (0.75 * region + 0.25 * col).astype(np.uint8)
        cv2.line(canvas, (x1, 0), (x1, height - 1), tuple(int(c) for c in col), 1)

    # Horizontal grid lines
    for frac in [0.25, 0.5, 0.75]:
        gy = int(frac * (height - 1))
        cv2.line(canvas, (0, gy), (width - 1, gy), (55, 55, 55), 1)

    # Plot value polyline
    xs = np.linspace(0, width - 1, L).astype(np.int32)
    ys = ((y_hi - e_val) / max(1e-6, y_hi - y_lo) * (height - 12) + 6).astype(np.int32)
    ys = np.clip(ys, 2, height - 3)
    pts = np.stack([xs, ys], axis=1).reshape(-1, 1, 2)
    cv2.polylines(canvas, [pts], isClosed=False, color=(90, 185, 255), thickness=2, lineType=cv2.LINE_AA)

    # Border
    cv2.rectangle(canvas, (0, 0), (width - 1, height - 1), (80, 80, 80), 1)
    return canvas, y_lo, y_hi


def build_indicator_strip(
    e_ind: np.ndarray,
    spans: list[tuple[int, int, str]],
    width: int,
    height: int,
) -> np.ndarray:
    L = len(e_ind)
    xs = np.linspace(0, L - 1, width).astype(np.int64)
    vals = e_ind[xs]
    strip = np.zeros((height, width, 3), dtype=np.uint8)
    strip[:, vals == 1] = (34, 177, 76)
    strip[:, vals == 0] = (195, 45, 45)
    for s, _, src in spans:
        ox = int(s / max(1, L - 1) * (width - 1))
        col = (255, 210, 0) if src == "human" else (0, 220, 255)
        strip[:, max(0, ox - 1) : min(width, ox + 2)] = col
    return strip


def render_episode_video(
    out_mp4: Path,
    e_id: int,
    fps: float,
    succ: bool | None,
    e_ts: np.ndarray,
    e_val: np.ndarray,
    e_adv: np.ndarray | None,
    e_ind: np.ndarray,
    e_inter: np.ndarray,
    e_cpid: np.ndarray | None,
    head_frames: list[np.ndarray],
    wrist_frames: list[np.ndarray] | None,
) -> None:
    L = len(e_ts)
    spans = find_intervention_spans(e_inter, e_cpid)

    cam_h = 480
    if wrist_frames is not None:
        W = 1280
        cam_w = 640
    else:
        W = 640
        cam_w = 640

    TOP_H = 62
    PLOT_H = 125
    STRIP_H = 30
    BOT_H = PLOT_H + STRIP_H + 35
    H = TOP_H + cam_h + BOT_H

    plot_x0 = 96
    plot_w = W - plot_x0 - 20
    val_canvas, y_lo, y_hi = build_value_plot_canvas(e_val, spans, plot_w, PLOT_H)
    ind_strip = build_indicator_strip(e_ind, spans, plot_w, STRIP_H)

    container = av.open(str(out_mp4), mode="w")
    stream = container.add_stream("libx264", rate=int(round(fps)))
    stream.width = W
    stream.height = H
    stream.pix_fmt = "yuv420p"
    stream.options = {"crf": "22", "preset": "fast"}

    succ_str = "SUCC" if succ is True else ("FAIL" if succ is False else "N/A")
    succ_col = (50, 210, 90) if succ is True else ((230, 70, 70) if succ is False else (180, 180, 180))

    for i in range(L):
        canvas = np.full((H, W, 3), 22, dtype=np.uint8)

        # Cameras
        hf = head_frames[i]
        if hf.shape[0] != cam_h or hf.shape[1] != cam_w:
            hf = cv2.resize(hf, (cam_w, cam_h))
        canvas[TOP_H : TOP_H + cam_h, 0:cam_w] = hf
        cv2.putText(canvas, "HEAD", (12, TOP_H + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

        if wrist_frames is not None:
            wf = wrist_frames[i]
            if wf.shape[0] != cam_h or wf.shape[1] != cam_w:
                wf = cv2.resize(wf, (cam_w, cam_h))
            canvas[TOP_H : TOP_H + cam_h, cam_w : 2 * cam_w] = wf
            cv2.putText(
                canvas, "WRIST", (cam_w + 12, TOP_H + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA
            )

        # Top status bar
        adv_txt = f" | A={e_adv[i]:+.4f}" if e_adv is not None else ""
        cv2.putText(
            canvas,
            f"Ep {e_id} [{succ_str}] | f={i:04d}/{L} ({e_ts[i]:5.1f}s) | V={e_val[i]:+.3f}{adv_txt}",
            (14, 39),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.66 if W >= 1280 else 0.48,
            (240, 240, 240),
            2 if W >= 1280 else 1,
            cv2.LINE_AA,
        )
        # Small color dot for episode outcome
        cv2.circle(canvas, (W - 22, 31), 7, succ_col, -1)

        if e_inter[i]:
            src = str(e_cpid[i]) if e_cpid is not None else "intervention"
            if src == "human":
                mode, mode_col = "HUMAN INTERVENE", (255, 175, 40)
            elif src == "pretrained_model":
                mode, mode_col = "AUTO GRASP SKILL", (60, 220, 255)
            else:
                mode, mode_col = f"INTERVENE ({src})", (190, 130, 255)
        else:
            mode, mode_col = "AUTONOMOUS", (200, 200, 200)

        if W >= 1280:
            cv2.putText(canvas, mode, (760, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.72, mode_col, 2, cv2.LINE_AA)

        # Live 0/1 badge
        lbl = int(e_ind[i])
        badge_bg = (34, 177, 76) if lbl == 1 else (195, 45, 45)
        bx2 = W - 44
        bx1 = bx2 - 195
        cv2.rectangle(canvas, (bx1, 10), (bx2, 52), badge_bg, -1)
        cv2.putText(
            canvas,
            f"LABEL: {lbl} ({'POS' if lbl == 1 else 'NEG'})",
            (bx1 + 12, 39),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.66,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        # Bottom Value curve
        py = TOP_H + cam_h + 10
        canvas[py : py + PLOT_H, plot_x0 : plot_x0 + plot_w] = val_canvas
        cv2.putText(canvas, "Value", (14, py + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (150, 210, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{y_hi:+.2f}", (14, py + 44), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA)
        cv2.putText(
            canvas, f"{y_lo:+.2f}", (14, py + PLOT_H - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA
        )

        # Bottom 0/1 strip
        sy = py + PLOT_H + 10
        canvas[sy : sy + STRIP_H, plot_x0 : plot_x0 + plot_w] = ind_strip
        cv2.putText(canvas, "0/1 Tag", (14, sy + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)

        # Moving cursor line + current value dot
        cx = plot_x0 + int(i / max(1, L - 1) * (plot_w - 1))
        cy = py + int(np.clip((y_hi - e_val[i]) / max(1e-6, y_hi - y_lo) * (PLOT_H - 12) + 6, 2, PLOT_H - 3))
        cv2.line(canvas, (cx, py - 2), (cx, sy + STRIP_H + 2), (255, 255, 255), 2)
        cv2.circle(canvas, (cx, cy), 5, (255, 255, 0), -1)

        vf = av.VideoFrame.from_ndarray(canvas, format="rgb24")
        for pkt in stream.encode(vf):
            container.mux(pkt)

    for pkt in stream.encode():
        container.mux(pkt)
    container.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualize head+wrist video alongside Value curve and 0/1 acp_indicator after value_infer."
    )
    parser.add_argument("--dataset-dir", type=Path, required=True, help="Path to LeRobot dataset directory.")
    parser.add_argument(
        "--episodes",
        type=str,
        required=True,
        help="Episode indices to visualize: e.g. '106', '102,106,107', '100-105', or 'all'.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for MP4/PNG files (default: <dataset-dir>/viz_value).",
    )
    parser.add_argument("--value-field", type=str, default=None, help="Override value column name.")
    parser.add_argument("--advantage-field", type=str, default=None, help="Override advantage column name.")
    parser.add_argument("--indicator-field", type=str, default=None, help="Override 0/1 indicator column name.")
    parser.add_argument("--no-video", action="store_true", help="Only export PNG plots (skip MP4 rendering).")
    parser.add_argument("--no-png", action="store_true", help="Only export MP4 videos (skip PNG plots).")
    args = parser.parse_args()

    root = resolve_dataset_root(args.dataset_dir)
    out_dir = args.output_dir if args.output_dir is not None else (root / "viz_value")
    out_dir.mkdir(parents=True, exist_ok=True)

    info = json.loads((root / "meta/info.json").read_text())
    fps = float(info.get("fps", 30))

    ep_files = sorted((root / "meta/episodes").glob("**/*.parquet"))
    ep_table = pa.concat_tables([pq.read_table(p) for p in ep_files])
    ep_cols = set(ep_table.column_names)
    succ_col = next(
        (c for c in ["episode_success", "complementary_info.episode_success", "success"] if c in ep_cols),
        None,
    )
    has_head_vid = "videos/observation.images.head/chunk_index" in ep_cols
    has_wrist_vid = "videos/observation.images.wrist/chunk_index" in ep_cols

    ep_meta: dict[int, dict[str, Any]] = {}
    for i in range(len(ep_table)):
        e = int(ep_table["episode_index"][i].as_py())
        succ: bool | None = None
        if succ_col is not None:
            v = ep_table[succ_col][i].as_py()
            succ = v in (True, 1, "success", "Success", "true", "True")
        m: dict[str, Any] = {"length": int(ep_table["length"][i].as_py()), "success": succ}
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
    print(f"Dataset: {root} | FPS={fps:g} | Selected episodes ({len(target_eps)}): {target_eps}")

    data_files = sorted((root / "data").glob("chunk-*/file-*.parquet"))
    tbl = pa.concat_tables([pq.read_table(p) for p in data_files])
    cols = tbl.column_names

    val_col = auto_detect_column(cols, "value", args.value_field)
    adv_col = auto_detect_column(cols, "advantage", args.advantage_field)
    ind_col = auto_detect_column(cols, "indicator", args.indicator_field)
    if val_col is None or ind_col is None:
        raise KeyError(
            f"Could not find value/indicator columns (found val={val_col}, ind={ind_col}). "
            f"Available columns: {cols}"
        )
    print(f"Using columns: value={val_col}, advantage={adv_col}, indicator={ind_col}")

    ep_arr = tbl["episode_index"].to_numpy().astype(np.int64)
    fr_arr = tbl["frame_index"].to_numpy().astype(np.int64)
    ts_arr = tbl["timestamp"].to_numpy().astype(np.float32)
    val_arr = np.asarray(tbl[val_col].to_numpy(), dtype=np.float32).reshape(-1)
    adv_arr = np.asarray(tbl[adv_col].to_numpy(), dtype=np.float32).reshape(-1) if adv_col else None
    ind_arr = np.asarray(tbl[ind_col].to_numpy(), dtype=np.int64).reshape(-1)

    if "complementary_info.is_intervention" in cols:
        inter_arr = np.asarray(tbl["complementary_info.is_intervention"].to_numpy(), dtype=np.float32).reshape(-1) > 0.5
    else:
        inter_arr = np.zeros(len(ep_arr), dtype=np.bool_)

    cpid_arr: np.ndarray | None = None
    if "complementary_info.collector_policy_id" in cols:
        raw_cpid = tbl["complementary_info.collector_policy_id"].to_pylist()
        cpid_arr = np.array([x[0] if isinstance(x, list) else x for x in raw_cpid])

    for e_id in target_eps:
        mask = ep_arr == e_id
        order = np.argsort(fr_arr[mask])
        e_fr = fr_arr[mask][order]
        e_ts = ts_arr[mask][order]
        e_val = val_arr[mask][order]
        e_adv = adv_arr[mask][order] if adv_arr is not None else None
        e_ind = ind_arr[mask][order]
        e_inter = inter_arr[mask][order]
        e_cpid = cpid_arr[mask][order] if cpid_arr is not None else None
        meta = ep_meta[e_id]

        if not args.no_png:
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
                val_col=val_col,
                ind_col=ind_col,
            )
            print(f"  [PNG] {out_png}")

        if not args.no_video:
            if not has_head_vid:
                print(f"  [SKIP VIDEO] No head video metadata for episode {e_id}")
                continue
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


if __name__ == "__main__":
    main()
