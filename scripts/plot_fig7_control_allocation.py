#!/usr/bin/env python3
"""Plot Figure 7: Control-mode frame composition and 80-episode rollout trajectory routing breakdown.

Reads `outputs/paper_sec2_plot_data.json` (extracted from `eval_kettle_graspskill_rollout80`
and pure-human baseline rollouts) and generates:
  - figures/fig7_control_allocation.pdf (vector)
  - figures/fig7_control_allocation.png (300 DPI)

Usage:
  python scripts/plot_fig7_control_allocation.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_JSON = ROOT / "outputs" / "paper_sec2_plot_data.json"
OUT_PNG = ROOT / "figures" / "fig7_control_allocation.png"
OUT_PDF = ROOT / "figures" / "fig7_control_allocation.pdf"

FONT_CANDIDATES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
]

# 统一控制权配色
C_VLA = "#3B82F6"       # 基础 VLA 策略
C_REC_MOT = "#16A34A"   # 三维自主抓取恢复（有效运动）
C_REC_PAUSE = "#94A3B8" # 门控校验与运动规划静态驻留
C_HUMAN = "#DC2626"     # 人工主从遥操作


def configure_chinese_font() -> str:
    for fp in FONT_CANDIDATES:
        if os.path.exists(fp):
            fm.fontManager.addfont(fp)
            prop = fm.FontProperties(fname=fp)
            name = prop.get_name()
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            return name
    plt.rcParams["axes.unicode_minus"] = False
    return "DejaVu Sans"


def classify_episode(item: dict) -> int:
    has_rec = (item["rec_motion"] + item["rec_pause"]) > 0
    has_hum = item["human"] > 0
    if not has_rec and not has_hum:
        return 0  # ① 纯基础策略独立执行 (27 集)
    if has_rec and not has_hum:
        return 1  # ② 基础策略 + 自主抓取恢复 (19 集，零人工)
    if has_rec and has_hum:
        return 2  # ③ 自主抓取恢复 + 短时人工微调 (13 集)
    return 3      # ④ 非顶抓故障纯人工直接处理 (21 集)


def main() -> None:
    configure_chinese_font()
    payload = json.loads(DATA_JSON.read_text(encoding="utf-8"))
    gs_eps = payload["graspskill_80_episodes"]

    # 80 回合总帧数统计（@30 Hz）
    hum_vla_frames = 62277 - 22643
    hum_teleop_frames = 22643

    gs_vla_frames = sum(x["vla"] for x in gs_eps)
    gs_rec_mot_frames = sum(x["rec_motion"] for x in gs_eps)
    gs_rec_pause_frames = sum(x["rec_pause"] for x in gs_eps)
    gs_teleop_frames = sum(x["human"] for x in gs_eps)

    fig = plt.figure(figsize=(12.6, 4.45), dpi=300)
    grid = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.72], wspace=0.20)

    # ---------- (a) 两组 80 回合控制权总时长与帧占比堆叠对比 ----------
    ax0 = fig.add_subplot(grid[0, 0])
    groups = ["纯人工干预基线\n(80 回合, 62 277 帧)", "本文协同采集\n(80 回合, 98 140 帧)"]
    x = np.arange(len(groups))
    bar_w = 0.49

    vla_s = np.array([hum_vla_frames, gs_vla_frames]) / 30.0
    rec_mot_s = np.array([0.0, gs_rec_mot_frames]) / 30.0
    rec_pause_s = np.array([0.0, gs_rec_pause_frames]) / 30.0
    hum_s = np.array([hum_teleop_frames, gs_teleop_frames]) / 30.0

    ax0.bar(x, vla_s, width=bar_w, color=C_VLA, label="基础 VLA 策略执行")
    ax0.bar(x, rec_mot_s, width=bar_w, bottom=vla_s, color=C_REC_MOT, label="三维抓取恢复运动")
    ax0.bar(x, rec_pause_s, width=bar_w, bottom=vla_s + rec_mot_s, color=C_REC_PAUSE, label="门控与规划静态驻留")
    ax0.bar(x, hum_s, width=bar_w, bottom=vla_s + rec_mot_s + rec_pause_s, color=C_HUMAN, label="人工主从遥操作")

    # 标注人工遥操作时长与占比
    ax0.text(
        0,
        vla_s[0] + hum_s[0] / 2.0,
        f"人工遥操作\n{hum_s[0]:.1f} s\n(36.36%)",
        ha="center",
        va="center",
        color="white",
        fontsize=8.6,
        fontweight="bold",
    )
    ax0.text(
        1,
        vla_s[1] + rec_mot_s[1] + rec_pause_s[1] + hum_s[1] / 2.0,
        f"人工遥操作\n{hum_s[1]:.1f} s (14.40%)",
        ha="center",
        va="center",
        color="white",
        fontsize=7.8,
        fontweight="bold",
    )
    ax0.text(
        1,
        vla_s[1] + rec_mot_s[1] / 2.0,
        f"自主恢复 {rec_mot_s[1]:.1f} s\n(15.18%)",
        ha="center",
        va="center",
        color="white",
        fontsize=8.0,
    )
    ax0.annotate(
        "人工遥操作净时长 −37.58%\n干预帧占比 −60.40%",
        xy=(1.0, vla_s[1] + rec_mot_s[1] + rec_pause_s[1] + hum_s[1]),
        xytext=(0.05, 3150),
        fontsize=8.5,
        color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FEF2F2", edgecolor="#FCA5A5", linewidth=0.9),
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.1, connectionstyle="arc3,rad=-0.12"),
    )

    ax0.set_xticks(x)
    ax0.set_xticklabels(groups, fontsize=9.2, color="#0F172A")
    ax0.set_ylabel("累计交互采样时长 / s (@30 Hz)", fontsize=9.8, color="#0F172A")
    ax0.set_ylim(0, 3680)
    ax0.grid(axis="y", linestyle="--", alpha=0.3)
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)
    ax0.set_title("(a) 等规模采集控制权时长构成对比", fontsize=10.5, pad=8, fontweight="bold", color="#0F172A")

    # ---------- (b) 本文协同采集 80 回合按执行流向分组的逐回合时长分解 ----------
    ax1 = fig.add_subplot(grid[0, 1])
    enriched = [(classify_episode(it), it["total"], it) for it in gs_eps]
    enriched.sort(key=lambda t: (t[0], t[1]))
    sorted_eps = [t[2] for t in enriched]
    cats = [t[0] for t in enriched]

    idx = np.arange(len(sorted_eps))
    b_vla = np.array([e["vla"] / 30.0 for e in sorted_eps])
    b_rec = np.array([e["rec_motion"] / 30.0 for e in sorted_eps])
    b_pau = np.array([e["rec_pause"] / 30.0 for e in sorted_eps])
    b_hum = np.array([e["human"] / 30.0 for e in sorted_eps])

    ax1.bar(idx, b_vla, width=0.82, color=C_VLA)
    ax1.bar(idx, b_rec, width=0.82, bottom=b_vla, color=C_REC_MOT)
    ax1.bar(idx, b_pau, width=0.82, bottom=b_vla + b_rec, color=C_REC_PAUSE)
    ax1.bar(idx, b_hum, width=0.82, bottom=b_vla + b_rec + b_pau, color=C_HUMAN)

    # 绘制四类轨迹流向分隔虚线与顶部区间标签
    cat_labels = [
        (0, "① 纯策略独立\n(27 回合)"),
        (1, "② 策略+自主恢复\n零人工 (19 回合)"),
        (2, "③ 恢复+短时微调\n(13 回合)"),
        (3, "④ 非顶抓人工\n处理 (21 回合)"),
    ]
    y_top = 100.0
    ax1.set_ylim(0, y_top)
    for c_id, c_name in cat_labels:
        positions = [i for i, c in enumerate(cats) if c == c_id]
        if not positions:
            continue
        left_i, right_i = min(positions), max(positions)
        if left_i > 0:
            ax1.axvline(left_i - 0.5, color="#475569", linestyle="--", linewidth=1.0, alpha=0.75)
        mid = 0.5 * (left_i + right_i)
        ax1.text(
            mid,
            y_top * 0.96,
            c_name,
            ha="center",
            va="top",
            fontsize=8.3,
            color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=0.75, alpha=0.92),
        )

    ax1.set_xlim(-0.8, 79.8)
    ax1.set_xlabel("按控制权路由流向排序的采集回合序号（共 80 回合）", fontsize=9.8, color="#0F172A")
    ax1.set_ylabel("单回合各状态持续时长 / s", fontsize=9.8, color="#0F172A")
    ax1.grid(axis="y", linestyle="--", alpha=0.3)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_title("(b) 本文协同采集 80 回合控制权路由流向与逐集时长分布", fontsize=10.5, pad=8, fontweight="bold", color="#0F172A")

    handles, labels = ax0.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        fontsize=8.9,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        bbox_to_anchor=(0.52, -0.03),
    )

    fig.subplots_adjust(left=0.065, right=0.988, top=0.90, bottom=0.18)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight")
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    main()
