#!/usr/bin/env python3
"""Plot Figure 8: Out-of-fold value cross-fitting vs. in-sample memorization and advantage label cleaning.

Reads `outputs/paper_sec2_plot_data.json` (real trajectories Episode 105 and Episode 120) and generates:
  - figures/fig8_value_attribution.pdf (vector)
  - figures/fig8_value_attribution.png (300 DPI)

Usage:
  python scripts/plot_fig8_value_attribution.py
"""

from __future__ import annotations

import json
import os
from matplotlib.colors import ListedColormap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_JSON = ROOT / "outputs" / "paper_sec2_plot_data.json"
OUT_PNG = ROOT / "figures" / "fig8_value_attribution.png"
OUT_PDF = ROOT / "figures" / "fig8_value_attribution.pdf"

FONT_CANDIDATES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
]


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


def find_runs(mask: list[bool] | np.ndarray) -> list[tuple[int, int]]:
    runs = []
    in_run = False
    start = 0
    for i, val in enumerate(mask):
        if val and not in_run:
            start = i
            in_run = True
        elif not val and in_run:
            runs.append((start, i))
            in_run = False
    if in_run:
        runs.append((start, len(mask)))
    return runs


def main() -> None:
    configure_chinese_font()
    payload = json.loads(DATA_JSON.read_text(encoding="utf-8"))
    ep105 = payload["ep105_human_curves"]
    ep120 = payload["ep120_graspskill_curves"]

    fig = plt.figure(figsize=(12.8, 5.4), dpi=300)
    outer = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.25], wspace=0.19)

    # ==================== (a) 样本内自推理 vs 分层 5 折折外推理 (Episode 105, 失败回合) ====================
    gs_a = outer[0, 0].subgridspec(2, 1, height_ratios=[1.15, 1.0], hspace=0.16)
    ax_a1 = fig.add_subplot(gs_a[0, 0])
    ax_a2 = fig.add_subplot(gs_a[1, 0], sharex=ax_a1)

    t105 = np.arange(ep105["num_frames"]) / 30.0
    v_in = np.array(ep105["v_insample"])
    v_oof = np.array(ep105["v_oof_s15"])
    adv_in = np.array(ep105["adv_insample_n30"])
    adv_oof = np.array(ep105["adv_oof_s15"])
    inter105 = np.array(ep105["is_intervention"]) > 0.5

    for s, e in find_runs(inter105):
        ax_a1.axvspan(s / 30.0, e / 30.0, color="#FEF3C7", alpha=0.7, label="人工接管区" if s == find_runs(inter105)[0][0] else None)
        ax_a2.axvspan(s / 30.0, e / 30.0, color="#FEF3C7", alpha=0.7)

    ax_a1.plot(t105, v_in, color="#94A3B8", linestyle="--", linewidth=1.6, label="全集样本内自推理 (过拟合记忆, $r=0.993$)")
    ax_a1.plot(t105, v_oof, color="#2563EB", linestyle="-", linewidth=1.8, label="分层 5 折折外平滑价值 $\\tilde{V}_t$")
    ax_a1.set_ylim(-0.70, 0.14)
    ax_a1.set_ylabel("状态价值估计 $\\hat{V}_t$", fontsize=9.5)
    ax_a1.grid(True, linestyle="--", alpha=0.28)
    ax_a1.spines["top"].set_visible(False)
    ax_a1.spines["right"].set_visible(False)
    ax_a1.legend(loc="upper left", fontsize=7.7, frameon=True, facecolor="white", framealpha=0.92)
    ax_a1.set_title("(a) 失败交互回合的样本内过拟合与折外推理对比", fontsize=10.3, fontweight="bold", pad=7)
    plt.setp(ax_a1.get_xticklabels(), visible=False)

    ax_a2.axhline(0.0, color="#64748B", linestyle=":", linewidth=1.0)
    ax_a2.plot(t105, adv_in, color="#94A3B8", linestyle="--", linewidth=1.5, label="样本内多步优势 (四分位距 0.0024)")
    ax_a2.plot(t105, adv_oof, color="#DC2626", linestyle="-", linewidth=1.7, label="折外平滑多步优势 $A_t^{(n)}$ (失误段负响应显著)")
    ax_a2.annotate(
        "放置失误与失败终态\n折外负优势显著下探",
        xy=(24.1, -0.47),
        xytext=(13.6, -0.42),
        fontsize=8.0,
        color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#FEF2F2", edgecolor="#FCA5A5", linewidth=0.8),
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.0),
    )
    ax_a2.set_xlabel("回合执行时间 $t$ / s", fontsize=9.5)
    ax_a2.set_ylabel("多步优势 $A_t^{(n)}$", fontsize=9.5)
    ax_a2.set_xlim(0, t105[-1])
    ax_a2.grid(True, linestyle="--", alpha=0.28)
    ax_a2.spines["top"].set_visible(False)
    ax_a2.spines["right"].set_visible(False)
    ax_a2.legend(loc="lower left", fontsize=7.9, frameon=True, facecolor="white", framealpha=0.92)

    # ==================== (b) 含自主抓取恢复回合的中位数滤波与静态驻留帧剔除 (Episode 120) ====================
    gs_b = outer[0, 1].subgridspec(3, 1, height_ratios=[1.15, 0.95, 0.78], hspace=0.16)
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[1, 0], sharex=ax_b1)
    ax_b3 = fig.add_subplot(gs_b[2, 0], sharex=ax_b1)

    n120 = ep120["num_frames"]
    t120 = np.arange(n120) / 30.0
    v_raw = np.array(ep120["v_oof_raw"])
    v_s15 = np.array(ep120["v_oof_s15"])
    adv_s15 = np.array(ep120["adv_oof_s15"])
    stages = ep120["recovery_stages"]

    pause_mask = np.array([s == "recovery_hold" for s in stages], dtype=bool)
    rec_mot_mask = np.array([s != "recovery_hold" and s != "none" and s != "" for s in stages], dtype=bool)

    for idx_run, (s, e) in enumerate(find_runs(pause_mask)):
        ax_b1.axvspan(s / 30.0, e / 30.0, color="#E2E8F0", alpha=0.85, label="门控/规划静态驻留段" if idx_run == 0 else None)
        ax_b2.axvspan(s / 30.0, e / 30.0, color="#E2E8F0", alpha=0.85)
    for idx_run, (s, e) in enumerate(find_runs(rec_mot_mask)):
        ax_b1.axvspan(s / 30.0, e / 30.0, color="#DCFCE7", alpha=0.75, label="三维抓取恢复运动段" if idx_run == 0 else None)
        ax_b2.axvspan(s / 30.0, e / 30.0, color="#DCFCE7", alpha=0.75)

    ax_b1.plot(t120, v_raw, color="#93C5FD", linewidth=1.0, alpha=0.85, label="未滤波折外价值 $\\hat{V}_t^{\\mathrm{oof}}$")
    ax_b1.plot(t120, v_s15, color="#1D4ED8", linewidth=1.8, label="15 帧中位数滤波价值 $\\tilde{V}_t$")
    ax_b1.set_ylabel("折外价值 $\\hat{V}_t$", fontsize=9.5)
    ax_b1.grid(True, linestyle="--", alpha=0.28)
    ax_b1.spines["top"].set_visible(False)
    ax_b1.spines["right"].set_visible(False)
    ax_b1.legend(loc="upper left", ncol=2, fontsize=7.6, frameon=True, facecolor="white", framealpha=0.92)
    ax_b1.set_title("(b) 含自主抓取恢复回合的滤波与静止驻留帧清洗效果", fontsize=10.3, fontweight="bold", pad=7)
    plt.setp(ax_b1.get_xticklabels(), visible=False)

    ax_b2.axhline(0.0, color="#64748B", linestyle=":", linewidth=1.0)
    ax_b2.plot(t120, adv_s15, color="#0F766E", linewidth=1.5, label="滤波后多步优势 $A_t^{(n)}$ ($n=30$)")
    ax_b2.set_ylabel("优势 $A_t^{(n)}$", fontsize=9.5)
    ax_b2.grid(True, linestyle="--", alpha=0.28)
    ax_b2.spines["top"].set_visible(False)
    ax_b2.spines["right"].set_visible(False)
    ax_b2.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.92)
    plt.setp(ax_b2.get_xticklabels(), visible=False)

    # 三行二值优势指示器条带对比：原始 OOF -> 15 帧平滑 -> 剔除静态驻留帧
    ind_matrix = np.vstack(
        [
            np.array(ep120["ind_oof_raw"], dtype=int),
            np.array(ep120["ind_oof_s15"], dtype=int),
            np.array(ep120["ind_skillclean"], dtype=int),
        ]
    )
    cmap_bin = ListedColormap(["#DC2626", "#16A34A"])
    ax_b3.imshow(
        ind_matrix,
        aspect="auto",
        cmap=cmap_bin,
        vmin=0,
        vmax=1,
        interpolation="nearest",
        extent=[0.0, t120[-1], -0.5, 2.5],
        origin="upper",
    )
    ax_b3.axhline(0.5, color="white", linewidth=1.3)
    ax_b3.axhline(1.5, color="white", linewidth=1.3)
    ax_b3.set_yticks([2.0, 1.0, 0.0])
    ax_b3.set_yticklabels(["原始折外", "中位数滤波", "本文清洗后"], fontsize=8.4)
    ax_b3.set_xlabel("回合执行时间 $t$ / s", fontsize=9.5)
    ax_b3.set_xlim(0.0, t120[-1])

    # 在底部加上 0/1 颜色说明
    legend_patches = [
        patches.Patch(facecolor="#16A34A", edgecolor="none", label="正优势指示器 $I_t^{\\mathrm{ACP}}=1$"),
        patches.Patch(facecolor="#DC2626", edgecolor="none", label="负优势指示器 $I_t^{\\mathrm{ACP}}=0$（含被剔除静态驻留帧）"),
    ]
    ax_b3.legend(
        handles=legend_patches,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.45),
        ncol=2,
        fontsize=8.3,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
    )

    fig.subplots_adjust(left=0.06, right=0.988, top=0.92, bottom=0.17)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight")
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    main()
