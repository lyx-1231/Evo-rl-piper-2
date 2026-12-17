#!/usr/bin/env python3
"""Plot Figure 5: Online anomaly detection ablation metrics and terminal geometric verification.

Generates:
  - figures/fig5_dual_layer_detection_eval.pdf (vector)
  - figures/fig5_dual_layer_detection_eval.png (300 DPI)

Usage:
  python scripts/plot_fig5_detection_eval.py
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT / "figures" / "assets_sec2"
OUT_PNG = ROOT / "figures" / "fig5_dual_layer_detection_eval.png"
OUT_PDF = ROOT / "figures" / "fig5_dual_layer_detection_eval.pdf"

# ===================== 可调参数与实验数据配置 =====================
FONT_CANDIDATES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
]

# 水壶居中放碟任务（N = 70）消融实验数据（来自 outputs/kettle_det_ablation/runs/comparison_all_groups.json）
METHODS = ["仅进度停滞监测\n(VLAC Only)", "定时几何核验\n(Fixed-Time SAM2)", "本文双层协同检测\n(VLAC + SAM2)"]
METRIC_NAMES = ["过程停滞检出率", "终态偏移检出率", "正常样本特异度", "综合 F1 值"]
DATA_KETTLE = np.array(
    [
        [100.00, 36.67, 100.0 - 6.90, 67.69],   # VLAC Only
        [63.64, 66.67, 100.0 - 20.69, 72.97],   # Fixed-Time SAM2
        [100.00, 63.33, 100.0 - 10.34, 81.08],  # VLAC + SAM2 (Ours)
    ]
)
TRACKING_LOST_COUNTS = [0, 70, 2]  # 中间帧遮挡跟踪丢失次数

COLORS = ["#64748B", "#D97706", "#2563EB"]
# ================================================================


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


def draw_verification_overlay(
    ax: plt.Axes,
    img_path: Path,
    plate_center: tuple[float, float],
    plate_axes: tuple[float, float],
    kettle_center: tuple[float, float],
    r_eq: float,
    d_rel: float,
    tau_rel: float,
    is_anomaly: bool,
    title_text: str,
    crop_box: tuple[int, int, int, int],
) -> None:
    im = Image.open(img_path).convert("RGB")
    x0, y0, x1, y1 = crop_box
    cropped = im.crop(crop_box)
    ax.imshow(cropped)

    cx, cy = plate_center[0] - x0, plate_center[1] - y0
    kx, ky = kettle_center[0] - x0, kettle_center[1] - y0
    rx, ry = plate_axes

    # 初始帧锁定的目标圆碟轮廓（绿色虚线椭圆）
    plate_ellipse = patches.Ellipse(
        (cx, cy),
        width=2 * rx,
        height=2 * ry,
        edgecolor="#16A34A",
        facecolor="none",
        linewidth=1.8,
        linestyle="--",
        label="初始帧目标圆碟轮廓",
    )
    ax.add_patch(plate_ellipse)

    # 归一化对齐容差圆 tau_rel * R_tgt
    tol_r = tau_rel * r_eq
    tol_circle = patches.Ellipse(
        (cx, cy),
        width=2 * tol_r * (rx / r_eq),
        height=2 * tol_r * (ry / r_eq),
        edgecolor="#22C55E",
        facecolor=(0.13, 0.77, 0.37, 0.16),
        linewidth=1.5,
        linestyle="-",
        label=r"对齐容差域 ($\tau_{\mathrm{rel}}=0.38$)",
    )
    ax.add_patch(tol_circle)

    # 圆碟基准中心与水壶质心连线
    line_color = "#DC2626" if is_anomaly else "#16A34A"
    ax.plot([cx, kx], [cy, ky], color=line_color, linewidth=2.0, zorder=5)
    ax.scatter([cx], [cy], color="#16A34A", marker="+", s=95, linewidths=2.2, zorder=6)
    ax.scatter(
        [kx],
        [ky],
        color="#DC2626" if is_anomaly else "#FACC15",
        edgecolor="#1E293B",
         s=52,
        linewidths=1.0,
        zorder=7,
    )

    badge_bg = "#FEE2E2" if is_anomaly else "#DCFCE7"
    badge_fg = "#991B1B" if is_anomaly else "#166534"
    verdict_str = (
        f"判定：终态偏心异常\n$d_{{\\mathrm{{rel}}}} = {d_rel:.2f} > 0.38$"
        if is_anomaly
        else f"判定：正常居中完成\n$d_{{\\mathrm{{rel}}}} = {d_rel:.2f} \\leq 0.38$"
    )
    ax.text(
        0.04,
        0.95,
        verdict_str,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9.2,
        color=badge_fg,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=badge_bg, edgecolor=badge_fg, linewidth=1.0, alpha=0.93),
    )
    ax.set_title(title_text, fontsize=10.5, pad=7, fontweight="bold", color="#0F172A")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#CBD5E1")
        sp.set_linewidth(1.0)


def main() -> None:
    configure_chinese_font()
    fig = plt.figure(figsize=(12.6, 4.35), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.48, 1.0, 1.0], wspace=0.18)

    # ---------- (a) 消融指标分组柱状图 ----------
    ax0 = fig.add_subplot(gs[0, 0])
    x = np.arange(len(METRIC_NAMES))
    width = 0.24
    for i, (m_label, color) in enumerate(zip(METHODS, COLORS)):
        vals = DATA_KETTLE[i]
        bars = ax0.bar(
            x + (i - 1) * width,
            vals,
            width=width,
            label=m_label.replace("\n", " "),
            color=color,
            edgecolor="white",
            linewidth=0.7,
            zorder=3,
        )
        for b, v in zip(bars, vals):
            ax0.text(
                b.get_x() + b.get_width() / 2.0,
                v + 1.4,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
                color="#1E293B",
            )

    ax0.set_ylim(0, 138)
    ax0.set_yticks([0, 20, 40, 60, 80, 100])
    ax0.set_ylabel("指标数值 / %", fontsize=10, color="#0F172A")
    ax0.set_xticks(x)
    ax0.set_xticklabels(METRIC_NAMES, fontsize=9.3, color="#0F172A")
    ax0.grid(axis="y", linestyle="--", alpha=0.32, zorder=0)
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)
    ax0.legend(
        loc="upper left",
        bbox_to_anchor=(0.01, 0.99),
        ncol=1,
        fontsize=7.9,
        frameon=True,
        facecolor="white",
        framealpha=0.94,
        edgecolor="#E2E8F0",
    )
    ax0.text(
        0.99,
        0.97,
        f"中间帧遮挡丢跟：\n定时核验 {TRACKING_LOST_COUNTS[1]} 次 → 本文双层 {TRACKING_LOST_COUNTS[2]} 次",
        transform=ax0.transAxes,
        va="top",
        ha="right",
        fontsize=7.9,
        color="#1E40AF",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#EFF6FF", edgecolor="#BFDBFE", linewidth=0.8),
    )
    ax0.set_title("(a) 水壶任务异常检测消融指标对比 ($N=70$)", fontsize=10.5, pad=7, fontweight="bold", color="#0F172A")

    # ---------- (b) 正常居中完成终态几何核验 ----------
    ax1 = fig.add_subplot(gs[0, 1])
    draw_verification_overlay(
        ax=ax1,
        img_path=ASSETS_DIR / "norm_ep014_term.jpg",
        plate_center=(345.0, 255.3),
        plate_axes=(40.0, 31.5),
        kettle_center=(343.1, 256.7),
        r_eq=35.7,
        d_rel=0.06,
        tau_rel=0.38,
        is_anomaly=False,
        title_text="(b) 正常居中终态核验（同色重度遮挡）",
        crop_box=(190, 130, 500, 385),
    )

    # ---------- (c) 终态压边偏心异常几何核验 ----------
    ax2 = fig.add_subplot(gs[0, 2])
    draw_verification_overlay(
        ax=ax2,
        img_path=ASSETS_DIR / "mis_ep014_term.jpg",
        plate_center=(478.1, 297.0),
        plate_axes=(43.0, 34.0),
        kettle_center=(447.5, 290.8),
        r_eq=35.8,
        d_rel=0.85,
        tau_rel=0.38,
        is_anomaly=True,
        title_text="(c) 终态压边“伪完成”异常检出",
        crop_box=(315, 165, 625, 420),
    )

    # 统一图例说明圆碟轮廓与质心符号
    legend_handles = [
        patches.Patch(edgecolor="#16A34A", facecolor="none", linestyle="--", linewidth=1.6, label="初始帧记录的目标圆碟掩膜边界"),
        patches.Patch(edgecolor="#22C55E", facecolor=(0.13, 0.77, 0.37, 0.2), linewidth=1.3, label=r"归一化中心容差域 ($\tau_{\mathrm{rel}} R_{\mathrm{tgt}}$)"),
        plt.Line2D([0], [0], color="#16A34A", marker="+", linestyle="None", markersize=8, markeredgewidth=2.0, label=r"圆碟几何中心 $\mathbf{c}_{\mathrm{tgt}}$"),
        plt.Line2D([0], [0], color="#DC2626", marker="o", linestyle="None", markersize=6.5, label=r"水壶掩膜质心 $\mathbf{c}_{\mathrm{src}}(t)$"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=4,
        fontsize=8.6,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        bbox_to_anchor=(0.66, -0.02),
    )

    fig.subplots_adjust(left=0.055, right=0.988, top=0.90, bottom=0.16)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight")
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    main()
