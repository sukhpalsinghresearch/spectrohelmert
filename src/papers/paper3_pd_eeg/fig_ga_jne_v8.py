"""Standalone IOP JNE v8 Graphical Abstract (GA_SpectroHelmert_JNE.png / .pdf).

Updated strictly from verified v8 audit JSONs (`results/paper3_pd_eeg/v8/`):
  - Rank 2.79 / 17 (tie-preserving full-precision Friedman p=4.93e-24)
  - <= 8.92e-16 swap error; 0/312 post-Helmert Tyler failures (312/312 pre-Helmert)
  - Unique-subject Hjorth trend (n=6, p=0.076)
  - Raw aperiodic ICC 0.83-0.91 (centered ApOff(c) 0.44-0.55)
  - 4G-Mondrian gap 0.0-1.0 pp; LOSO EC OOD AUROC 0.690 (14-17% flagged)
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon

PAL = {
    "bg": "#F8FAFC",
    "card": "#FFFFFF",
    "navy": "#13294B",
    "blue": "#0F4D92",
    "blue_lt": "#E8F1FA",
    "teal": "#006D5B",
    "teal_lt": "#E6F4F1",
    "orange": "#C85A00",
    "orange_lt": "#FDF0E4",
    "purple": "#5E377A",
    "purple_lt": "#F1EBF6",
    "border": "#CBD5E1",
    "text": "#1E293B",
    "muted": "#475569",
}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})


def rbox(ax, x, y, w, h, fc="#FFFFFF", ec="#CBD5E1", lw=1.1, r=0.018, z=2):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.004,rounding_size={r}",
                       facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z)
    ax.add_patch(p)
    return p


def arrow(ax, x0, y0, x1, y1, color="#475569", lw=1.6, z=4, head=11):
    a = FancyArrowPatch((x0, y0), (x1, y1),
                        arrowstyle=f"-|>,head_length={head*0.55},head_width={head*0.32}",
                        color=color, linewidth=lw, zorder=z)
    ax.add_patch(a)


def draw_head_icon(ax, cx, cy, rx, ry, ref_xy, col):
    th = np.linspace(0, 2 * np.pi, 100)
    nose = Polygon([(cx - rx * 0.16, cy + ry * 0.96), (cx, cy + ry * 1.24), (cx + rx * 0.16, cy + ry * 0.96)],
                   closed=True, facecolor="#FFFFFF", edgecolor=col, lw=1.1, zorder=4)
    ax.add_patch(nose)
    ax.fill(cx + rx * np.cos(th), cy + ry * np.sin(th), color="#FFFFFF", zorder=4)
    ax.plot(cx + rx * np.cos(th), cy + ry * np.sin(th), color=col, lw=1.3, zorder=5)
    for dx, dy in [(0, 0.55), (-0.42, 0.35), (0.42, 0.35), (-0.55, 0.0), (0, 0.0), (0.55, 0.0), (-0.42, -0.35), (0.42, -0.35), (0, -0.58)]:
        ax.scatter(cx + dx * rx, cy + dy * ry, s=5.5, color="#94A3B8", zorder=6)
    for rdx, rdy in ref_xy:
        ax.scatter(cx + rdx * rx, cy + rdy * ry, s=26, color=PAL["orange"], edgecolor="#FFFFFF", lw=0.7, zorder=7)


def draw_spectral_icon(ax, x, y, w, h, col):
    xs = np.linspace(0, 1, 120)
    bg = 0.78 * np.exp(-2.1 * xs) + 0.10
    peaks = 0.22 * np.exp(-((xs - 0.30) / 0.065) ** 2) + 0.14 * np.exp(-((xs - 0.58) / 0.08) ** 2)
    ax.plot(x + xs * w, y + bg * h, color="#64748B", lw=1.35, ls="--", zorder=5)
    ax.fill_between(x + xs * w, y + bg * h, y + (bg + peaks) * h, color=col, alpha=0.22, zorder=4)
    ax.plot(x + xs * w, y + (bg + peaks) * h, color=col, lw=1.7, zorder=6)
    ax.plot([x, x + w], [y + 0.03 * h, y + 0.03 * h], color=PAL["muted"], lw=0.7, zorder=4)
    ax.plot([x, x], [y + 0.03 * h, y + 0.92 * h], color=PAL["muted"], lw=0.7, zorder=4)


def draw_manifold_icon(ax, cx, cy, rx, ry, col):
    u = np.linspace(-1, 1, 80)
    ax.plot(cx + u * rx, cy + ry * (0.28 - 0.35 * u ** 2), color=col, lw=0.85, alpha=0.45, zorder=4)
    ax.plot(cx + u * rx, cy + ry * (-0.52 - 0.25 * u ** 2), color=col, lw=1.25, zorder=5)
    xs = np.concatenate([cx + u * rx, (cx + u * rx)[::-1]])
    ys = np.concatenate([cy + ry * (0.28 - 0.35 * u ** 2), cy + ry * (-0.52 - 0.25 * u ** 2)[::-1]])
    ax.fill(xs, ys, color=col, alpha=0.14, zorder=3)
    ax.scatter([cx - 0.48 * rx, cx + 0.42 * rx], [cy - 0.16 * ry, cy - 0.08 * ry], s=26, color=PAL["orange"], zorder=6)
    ax.annotate("", xy=(cx + 0.40 * rx, cy - 0.08 * ry), xytext=(cx - 0.46 * rx, cy - 0.16 * ry),
                arrowprops=dict(arrowstyle="-|>", color=col, lw=1.35, connectionstyle="arc3,rad=-0.22"), zorder=6)


def draw_conformal_icon(ax, x, y, w, h, col):
    xs = np.linspace(0, 1, 100)
    ax.fill_between(x + xs * w, y + (0.22 + 0.45 * xs - 0.08) * h, y + (0.22 + 0.45 * xs + 0.12) * h,
                    color=col, alpha=0.22, zorder=4)
    ax.plot(x + xs * w, y + (0.22 + 0.45 * xs) * h, color=col, lw=1.55, zorder=5)
    ax.plot([x, x + w], [y + 0.05 * h, y + 0.05 * h], color=PAL["muted"], lw=0.7, zorder=4)
    ax.plot([x, x], [y + 0.05 * h, y + 0.90 * h], color=PAL["muted"], lw=0.7, zorder=4)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate standalone IOP JNE v8 Graphical Abstract.")
    default_root = Path(__file__).resolve().parents[3]
    parser.add_argument("--out-dir", type=Path, default=default_root / "manuscript" / "paper3_jne_v8" / "graphical_abstract")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(8.0, 4.5), facecolor=PAL["bg"])
    ax = fig.add_axes([0, 0, 1, 1], facecolor=PAL["bg"])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    rbox(ax, 0.015, 0.880, 0.970, 0.098, fc=PAL["navy"], ec=PAL["navy"], lw=0, r=0.014, z=1)
    ax.text(0.032, 0.946, "SpectroHelmert & FP-CSW: Reference-Invariant Cross-Site Parkinson's Resting-EEG Auditing",
            fontsize=11.0, fontweight="bold", color="#FFFFFF", va="center")
    ax.text(0.032, 0.903, "287 participants  |  312 recordings  |  3 CC0 OpenNeuro cohorts  |  Zero subject overlap  |  Journal of Neural Engineering",
            fontsize=7.7, color="#CBD5E1", va="center")

    ax.text(0.155, 0.822, "1. INCOMPATIBLE SITES", fontsize=7.8, fontweight="bold", color=PAL["navy"], ha="center")
    ax.text(0.502, 0.822, "2. SPECTROHELMERT & FP-CSW", fontsize=7.8, fontweight="bold", color=PAL["navy"], ha="center")
    ax.text(0.840, 0.822, "3. VERIFIED OUTCOMES", fontsize=7.8, fontweight="bold", color=PAL["navy"], ha="center")

    for iy, title, sub1, sub2, ref_pts, col, bg in [
        (0.578, "Iowa Train  (ds004584)", "N = 149  |  100 PD, 49 HC", "61-ch  Pz-ref  |  EO  |  8-fold", [(0, -0.35)], PAL["blue"], PAL["blue_lt"]),
        (0.346, "UNM Frozen  (ds003490)", "N = 50 (75 ses)  |  ON & OFF", "61-ch  CPz-ref  |  EO/EC + Accel.", [(0, -0.18)], PAL["teal"], PAL["teal_lt"]),
        (0.114, "AHEPA OOD  (ds004504)", "N = 88  |  AD, FTD, CN", "19-ch  A1-A2  |  EC  |  Open-set", [(-0.82, -0.10), (0.82, -0.10)], PAL["purple"], PAL["purple_lt"]),
    ]:
        rbox(ax, 0.025, iy, 0.268, 0.190, fc=PAL["card"], ec=col, lw=1.25, r=0.016, z=2)
        rbox(ax, 0.036, iy + 0.026, 0.088, 0.138, fc=bg, ec=col, lw=0.75, r=0.012, z=3)
        draw_head_icon(ax, 0.080, iy + 0.091, 0.031, 0.049, ref_pts, col)
        ax.text(0.136, iy + 0.134, title, fontsize=7.6, fontweight="bold", color=PAL["navy"], va="center")
        ax.text(0.136, iy + 0.091, sub1, fontsize=6.7, color=PAL["text"], va="center")
        ax.text(0.136, iy + 0.052, sub2, fontsize=6.5, color=PAL["muted"], va="center")

    arrow(ax, 0.296, 0.673, 0.330, 0.642, color=PAL["blue"], lw=1.5)
    arrow(ax, 0.296, 0.441, 0.330, 0.441, color=PAL["teal"], lw=1.5)
    arrow(ax, 0.296, 0.209, 0.330, 0.238, color=PAL["purple"], lw=1.5)

    rbox(ax, 0.332, 0.562, 0.342, 0.206, fc=PAL["card"], ec=PAL["blue"], lw=1.3, r=0.016, z=2)
    rbox(ax, 0.344, 0.586, 0.096, 0.158, fc=PAL["blue_lt"], ec=PAL["blue"], lw=0.75, r=0.012, z=3)
    draw_spectral_icon(ax, 0.352, 0.602, 0.080, 0.126, PAL["blue"])
    ax.text(0.454, 0.728, "Stream 1: PartCoh-LogFOOOF", fontsize=7.7, fontweight="bold", color=PAL["navy"], va="center")
    ax.text(0.454, 0.684, "2-45 Hz shift-invariant 1/f + peaks", fontsize=6.7, color=PAL["text"], va="center")
    ax.text(0.454, 0.646, "PARCOR priors + 200-surr. tremor", fontsize=6.7, color=PAL["blue"], va="center")
    ax.text(0.454, 0.608, "Joint 2-Gaussian check (rho = 0.788)", fontsize=6.5, color=PAL["muted"], va="center")

    rbox(ax, 0.332, 0.360, 0.342, 0.172, fc=PAL["card"], ec=PAL["teal"], lw=1.3, r=0.016, z=2)
    rbox(ax, 0.344, 0.376, 0.096, 0.140, fc=PAL["teal_lt"], ec=PAL["teal"], lw=0.75, r=0.012, z=3)
    draw_manifold_icon(ax, 0.392, 0.440, 0.048, 0.068, PAL["teal"])
    ax.text(0.454, 0.494, "Stream 2: Helmert-BuresEEG (fp64)", fontsize=7.7, fontweight="bold", color=PAL["navy"], va="center")
    ax.text(0.454, 0.452, "Project-first orthonormal Helmert Q", fontsize=6.7, color=PAL["text"], va="center")
    ax.text(0.454, 0.415, "6-band Huber SPD + BW transport", fontsize=6.7, color=PAL["teal"], va="center")
    ax.text(0.454, 0.382, "Zero-label cross-site alignment", fontsize=6.5, color=PAL["muted"], va="center")

    rbox(ax, 0.332, 0.114, 0.342, 0.212, fc=PAL["card"], ec=PAL["orange"], lw=1.3, r=0.016, z=2)
    rbox(ax, 0.344, 0.142, 0.096, 0.156, fc=PAL["orange_lt"], ec=PAL["orange"], lw=0.75, r=0.012, z=3)
    draw_conformal_icon(ax, 0.352, 0.156, 0.080, 0.128, PAL["orange"])
    ax.text(0.454, 0.268, "Balanced Fusion & FP-CSW Gate", fontsize=7.7, fontweight="bold", color=PAL["navy"], va="center")
    ax.text(0.454, 0.224, "Balanced NLL (tau = 0.50 default)", fontsize=6.7, color=PAL["text"], va="center")
    ax.text(0.454, 0.184, r"Equal-$z$ fusion, $T \geq 1$, Mondrian CV+", fontsize=6.7, color=PAL["orange"], va="center")
    ax.text(0.454, 0.148, "4G-Mondrian parity & open-set audit", fontsize=6.7, color=PAL["muted"], va="center")

    arrow(ax, 0.490, 0.560, 0.490, 0.534, color=PAL["navy"], lw=1.1, head=8)
    arrow(ax, 0.490, 0.358, 0.490, 0.330, color=PAL["navy"], lw=1.1, head=8)
    arrow(ax, 0.676, 0.640, 0.702, 0.678, color=PAL["navy"], lw=1.55)
    arrow(ax, 0.676, 0.460, 0.702, 0.515, color=PAL["teal"], lw=1.55)
    arrow(ax, 0.676, 0.285, 0.702, 0.350, color=PAL["orange"], lw=1.55)
    arrow(ax, 0.676, 0.195, 0.702, 0.188, color=PAL["purple"], lw=1.55)

    for oy, klabel, big, sub, col in [
        (0.606, "EXACT REFERENCE INVARIANCE", r"$\leq 8.92 \times 10^{-16}$ swap error", "0/312 post-Helmert Tyler failures (312/312 pre)", PAL["navy"]),
        (0.442, "FROZEN CROSS-SITE RANKING", "Rank 2.79 / 17 models", "74.5% BalAcc; EC-OFF AUROC 0.814 (AIRM 0.842)", PAL["teal"]),
        (0.278, "TREMOR & ON/OFF RELIABILITY", "Hjorth trend (n=6, p=0.076)", "Raw 1/f ICC 0.83-0.91; P3 EC 0.842 (ApOff(c) 0.44)", PAL["orange"]),
        (0.114, "FAIRNESS & OPEN-SET AUDIT", "4G-Mondrian gap 0.0-1.0 pp", "Zero AUROC loss; OOD AUROC 0.690 (14-17% flag)", PAL["purple"]),
    ]:
        rbox(ax, 0.704, oy, 0.271, 0.146, fc=PAL["card"], ec=col, lw=1.2, r=0.013, z=2)
        rbox(ax, 0.704, oy + 0.008, 0.009, 0.130, fc=col, ec=col, lw=0, r=0.003, z=3)
        ax.text(0.726, oy + 0.110, klabel, fontsize=6.4, fontweight="bold", color=col, va="center")
        ax.text(0.726, oy + 0.070, big, fontsize=8.3, fontweight="bold", color=PAL["navy"], va="center")
        ax.text(0.726, oy + 0.032, sub, fontsize=6.0, color=PAL["muted"], va="center")

    ax.plot([0.03, 0.97], [0.042, 0.042], color=PAL["border"], lw=0.75, zorder=2)
    ax.text(0.50, 0.022, "Singh, Pannu & Saini (2026)  |  Public CC0 OpenNeuro data (ds004584, ds003490, ds004504)  |  MIT-licensed reproducible pipeline",
            fontsize=6.9, color=PAL["muted"], ha="center", va="center")

    fig.savefig(args.out_dir / "GA_SpectroHelmert_JNE.pdf", dpi=300)
    fig.savefig(args.out_dir / "GA_SpectroHelmert_JNE.png", dpi=300)
    plt.close(fig)
    print(f"[SAVED] {args.out_dir / 'GA_SpectroHelmert_JNE.png'}")


if __name__ == "__main__":
    main()
