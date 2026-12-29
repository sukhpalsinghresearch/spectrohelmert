"""Figure 1 (v10) — Clean Publication-Grade Methodology Overview (figures4papers House Style)
+ Synced Editable Draw.io Source for Journal of Neural Engineering (JNE).

Design principles (explicitly eliminating the "AI infographic/dashboard" aesthetic):
  - Pure white canvas (#FFFFFF), thin hairline row dividers (#CBD5E1), zero pastel swimlanes,
    zero dark title/footer banners, zero solid saturated card header bars, zero dashed cages.
  - figures4papers semantic palette:
      #0F4D92 (primary blue: Stream 1 / proposed)
      #3775BA (secondary blue)
      #42949E (teal: Stream 2 / geometry)
      #8BCF8B / #DDF3DE (soft green: QC pass / positive)
      #B64342 / #F6CFCB (contrast red: tremor / comparator)
      #4D4D4D / #767676 / #E5E7EB (neutral borders & labels)
  - Exact 1:1 JNE double-column width (7.16 x 4.05 in), Times New Roman + STIX math,
    readable font sizes (>= 5.4-8.0 pt at print width), vector PDF + 600 DPI PNG.
  - All numbers synced strictly with verified v9 outputs.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Tuple
import xml.sax.saxutils as sax

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import (
    Circle,
    Ellipse,
    FancyArrowPatch,
    FancyBboxPatch,
    Polygon,
    Rectangle,
)
import numpy as np
import pandas as pd
from scipy.interpolate import griddata

REPO_ROOT = Path(__file__).resolve().parents[3]
CKPT_DIR = REPO_ROOT / "checkpoints" / "paper3_pd_eeg"
OUT_DIR = REPO_ROOT / "manuscript" / "paper3_jne_v10" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# figures4papers semantic palette
C_BLUE = "#0F4D92"
C_BLUE_SEC = "#3775BA"
C_BLUE_TINT = "#F1F5FA"
C_TEAL = "#42949E"
C_TEAL_TINT = "#F1F8F8"
C_GREEN_FILL = "#DDF3DE"
C_GREEN_EDGE = "#4E9A51"
C_RED = "#B64342"
C_RED_TINT = "#FDF3F2"
C_NAVY = "#1F2937"
C_DARK = "#272727"
C_MID = "#4D4D4D"
C_MUTED = "#6B7280"
C_RULE = "#CBD5E1"
C_EDGE = "#94A3B8"
C_GOLD = "#C58B00"

CH_XY = {
    "Fp1": (-0.28, 0.85), "Fp2": (0.28, 0.85),
    "AF7": (-0.54, 0.69), "AF3": (-0.29, 0.68), "AFz": (0.00, 0.68), "AF4": (0.29, 0.68), "AF8": (0.54, 0.69),
    "F7": (-0.72, 0.45), "F5": (-0.55, 0.45), "F3": (-0.37, 0.45), "F1": (-0.19, 0.46), "Fz": (0.00, 0.46),
    "F2": (0.19, 0.46), "F4": (0.37, 0.45), "F6": (0.55, 0.45), "F8": (0.72, 0.45),
    "FT7": (-0.82, 0.21), "FC5": (-0.64, 0.22), "FC3": (-0.43, 0.23), "FC1": (-0.21, 0.23), "FCz": (0.00, 0.23),
    "FC2": (0.21, 0.23), "FC4": (0.43, 0.23), "FC6": (0.64, 0.22), "FT8": (0.82, 0.21), "FT10": (0.93, 0.14),
    "T7": (-0.86, 0.00), "C5": (-0.66, 0.00), "C3": (-0.44, 0.00), "C1": (-0.22, 0.00), "Cz": (0.00, 0.00),
    "C2": (0.22, 0.00), "C4": (0.44, 0.00), "C6": (0.66, 0.00), "T8": (0.86, 0.00),
    "TP9": (-0.94, -0.22), "TP7": (-0.82, -0.22), "CP5": (-0.64, -0.22), "CP3": (-0.43, -0.22), "CP1": (-0.21, -0.22),
    "CPz": (0.00, -0.22), "CP2": (0.21, -0.22), "CP4": (0.43, -0.22), "CP6": (0.64, -0.22), "TP8": (0.82, -0.22), "TP10": (0.94, -0.22),
    "P7": (-0.72, -0.45), "P5": (-0.55, -0.45), "P3": (-0.37, -0.45), "P1": (-0.19, -0.46), "Pz": (0.00, -0.46),
    "P2": (0.19, -0.46), "P4": (0.37, -0.45), "P6": (0.55, -0.45), "P8": (0.72, -0.45),
    "PO7": (-0.52, -0.68), "POz": (0.00, -0.68), "PO8": (0.52, -0.68),
    "O1": (-0.27, -0.84), "Oz": (0.00, -0.86), "O2": (0.27, -0.84),
}


def _apply_rc() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 6.4,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def _card(ax, x, y, w, h, fc="#FFFFFF", ec=C_EDGE, lw=0.65, rad=0.45, stripe=None, stripe_w=0.65, zorder=2):
    """Minimal pure-white card with optional crisp left-edge semantic accent stripe."""
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={rad}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder,
    ))
    if stripe:
        ax.add_patch(Rectangle(
            (x, y + rad * 0.4), stripe_w, h - rad * 0.8,
            facecolor=stripe, edgecolor="none", zorder=zorder + 1,
        ))


def _arr(ax, p0: Tuple[float, float], p1: Tuple[float, float], col=C_MID, lw=0.82, rad=0.0, ls="-", hl=2.6, hw=1.5, zorder=8):
    ax.add_patch(FancyArrowPatch(
        p0, p1,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle=f"-|>,head_length={hl},head_width={hw}",
        shrinkA=0.0, shrinkB=0.0, color=col, linewidth=lw, linestyle=ls, zorder=zorder,
    ))


def _load_real_iowa():
    with open(CKPT_DIR / "v2_features_iowa_EO_P1.pkl", "rb") as f:
        fi = pickle.load(f)
    chs = json.loads((CKPT_DIR / "v2_common_61_channels.json").read_text())
    df_i = pd.read_csv(CKPT_DIR / "v2_manifest_iowa.csv")
    y_i = df_i["label"].to_numpy(dtype=int)

    freqs = np.asarray(fi[0]["freqs"], dtype=np.float64)
    ep = np.asarray(fi[0]["eeg_epochs_125hz"][0], dtype=np.float64)
    psds = np.stack([np.asarray(it["log_psd_61"], dtype=np.float64) for it in fi], axis=0)
    psds_mean = np.mean(psds, axis=1)
    psds_c = psds_mean - np.mean(psds_mean, axis=1, keepdims=True)
    psd_hc = np.mean(psds_c[y_i == 0], axis=0)
    psd_pd = np.mean(psds_c[y_i == 1], axis=0)

    idx_th = (freqs >= 4.0) & (freqs <= 8.0)
    idx_al = (freqs >= 8.0) & (freqs <= 13.0)
    ch_c = psds - np.mean(psds, axis=(1, 2), keepdims=True)
    slow_ratio = np.mean(ch_c[:, :, idx_th], axis=2) - np.mean(ch_c[:, :, idx_al], axis=2)
    topo_diff = np.mean(slow_ratio[y_i == 1], axis=0) - np.mean(slow_ratio[y_i == 0], axis=0)

    C_full = np.asarray(fi[0]["C_broad"], dtype=np.float64)
    sd = np.sqrt(np.maximum(np.diag(C_full), 1e-12))
    corr_full = C_full / np.outer(sd, sd)
    corr_mini = corr_full[::4, ::4][:12, :12]
    return freqs, psd_hc, psd_pd, ep, chs, topo_diff, corr_mini


def _draw_head_icon(ax, cx, cy, r=3.95):
    ax.add_patch(Ellipse((cx - r * 1.03, cy - r * 0.04), r * 0.22, r * 0.54,
                         fc="#F3F4F6", ec=C_DARK, lw=0.58, zorder=4))
    ax.add_patch(Ellipse((cx + r * 1.03, cy - r * 0.04), r * 0.22, r * 0.54,
                         fc="#F3F4F6", ec=C_DARK, lw=0.58, zorder=4))
    nose = Polygon([(cx - r * 0.15, cy + r * 0.96), (cx, cy + r * 1.22), (cx + r * 0.15, cy + r * 0.96)],
                   closed=True, fc="#F3F4F6", ec=C_DARK, lw=0.58, zorder=4)
    ax.add_patch(nose)
    ax.add_patch(Circle((cx, cy), r, fc="#FFFFFF", ec=C_DARK, lw=0.72, zorder=5))
    ax.add_patch(Circle((cx, cy), r * 0.55, fc="none", ec="#CBD5E1", lw=0.4, ls=":", zorder=5))
    ax.plot([cx - r * 0.90, cx + r * 0.90], [cy, cy], color="#CBD5E1", lw=0.4, ls=":", zorder=5)
    ax.plot([cx, cx], [cy - r * 0.90, cy + r * 0.90], color="#CBD5E1", lw=0.4, ls=":", zorder=5)
    for nm, (px, py) in [("Fz", (0, 0.46)), ("Cz", (0, 0)), ("C3", (-0.44, 0)), ("C4", (0.44, 0)),
                         ("F3", (-0.37, 0.45)), ("F4", (0.37, 0.45)), ("P3", (-0.37, -0.45)), ("P4", (0.37, -0.45)),
                         ("O1", (-0.27, -0.80)), ("O2", (0.27, -0.80)), ("T7", (-0.80, 0)), ("T8", (0.80, 0))]:
        col = C_TEAL if nm in ("C3", "C4") else "#64748B"
        sz = 1.6 if nm in ("C3", "C4") else 0.85
        ax.plot(cx + px * r, cy + py * r, "o", ms=sz, color=col, zorder=6)
    ax.plot(cx, cy - 0.46 * r, "s", ms=2.3, color=C_BLUE, mec="white", mew=0.25, zorder=7)
    ax.plot(cx, cy - 0.22 * r, "^", ms=2.6, color=C_RED, mec="white", mew=0.25, zorder=7)
    ax.plot(cx - 0.88 * r, cy - 0.22 * r, "D", ms=2.0, color=C_MID, mec="white", mew=0.25, zorder=7)
    ax.plot(cx + 0.88 * r, cy - 0.22 * r, "D", ms=2.0, color=C_MID, mec="white", mew=0.25, zorder=7)


def _draw_accel_icon(ax, cx, cy, s=2.2):
    ax.add_patch(FancyBboxPatch((cx - 1.9, cy - 1.15), 3.8, 2.3,
                                boxstyle="round,pad=0,rounding_size=0.35",
                                fc="#FFFFFF", ec=C_DARK, lw=0.62, zorder=5))
    ax.text(cx, cy, "ACC", ha="center", va="center", fontsize=3.9, fontweight="bold", color=C_DARK, zorder=6)
    _arr(ax, (cx + 1.9, cy), (cx + 1.9 + s, cy), col=C_RED, lw=0.72, hl=1.8, hw=1.1, zorder=7)
    _arr(ax, (cx, cy + 1.15), (cx, cy + 1.15 + s * 0.85), col=C_TEAL, lw=0.72, hl=1.8, hw=1.1, zorder=7)
    _arr(ax, (cx - 1.65, cy - 0.9), (cx - 1.65 - s * 0.58, cy - 0.9 - s * 0.46), col=C_BLUE, lw=0.72, hl=1.8, hw=1.1, zorder=7)
    ax.text(cx + 2.15 + s, cy, "x", ha="left", va="center", fontsize=4.3, color=C_RED, fontweight="bold", zorder=7)
    ax.text(cx + 0.45, cy + 1.35 + s * 0.85, "y", ha="left", va="center", fontsize=4.3, color=C_TEAL, fontweight="bold", zorder=7)
    ax.text(cx - 2.1 - s * 0.58, cy - 0.95 - s * 0.46, "z", ha="right", va="center", fontsize=4.3, color=C_BLUE, fontweight="bold", zorder=7)


def _draw_topo_inset(fig, bbox_fig, chs, topo_diff):
    iax = fig.add_axes(bbox_fig)
    xs, ys, vs = [], [], []
    for i, ch in enumerate(chs):
        if ch in CH_XY:
            xs.append(CH_XY[ch][0])
            ys.append(CH_XY[ch][1])
            vs.append(topo_diff[i])
    xs, ys, vs = np.asarray(xs), np.asarray(ys), np.asarray(vs)
    gx, gy = np.meshgrid(np.linspace(-0.98, 0.98, 80), np.linspace(-0.98, 0.98, 80))
    gz = griddata((xs, ys), vs, (gx, gy), method="cubic", fill_value=np.nan)
    gz[(gx ** 2 + gy ** 2) > 0.98 ** 2] = np.nan
    vlim = float(np.nanpercentile(np.abs(gz), 96)) if np.any(np.isfinite(gz)) else 0.1
    iax.contourf(gx, gy, gz, levels=12, cmap="RdBu_r", vmin=-vlim, vmax=vlim, extend="both")
    iax.contour(gx, gy, gz, levels=4, colors="#374151", linewidths=0.25, alpha=0.45)
    th = np.linspace(0, 2 * np.pi, 100)
    iax.plot(0.98 * np.cos(th), 0.98 * np.sin(th), color=C_DARK, lw=0.7)
    iax.plot([-0.14, 0, 0.14], [0.97, 1.14, 0.97], color=C_DARK, lw=0.65)
    iax.plot(xs, ys, ".", ms=0.95, color="#111827", alpha=0.45)
    for ch, col in (("C3", C_TEAL), ("C4", C_TEAL), ("Pz", C_BLUE), ("CPz", C_RED)):
        if ch in CH_XY:
            iax.plot(CH_XY[ch][0], CH_XY[ch][1], "o", ms=2.1, color=col, mec="white", mew=0.25)
    iax.set_xlim(-1.10, 1.10)
    iax.set_ylim(-1.06, 1.22)
    iax.set_aspect("equal")
    iax.axis("off")


def generate_fig1_v10() -> None:
    _apply_rc()
    freqs, psd_hc, psd_pd, ep, chs, topo_diff, corr_mini = _load_real_iowa()

    W_IN, H_IN = 7.16, 4.05
    fig = plt.figure(figsize=(W_IN, H_IN), facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="white")
    LW, LH = 100.0, 56.56
    ax.set_xlim(0, LW)
    ax.set_ylim(0, LH)
    ax.axis("off")

    # Subtle neutral horizontal hairline dividers separating rows (a), (b), (c)
    ax.plot([1.0, 99.0], [37.9, 37.9], color=C_RULE, lw=0.65, zorder=1)
    ax.plot([1.0, 99.0], [18.5, 18.5], color=C_RULE, lw=0.65, zorder=1)
    ax.plot([1.0, 99.0], [3.5, 3.5], color=C_RULE, lw=0.55, zorder=1)

    # Clean left panel labels (bold serif, no colored pills)
    ax.text(1.75, 53.6, "(a)", fontsize=8.4, fontweight="bold", color=C_DARK, ha="left", va="center")
    ax.text(4.8, 53.6, "Multi-site cohorts, sensor geometry, and standardized preprocessing",
            fontsize=6.5, fontweight="bold", color=C_MID, ha="left", va="center")

    ax.text(1.75, 36.1, "(b)", fontsize=8.4, fontweight="bold", color=C_DARK, ha="left", va="center")
    ax.text(4.8, 36.1, "Project-first Helmert reference invariance, dual physics streams, and equal-z fusion",
            fontsize=6.5, fontweight="bold", color=C_MID, ha="left", va="center")

    ax.text(1.75, 16.7, "(c)", fontsize=8.4, fontweight="bold", color=C_DARK, ha="left", va="center")
    ax.text(4.8, 16.7, "Frozen external shift, raw-waveform tremor partialization, and reliability audit",
            fontsize=6.5, fontweight="bold", color=C_MID, ha="left", va="center")

    # =========================================================================
    # ROW (a): y = 39.2 .. 52.0
    # =========================================================================
    # Card A1: Cohorts, Cap, 3-axis Accel, QC Funnel
    _card(ax, 1.8, 39.2, 30.2, 12.6, fc="#FFFFFF", ec=C_EDGE, lw=0.65)
    _draw_head_icon(ax, 7.6, 46.2, r=3.85)
    ax.plot(3.1, 40.9, "s", ms=2.1, color=C_BLUE, zorder=6)
    ax.text(3.85, 40.9, r"$P_z$", fontsize=4.8, va="center", color=C_DARK)
    ax.plot(6.0, 40.9, "^", ms=2.4, color=C_RED, zorder=6)
    ax.text(6.8, 40.9, r"$CP_z$", fontsize=4.8, va="center", color=C_DARK)
    ax.plot(9.9, 40.9, "D", ms=1.9, color=C_MID, zorder=6)
    ax.text(10.65, 40.9, r"$A_1A_2$", fontsize=4.6, va="center", color=C_DARK)

    _draw_accel_icon(ax, 16.1, 46.4, s=2.15)
    ax.text(16.1, 41.6, "3-axis hand\naccel (UNM)", ha="center", va="center", fontsize=4.5, color=C_MID, linespacing=1.12)

    # Clean QC funnel (muted fills + crisp dark outlines)
    fx0, fw_top = 21.1, 9.7
    ax.add_patch(Polygon([(fx0, 50.4), (fx0 + fw_top, 50.4), (fx0 + fw_top - 0.85, 47.6), (fx0 + 0.85, 47.6)],
                         closed=True, fc=C_BLUE_TINT, ec=C_BLUE, lw=0.58, zorder=4))
    ax.text(fx0 + fw_top / 2, 49.0, "6 OpenNeuro", ha="center", va="center", fontsize=4.5, fontweight="bold", color=C_BLUE, zorder=5)
    ax.add_patch(Polygon([(fx0 + 0.85, 47.3), (fx0 + fw_top - 0.85, 47.3), (fx0 + fw_top - 1.65, 44.6), (fx0 + 1.65, 44.6)],
                         closed=True, fc=C_RED_TINT, ec=C_RED, lw=0.58, zorder=4))
    ax.text(fx0 + fw_top / 2, 45.95, "Excl. 3*", ha="center", va="center", fontsize=4.5, fontweight="bold", color=C_RED, zorder=5)
    ax.add_patch(Polygon([(fx0 + 1.65, 44.3), (fx0 + fw_top - 1.65, 44.3), (fx0 + fw_top - 1.65, 40.5), (fx0 + 1.65, 40.5)],
                         closed=True, fc=C_GREEN_FILL, ec=C_GREEN_EDGE, lw=0.58, zorder=4))
    ax.text(fx0 + fw_top / 2, 42.4, "3 CC0\nN = 287\n0 overlap", ha="center", va="center",
            fontsize=4.35, fontweight="bold", color=C_DARK, linespacing=1.1, zorder=5)

    # Card A2: Real Iowa Waveform + P1/P2/P3 Arms
    _card(ax, 33.8, 39.2, 33.4, 12.6, fc="#FFFFFF", ec=C_EDGE, lw=0.65)
    idx_c3 = chs.index("C3") if "C3" in chs else 8
    idx_cz = chs.index("Cz") if "Cz" in chs else 18
    t_w = np.linspace(0, 2.0, 250)
    raw_sig = (ep[idx_c3, :250] - np.mean(ep[idx_c3, :250])) / (np.std(ep[idx_c3, :250]) + 1e-9)
    clean_sig = (ep[idx_cz, :250] - np.mean(ep[idx_cz, :250])) / (np.std(ep[idx_cz, :250]) + 1e-9)

    w_ax = fig.add_axes([0.349, 0.724, 0.155, 0.155])
    w_ax.plot(t_w, raw_sig + 2.0, color=C_BLUE, lw=0.6)
    w_ax.plot(t_w, clean_sig - 1.8, color=C_TEAL, lw=0.6)
    w_ax.set_xlim(0, 2.0)
    w_ax.set_ylim(-4.9, 5.4)
    w_ax.set_xticks([0, 1, 2])
    w_ax.set_xticklabels(["0", "1", "2 s"], fontsize=4.6, color=C_MID)
    w_ax.set_yticks([])
    for sp in ("top", "right", "left"):
        w_ax.spines[sp].set_visible(False)
    w_ax.spines["bottom"].set_linewidth(0.55)
    w_ax.spines["bottom"].set_color(C_DARK)
    w_ax.tick_params(length=1.8, pad=1.0)
    w_ax.set_title("Iowa ds004584 EO (real)", fontsize=4.9, pad=2.0, color=C_DARK, fontweight="bold")
    w_ax.text(0.02, 0.90, "C3", transform=w_ax.transAxes, fontsize=4.5, color=C_BLUE, fontweight="bold")
    w_ax.text(0.02, 0.12, "Cz", transform=w_ax.transAxes, fontsize=4.5, color=C_TEAL, fontweight="bold")

    ax.text(58.8, 50.2, "Standardized Cleaning Arms", ha="center", va="center",
            fontsize=4.95, fontweight="bold", color=C_DARK)
    for ay, tag, desc, ec, fc in [
        (46.7, "P1", "Minimal BPF + Notch", C_BLUE, C_BLUE_TINT),
        (43.5, "P2", "Autoreject Epochs", C_TEAL, C_TEAL_TINT),
        (40.3, "P3", "AR + ICLabel (Rank)", C_MID, "#F3F4F6"),
    ]:
        _card(ax, 51.3, ay, 14.9, 2.55, fc=fc, ec=ec, lw=0.6, rad=0.35, zorder=4)
        ax.text(52.75, ay + 1.28, tag, ha="center", va="center", fontsize=5.0, fontweight="bold", color=ec, zorder=5)
        ax.text(59.75, ay + 1.28, desc, ha="center", va="center", fontsize=4.7, color=C_DARK, zorder=5)

    # Card A3: Real 61-Ch Topo + 8-Fold CV Schematic
    _card(ax, 69.0, 39.2, 29.2, 12.6, fc="#FFFFFF", ec=C_EDGE, lw=0.65)
    _draw_topo_inset(fig, [0.697, 0.718, 0.104, 0.168], chs, topo_diff)
    ax.text(74.9, 40.25, r"PD$-$HC ($\theta-\alpha$)", ha="center", va="center",
            fontsize=4.75, color=C_DARK, fontweight="bold")

    ax.text(89.2, 49.4, "8-Fold Disjoint CV", ha="center", va="center",
            fontsize=5.05, fontweight="bold", color=C_DARK)
    ax.text(89.2, 47.6, r"Stratified: PD/HC, MoCA$\geq$26", ha="center", va="center",
            fontsize=4.4, color=C_MUTED)
    bx0, by0, bw, bh = 81.9, 42.6, 1.56, 0.90
    for r in range(3):
        for c in range(8):
            fc = C_RED if c == r else C_BLUE_SEC
            ax.add_patch(Rectangle((bx0 + c * (bw + 0.25), by0 + (2 - r) * (bh + 0.34)),
                                   bw, bh, facecolor=fc, edgecolor="white", lw=0.35, zorder=5))
    ax.text(89.2, 40.9, "Train (7)  |  Val (1)  |  UNM = Frozen", ha="center", va="center",
            fontsize=4.35, color=C_MUTED)

    _arr(ax, (32.1, 45.5), (33.7, 45.5), col=C_MID, lw=0.88)
    _arr(ax, (67.3, 45.5), (68.9, 45.5), col=C_MID, lw=0.88)

    # =========================================================================
    # ROW (b): y = 19.8 .. 34.6
    # =========================================================================
    # Card B1: Training Spec + Project-First Helmert Invariance
    _card(ax, 1.8, 19.8, 30.2, 14.7, fc="#FFFFFF", ec=C_EDGE, lw=0.65, stripe=C_BLUE, stripe_w=0.62)
    ax.text(17.2, 33.1, "Iowa Train  (ds004584, CC0 v1.0.0)", ha="center", va="center",
            fontsize=5.2, fontweight="bold", color=C_BLUE)
    ax.text(17.2, 30.9, r"$N = 149$ (100 PD, 49 HC; 36.9% F) | $P_z$-ref | EO | 500 Hz",
            ha="center", va="center", fontsize=4.65, color=C_DARK)
    ax.plot([3.5, 30.7], [29.4, 29.4], color=C_RULE, lw=0.55)
    ax.text(17.2, 27.6, "Project-First Helmert Invariance", ha="center", va="center",
            fontsize=5.2, fontweight="bold", color=C_TEAL)
    ax.text(17.2, 25.0,
            r"$\tilde{\mathbf{x}}(t) = \mathbf{Q}^\top(\mathbf{x}(t) - v_{\mathrm{ref}}\mathbf{1}_C) = \mathbf{Q}^\top\mathbf{x}(t) \in \mathbb{R}^{C-1}$",
            ha="center", va="center", fontsize=4.75, color=C_DARK)
    ax.text(17.2, 21.8,
            "312 / 312 real recordings  |  0 / 312 Tyler NaNs\n"
            r"Swap err: med. $\leq 8.92\times 10^{-16}$ (unreg. 1.3–4.5$\times$ lower $\kappa$)",
            ha="center", va="center", fontsize=4.45, color=C_MID, linespacing=1.35)

    # Card B2a: Stream 1 (PartCoh-LogFOOOF)
    _card(ax, 33.8, 27.6, 33.4, 6.9, fc="#FFFFFF", ec=C_EDGE, lw=0.65, stripe=C_BLUE, stripe_w=0.62)
    ax.text(35.3, 33.0, "Stream 1: PartCoh-LogFOOOF", ha="left", va="center",
            fontsize=5.2, fontweight="bold", color=C_BLUE)
    ax.text(35.3, 30.3,
            "2–45 Hz fixed $\\log_{10}$ PSD (fp32, TF32=False)\n"
            "Scalp-cent. ApOff & HC age-resid. ApExp\n"
            "Osc. resid. + PARCOR(6) | 8-fold $\\times$ 10 seeds",
            ha="left", va="center", fontsize=4.4, color=C_DARK, linespacing=1.30)

    pax = fig.add_axes([0.517, 0.506, 0.130, 0.080])
    pax.plot(freqs, psd_hc, color=C_BLUE, lw=0.95, label="HC")
    pax.plot(freqs, psd_pd, color=C_RED, lw=0.95, label="PD")
    pax.axvspan(4, 8, color=C_GREEN_FILL, alpha=0.55, zorder=0)
    pax.axvspan(8, 13, color=C_BLUE_TINT, alpha=0.90, zorder=0)
    pax.set_xlim(2, 45)
    pax.set_xticks([2, 13, 30, 45])
    pax.set_xticklabels(["2", "13", "30", "45 Hz"], fontsize=4.3, color=C_MID)
    pax.set_yticks([])
    for sp in ("top", "right"):
        pax.spines[sp].set_visible(False)
    pax.spines["left"].set_linewidth(0.5)
    pax.spines["bottom"].set_linewidth(0.5)
    pax.spines["left"].set_color(C_DARK)
    pax.spines["bottom"].set_color(C_DARK)
    pax.tick_params(length=1.4, pad=0.8)
    pax.legend(fontsize=4.2, frameon=False, loc="upper right", handlelength=1.0, labelspacing=0.1)

    # Card B2b: Stream 2 (Helmert-BuresEEG)
    _card(ax, 33.8, 19.8, 33.4, 6.9, fc="#FFFFFF", ec=C_EDGE, lw=0.65, stripe=C_TEAL, stripe_w=0.62)
    ax.text(35.3, 25.2, "Stream 2: Helmert-BuresEEG", ha="left", va="center",
            fontsize=5.2, fontweight="bold", color=C_TEAL)
    ax.text(35.3, 22.5,
            r"Post-Helmert Huber/Tyler $\mathbf{C}_b \in \mathcal{S}_{++}^{C-1}$ (fp64)" "\n"
            "6-band SPD ($r=20$) + 5 log-energy ratios\n"
            r"BW barycenter $\mathbf{B}_{\mathrm{src}}$, $\mathbf{T}_\gamma$ ($\gamma=0.70$), 0 labels",
            ha="left", va="center", fontsize=4.4, color=C_DARK, linespacing=1.30)

    sax_spd = fig.add_axes([0.546, 0.359, 0.062, 0.072])
    sax_spd.imshow(corr_mini, cmap="YlGnBu", vmin=-0.2, vmax=1.0, aspect="auto")
    sax_spd.set_xticks([])
    sax_spd.set_yticks([])
    for sp in sax_spd.spines.values():
        sp.set_linewidth(0.6)
        sp.set_color(C_DARK)
    sax_spd.set_title(r"$\mathbf{C}_b$ (SPD)", fontsize=4.4, pad=1.2, color=C_TEAL, fontweight="bold")
    _arr(ax, (61.3, 22.8), (62.35, 22.8), col=C_TEAL, lw=0.78, hl=1.9, hw=1.2)
    ax.text(64.45, 22.8, r"$\mathbf{T}_\gamma(\mathbf{B})$" "\nBW OT", ha="center", va="center",
            fontsize=4.25, color=C_TEAL, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.20", fc=C_TEAL_TINT, ec=C_TEAL, lw=0.55))

    # Card B3: Fusion & Model Selection
    _card(ax, 69.0, 19.8, 29.2, 14.7, fc="#FFFFFF", ec=C_EDGE, lw=0.65, stripe=C_DARK, stripe_w=0.62)
    ax.text(83.9, 33.0, "Equal-z Fusion & Selection", ha="center", va="center",
            fontsize=5.2, fontweight="bold", color=C_DARK)
    ax.text(83.9, 29.9,
            r"Temp.-clamped equal-$z$ ($T \geq 1.0$, 0 wt. DoF)" "\n"
            r"$\ell_{\mathrm{eq}} = \frac{1}{2}(z_1 + z_2)$  vs. convex & entropy abl." "\n"
            "vs. RPA, TSA-AIRM, DCT & 14 baselines",
            ha="center", va="center", fontsize=4.45, color=C_MID, linespacing=1.36)

    # Three clean result metric chips (neutral border + subtle semantic top tint)
    for bx, line1, line2, ec, fc in [
        (70.5, "Rank #1", "2.79 (12 UNM)", C_BLUE, C_BLUE_TINT),
        (79.6, "Ext. BalAcc", "74.5% (82% EC-OFF)", C_TEAL, C_TEAL_TINT),
        (88.7, "Top AUROC", "0.819 / 0.842*", C_GREEN_EDGE, C_GREEN_FILL),
    ]:
        _card(ax, bx, 21.1, 8.3, 5.2, fc=fc, ec=ec, lw=0.6, rad=0.35, zorder=4)
        ax.text(bx + 4.15, 24.55, line1, ha="center", va="center", fontsize=4.45, fontweight="bold", color=ec, zorder=5)
        ax.text(bx + 4.15, 22.65, line2, ha="center", va="center", fontsize=3.80, fontweight="bold", color=C_DARK, zorder=5)
    ax.text(83.9, 20.4, "*P1 Iowa OOF 0.819  |  P3 Helmert-AIRM EC-OFF 0.842",
            ha="center", va="center", fontsize=3.8, color=C_MUTED)

    _arr(ax, (32.1, 30.2), (33.7, 30.9), col=C_BLUE, lw=0.88)
    _arr(ax, (32.1, 24.0), (33.7, 23.3), col=C_TEAL, lw=0.88)
    _arr(ax, (67.3, 30.9), (68.9, 29.0), col=C_BLUE, lw=0.88)
    _arr(ax, (67.3, 23.3), (68.9, 26.8), col=C_TEAL, lw=0.88)
    # Row (a) -> Row (b) vertical connectors
    _arr(ax, (16.9, 39.1), (16.9, 34.7), col=C_MID, lw=0.82)
    _arr(ax, (50.5, 39.1), (50.5, 34.7), col=C_MID, lw=0.82)
    _arr(ax, (83.6, 39.1), (83.6, 34.7), col=C_MID, lw=0.82)

    # =========================================================================
    # ROW (c): y = 4.9 .. 15.3
    # =========================================================================
    # Card C1: Frozen External Cohorts
    _card(ax, 1.8, 4.9, 30.2, 10.3, fc="#FFFFFF", ec=C_EDGE, lw=0.65, stripe=C_RED, stripe_w=0.62)
    ax.text(17.2, 13.7, "Frozen External Cohorts (0 Labels)", ha="center", va="center",
            fontsize=5.15, fontweight="bold", color=C_RED)
    ax.text(17.2, 10.5,
            "UNM (ds003490, CC0 v1.1.0)\n"
            r"$N = 50$ (75 ses: ON/OFF) | $CP_z$ + 3-axis Acc | EO/EC",
            ha="center", va="center", fontsize=4.4, color=C_DARK, linespacing=1.28)
    ax.plot([3.5, 30.7], [8.8, 8.8], color=C_RULE, lw=0.5)
    ax.text(17.2, 6.9,
            "AHEPA Track 2 OOD (ds004504, CC0 v1.0.8)\n"
            r"$N = 88$ (36 AD, 23 FTD, 29 CN) | 19-ch $A_1A_2$ | EC",
            ha="center", va="center", fontsize=4.35, color=C_DARK, linespacing=1.28)

    # Card C2: Tremor Partialization & Surrogates
    _card(ax, 33.8, 4.9, 33.4, 10.3, fc="#FFFFFF", ec=C_EDGE, lw=0.65, stripe=C_RED, stripe_w=0.62)
    ax.text(35.3, 13.7, "CAR + Hjorth M1 Tremor Partialization & PSI", ha="left", va="center",
            fontsize=5.0, fontweight="bold", color=C_RED)
    ax.text(35.3, 9.5,
            r"Zero-lag $\Delta_{\mathrm{ZL}}$ (Nolte) vs. Wiener $\Delta_{\mathrm{WF}}$" "\n"
            r"Tikhonov $\mathbf{S}_{AA}+\lambda\mathbf{I}_3$ ($\lambda=0.05\,\mathrm{tr}/3$)" "\n"
            "200 epoch-common-phase surrogates\n"
            r"12/12 EO $\Delta$AUROC $\geq 0$ ($p\geq 0.059$)" "\n"
            r"4 nulls: 0.025–0.050 | chirp*: 0.375",
            ha="left", va="center", fontsize=4.3, color=C_DARK, linespacing=1.32)

    bax = fig.add_axes([0.553, 0.116, 0.104, 0.092])
    bax.bar([0, 1, 2, 3, 4], [0.05, 0.05, 0.025, 0.375, 1.0],
            color=[C_TEAL, C_TEAL, C_TEAL, "#E9A6A1", C_RED],
            width=0.66, edgecolor=C_DARK, lw=0.6)
    bax.axhline(0.05, color=C_DARK, ls="--", lw=0.55)
    bax.set_ylim(0, 1.18)
    bax.set_xticks([0, 1, 2, 3, 4])
    bax.set_xticklabels(["W", "AR", "Env", "Ch*", "Cpl"], fontsize=4.1, color=C_DARK)
    bax.set_yticks([0, 0.5, 1.0])
    bax.set_yticklabels(["0", ".5", "1"], fontsize=4.0, color=C_MID)
    for sp in ("top", "right"):
        bax.spines[sp].set_visible(False)
    bax.spines["left"].set_linewidth(0.55)
    bax.spines["bottom"].set_linewidth(0.55)
    bax.spines["left"].set_color(C_DARK)
    bax.spines["bottom"].set_color(C_DARK)
    bax.tick_params(length=1.2, pad=0.8)
    bax.set_title("FPR / Power", fontsize=4.3, pad=1.5, color=C_DARK, fontweight="bold")

    # Card C3: FP-CSW (UPDATED v9!), ICC, 4G Parity & OOD Audit
    _card(ax, 69.0, 4.9, 29.2, 10.3, fc="#FFFFFF", ec=C_EDGE, lw=0.65, stripe=C_BLUE, stripe_w=0.62)
    ax.text(83.9, 13.7, "FP-CSW, Reliability & Open-Set Audit", ha="center", va="center",
            fontsize=5.05, fontweight="bold", color=C_BLUE)
    ax.text(70.6, 9.2,
            "True per-fold Mondrian CV+\n"
            r"$\alpha=0.10$: 88–94% cov. (0 empty)" "\n"
            r"$\alpha=0.15$: Iowa 84.7% sel. / 87.2% cov." "\n"
            "2/7/6 vs. matched CC-Naive",
            ha="left", va="center", fontsize=4.22, color=C_DARK, linespacing=1.34)
    ax.plot([84.9, 84.9], [5.8, 12.2], color=C_RULE, lw=0.5)
    ax.text(85.8, 9.2,
            "1-wk ON/OFF ICC:\n0.83–0.91 raw (0.44–0.55 c.)\n"
            "4G sex gap: 0.0–1.0 pp\n"
            "EC OOD: 0.690 AUROC\n"
            "(13.9–17.4% dem. flagged)",
            ha="left", va="center", fontsize=4.20, color=C_DARK, linespacing=1.32)

    _arr(ax, (32.1, 10.0), (33.7, 10.0), col=C_MID, lw=0.88)
    _arr(ax, (67.3, 10.0), (68.9, 10.0), col=C_MID, lw=0.88)
    _arr(ax, (83.6, 19.7), (83.6, 15.4), col=C_DARK, lw=0.85)
    _arr(ax, (31.4, 15.3), (34.4, 19.7), col=C_RED, lw=0.72, ls="--", rad=-0.06)

    # Clean plain muted footnote line (NO dark navy banner!)
    ax.text(50.0, 1.85,
            "*Excluded prior to modeling: ds007020 (overlap/privacy), ds002778 (author caution), ds006036 (photic).  "
            "N = 287 unique (312 rec., 0 overlap)  |  TF32 = False (fp32/fp64)  |  2,000-bootstrap CIs  |  TRIPOD+AI  |  MIT code.",
            ha="center", va="center", fontsize=4.5, color=C_MUTED)

    pdf_p = OUT_DIR / "fig1_spectrohelmert_v10.pdf"
    png_p = OUT_DIR / "fig1_spectrohelmert_v10.png"
    fig.savefig(pdf_p, pad_inches=0.02, facecolor="white")
    fig.savefig(png_p, dpi=600, pad_inches=0.02, facecolor="white")
    plt.close(fig)
    print(f"  [SAVED] {pdf_p.name} & {png_p.name} ({W_IN}x{H_IN} in, v10 figures4papers)")

    _write_drawio_v10(OUT_DIR / "fig1_spectrohelmert_v10.drawio")


def _write_drawio_v10(out_path: Path) -> None:
    """Clean white-canvas editable Draw.io XML matching fig1_spectrohelmert_v10.pdf."""
    cells = ['<mxCell id="0"/>', '<mxCell id="1" parent="0"/>']

    # Row labels (plain clean bold text, no pastel swimlanes)
    for rid, lbl, y in [
        ("rowA", "(a)  Multi-site cohorts, sensor geometry, and standardized preprocessing", 16),
        ("rowB", "(b)  Project-first Helmert reference invariance, dual physics streams, and equal-z fusion", 204),
        ("rowC", "(c)  Frozen external shift, raw-waveform tremor partialization, and reliability audit", 418),
    ]:
        cells.append(
            f'<mxCell id="{rid}" value="{sax.escape(lbl)}" '
            f'style="text;html=1;align=left;verticalAlign=middle;fontStyle=1;fontSize=11;fontColor={C_DARK};fontFamily=Times New Roman;" '
            f'vertex="1" parent="1"><mxGeometry x="24" y="{y}" width="1020" height="22" as="geometry"/></mxCell>'
        )

    # Hairline horizontal dividers
    for did, y in [("div1", 192), ("div2", 406), ("div3", 574)]:
        cells.append(
            f'<mxCell id="{did}" value="" style="line;strokeColor={C_RULE};strokeWidth=1;html=1;" '
            f'vertex="1" parent="1"><mxGeometry x="24" y="{y}" width="1052" height="1" as="geometry"/></mxCell>'
        )

    nodes = [
        # Row (a)
        ("a1", "<b>Multi-Site CC0 Cohorts &amp; Sensor Geometry</b><br/>10-10 Cap (Pz, CPz, A1-A2, C3/C4) + 3-axis hand accel (UNM)<br/>QC Funnel: 6 OpenNeuro -&gt; Excl. 3* -&gt; 3 CC0 (N=287, 0 overlap)", 24, 46, 326, 130, "#FFFFFF", C_EDGE),
        ("a2", "<b>Standardized Cleaning Arms</b><br/>Real Iowa ds004584 EO (C3, Cz)<br/>P1: Minimal BPF + Notch | P2: Autoreject | P3: AR + ICLabel", 374, 46, 356, 130, "#FFFFFF", C_EDGE),
        ("a3", "<b>61-Ch Contrast &amp; Disjoint CV</b><br/>Real PD-HC (theta-alpha) scalp topography<br/>8-fold subject-disjoint CV (stratified: PD/HC, MoCA&gt;=26)", 754, 46, 322, 130, "#FFFFFF", C_EDGE),
        # Row (b)
        ("b1", "<b>Iowa Train (ds004584, CC0 v1.0.0)</b><br/>N=149 (100 PD, 49 HC; 36.9% F) | Pz-ref | EO | 500 Hz<br/><br/><b>Project-First Helmert Invariance</b><br/>x~ = Q^T(x - v_ref 1) = Q^T x in R^(C-1)<br/>312/312 rec. | 0/312 Tyler NaNs | med. err &lt;= 8.92e-16", 24, 234, 326, 156, "#FFFFFF", C_BLUE),
        ("b2", "<b>Stream 1: PartCoh-LogFOOOF (fp32, TF32=False)</b><br/>2-45 Hz fixed log10 PSD | scalp-cent. ApOff &amp; HC ApExp<br/>Osc. resid. + PARCOR(6) | 8-fold x 10 seeds (real HC/PD PSD)", 374, 234, 356, 72, "#FFFFFF", C_BLUE),
        ("b3", "<b>Stream 2: Helmert-BuresEEG (fp64 LAPACK)</b><br/>Post-Helmert Huber/Tyler C_b SPD | 6-band (r=20) + 5 ER<br/>BW barycenter B_src, Monge T_gamma (gamma=0.70), 0 labels", 374, 318, 356, 72, "#FFFFFF", C_TEAL),
        ("b4", "<b>Equal-z Fusion &amp; Model Selection</b><br/>Temp.-clamped equal-z (T&gt;=1.0, 0 wt. DoF)<br/>vs. RPA, TSA-AIRM, DCT &amp; 14 baselines<br/>Rank #1: 2.79 (12 UNM) | Ext. BalAcc: 74.5% (82% EC-OFF)<br/>P1 Iowa OOF 0.819 | P3 Helmert-AIRM EC-OFF 0.842", 754, 234, 322, 156, "#FFFFFF", C_DARK),
        # Row (c)
        ("c1", "<b>Frozen External Cohorts (0 Labels)</b><br/>UNM (ds003490, CC0 v1.1.0): N=50 (75 ses ON/OFF), CPz + 3-ax Acc<br/>AHEPA (ds004504, CC0 v1.0.8): N=88 (36 AD, 23 FTD, 29 CN), 19-ch A1-A2", 24, 448, 326, 112, "#FFFFFF", C_RED),
        ("c2", "<b>CAR + Hjorth M1 Tremor Partialization &amp; PSI</b><br/>Zero-lag Nolte vs. Wiener | Tikhonov S_AA + lambda I_3<br/>200 epoch-common-phase surrogates | 12/12 EO dAUROC &gt;= 0 (p&gt;=0.059)<br/>4 nulls: 0.025-0.050 | chirp*: 0.375 | coupled power: 1.00", 374, 448, 356, 112, "#FFFFFF", C_RED),
        ("c3", "<b>FP-CSW, Reliability &amp; Open-Set Audit</b><br/>True per-fold Mondrian CV+ (alpha=0.10: 88-94%, 0 empty;<br/>alpha=0.15: Iowa 84.7% sel. / 87.2% cov.; 2/7/6 vs CC-Naive)<br/>1-wk ICC: 0.83-0.91 raw | 4G sex gap: 0.0-1.0 pp | EC OOD: 0.690", 754, 448, 322, 112, "#FFFFFF", C_BLUE),
    ]
    for nid, lbl, x, y, w, h, fc, ec in nodes:
        cells.append(
            f'<mxCell id="{nid}" value="{sax.escape(lbl)}" style="rounded=1;whiteSpace=wrap;html=1;'
            f'fillColor={fc};strokeColor={ec};strokeWidth=1.5;fontColor={C_DARK};fontSize=9.5;fontFamily=Times New Roman;spacing=6;" '
            f'vertex="1" parent="1"><mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>'
        )

    cells.append(
        f'<mxCell id="footnote" value="*Excluded prior to modeling: ds007020 (overlap/privacy), ds002778 (author caution), ds006036 (photic). N=287 unique (312 rec., 0 overlap) | TF32=False | 2,000-bootstrap CIs | TRIPOD+AI | MIT code." '
        f'style="text;html=1;align=center;verticalAlign=middle;fontSize=8.5;fontColor={C_MUTED};fontFamily=Times New Roman;" '
        f'vertex="1" parent="1"><mxGeometry x="24" y="580" width="1052" height="20" as="geometry"/></mxCell>'
    )

    edges = [
        ("a1", "a2", C_MID, ""), ("a2", "a3", C_MID, ""),
        ("a1", "b1", C_MID, ""), ("a2", "b2", C_MID, ""), ("a3", "b4", C_MID, ""),
        ("b1", "b2", C_BLUE, ""), ("b1", "b3", C_TEAL, ""),
        ("b2", "b4", C_BLUE, ""), ("b3", "b4", C_TEAL, ""),
        ("c1", "c2", C_MID, ""), ("c2", "c3", C_MID, ""),
        ("b4", "c3", C_DARK, ""), ("c1", "b3", C_RED, "dashed=1;"),
    ]
    for i, (s, d, col, extra) in enumerate(edges):
        cells.append(
            f'<mxCell id="e{i}" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;'
            f'html=1;strokeColor={col};strokeWidth=1.4;endArrow=block;{extra}" '
            f'edge="1" parent="1" source="{s}" target="{d}"><mxGeometry relative="1" as="geometry"/></mxCell>'
        )

    xml = (
        '<mxfile host="app.diagrams.net"><diagram name="SpectroHelmert_v10">'
        '<mxGraphModel dx="1120" dy="630" grid="1" gridSize="10" page="1" pageWidth="1100" pageHeight="612">'
        f'<root>{"".join(cells)}</root></mxGraphModel></diagram></mxfile>'
    )
    out_path.write_text(xml, encoding="utf-8")
    print(f"  [SAVED] {out_path.name}")


if __name__ == "__main__":
    generate_fig1_v10()
