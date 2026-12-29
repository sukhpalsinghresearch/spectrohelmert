"""Elaborative Nature-Grade Methodology Figure 1 (v8) + Synced Editable .drawio for JNE."""

Exact 1:1 double-column width (7.16 in x 4.05 in) with native Times New Roman + STIX math.
Blends 10 user-selected elements from the Top-15 Nature Portfolio Methodology Catalog:
  #1  3-band horizontal pastel swimlanes (Band A: Input/QC, Band B: Dual Streams/Fusion,
      Band C: External Shift, Tremor & Conformal Audit)
  #2  2x2 raw-to-clean preprocessing mini-card (real Iowa EEG waveform -> P1/P2/P3 arms)
  #3  Highlighted warm-orange frozen external ribbon (UNM ds003490 ON/OFF + AHEPA ds004504)
  #6  Dual-branch spectral + Riemannian backbone (PartCoh-LogFOOOF || Helmert-BuresEEG)
  #8  Waveforms -> post-Helmert SPD covariance heatmap -> ROC/conformal U-loop
  #10 Anatomical scalp-cap sensor schematic + 3D orthogonal hand-accelerometer axes
  #11 Clean cohort QC funnel silhouette (6 public -> 3 excluded -> 3 CC0 cohorts, 0 overlap)
  #12 Real annotated 1/f+peak log-PSD, real 61-ch interpolated scalp topo, 8-fold CV blocks
  #14 Bottom dark reproducibility, demographic, and open-science footer strip
  #15 3-column dashed workflow zones (Zone 1: Cohorts & QC | Zone 2: Engine | Zone 3: Audit)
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
V3_DIR = REPO_ROOT / "results" / "paper3_pd_eeg" / "v3"
FIG_DIR = REPO_ROOT / "manuscript" / "paper3_jne_v8" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# figures4papers + Okabe-Ito harmonized palette
C_NAVY = "#13294B"
C_BLUE = "#0F4D92"
C_BLUE_SEC = "#3775BA"
C_BLUE_BG = "#EDF4FC"
C_TEAL = "#006D5B"
C_TEAL_BG = "#E7F4F1"
C_ORANGE = "#D55E00"
C_ORANGE_BG = "#FFF3E8"
C_AMBER = "#B45309"
C_AMBER_BD = "#E59A38"
C_PURPLE = "#6F428C"
C_PURPLE_BG = "#F5EFF9"
C_RED = "#B64342"
C_SLATE = "#1E293B"
C_MUTED = "#475569"
C_GRAY_BG = "#F4F6F9"
C_BORDER = "#94A3B8"

# Approximate 2D standard 10-10 scalp coordinates (x right, y anterior, unit circle r<=0.95)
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
        "font.size": 6.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def _rbox(ax, x, y, w, h, fc="#FFFFFF", ec=C_NAVY, lw=0.75, rad=0.7, ls="-", alpha=1.0, zorder=2):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={rad}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, alpha=alpha, zorder=zorder,
    ))


def _hdr_card(ax, x, y, w, h, title, title_fc=C_BLUE, ec=None, fc="#FFFFFF", hh=3.4, fs=5.7, rad=0.7, zorder=3):
    ec = ec or title_fc
    _rbox(ax, x, y, w, h, fc=fc, ec=ec, lw=0.78, rad=rad, zorder=zorder)
    # Clipped flat-bottom header bar
    ax.add_patch(FancyBboxPatch(
        (x, y + h - hh), w, hh,
        boxstyle=f"round,pad=0.0,rounding_size={min(rad, 0.55)}",
        facecolor=title_fc, edgecolor=ec, linewidth=0.6, zorder=zorder + 1,
    ))
    ax.add_patch(Rectangle((x + 0.08, y + h - hh), w - 0.16, hh * 0.45,
                           facecolor=title_fc, edgecolor="none", zorder=zorder + 1))
    ax.text(x + w / 2, y + h - hh / 2, title, ha="center", va="center",
            color="white", fontsize=fs, fontweight="bold", zorder=zorder + 2)


def _arr(ax, p0: Tuple[float, float], p1: Tuple[float, float], col=C_NAVY, lw=0.88, rad=0.0, hl=2.9, hw=1.7, ls="-", zorder=8):
    ax.add_patch(FancyArrowPatch(
        p0, p1,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle=f"-|>,head_length={hl},head_width={hw}",
        shrinkA=0.0, shrinkB=0.0, color=col, linewidth=lw, linestyle=ls, zorder=zorder,
    ))


def _load_real_iowa():
    """Load real Iowa ds004584 EEG, PSD, scalp diff, and post-Helmert SPD covariance."""
    with open(CKPT_DIR / "v2_features_iowa_EO_P1.pkl", "rb") as f:
        fi = pickle.load(f)
    chs = json.loads((CKPT_DIR / "v2_common_61_channels.json").read_text())
    df_i = pd.read_csv(CKPT_DIR / "v2_manifest_iowa.csv")
    y_i = df_i["label"].to_numpy(dtype=int)

    freqs = np.asarray(fi[0]["freqs"], dtype=np.float64)
    # Use a representative PD subject with clean amplitude
    ep = np.asarray(fi[0]["eeg_epochs_125hz"][0], dtype=np.float64)  # (61, 500)
    # Mean PSD across HC and PD (centered per subject for pure spectral shape)
    psds = np.stack([np.asarray(it["log_psd_61"], dtype=np.float64) for it in fi], axis=0)  # (149, 61, 87)
    psds_mean = np.mean(psds, axis=1)  # (149, 87)
    psds_c = psds_mean - np.mean(psds_mean, axis=1, keepdims=True)
    psd_hc = np.mean(psds_c[y_i == 0], axis=0)
    psd_pd = np.mean(psds_c[y_i == 1], axis=0)

    # Real alpha-theta contrast (PD - HC) across 61 channels for scalp topo
    idx_th = (freqs >= 4.0) & (freqs <= 8.0)
    idx_al = (freqs >= 8.0) & (freqs <= 13.0)
    ch_c = psds - np.mean(psds, axis=(1, 2), keepdims=True)
    slow_ratio = np.mean(ch_c[:, :, idx_th], axis=2) - np.mean(ch_c[:, :, idx_al], axis=2)  # (149, 61)
    topo_diff = np.mean(slow_ratio[y_i == 1], axis=0) - np.mean(slow_ratio[y_i == 0], axis=0)

    # Real post-Helmert SPD covariance (take top 14x14 block or downsample for crisp visual matrix)
    C_full = np.asarray(fi[0]["C_broad"], dtype=np.float64)
    # Correlation matrix makes structure super clear in mini heatmap
    sd = np.sqrt(np.maximum(np.diag(C_full), 1e-12))
    corr_full = C_full / np.outer(sd, sd)
    corr_mini = corr_full[::4, ::4][:12, :12]
    return freqs, psd_hc, psd_pd, ep, chs, topo_diff, corr_mini


def _draw_head_sensor_icon(ax, cx, cy, r=5.4, highlight_refs=True):
    """#10/#11: Clean anatomical head outline with 10-10 dots, ears, nose, ref sites."""
    # Ears
    ax.add_patch(Ellipse((cx - r * 1.03, cy - r * 0.05), r * 0.24, r * 0.56,
                         fc="#FCE7D6", ec=C_SLATE, lw=0.6, zorder=4))
    ax.add_patch(Ellipse((cx + r * 1.03, cy - r * 0.05), r * 0.24, r * 0.56,
                         fc="#FCE7D6", ec=C_SLATE, lw=0.6, zorder=4))
    # Nose
    nose = Polygon([(cx - r * 0.16, cy + r * 0.96), (cx, cy + r * 1.24), (cx + r * 0.16, cy + r * 0.96)],
                   closed=True, fc="#FCE7D6", ec=C_SLATE, lw=0.6, zorder=4)
    ax.add_patch(nose)
    # Head circle
    ax.add_patch(Circle((cx, cy), r, fc="#FFF8F1", ec=C_SLATE, lw=0.78, zorder=5))
    # EEG cap grid rings
    ax.add_patch(Circle((cx, cy), r * 0.55, fc="none", ec="#CBD5E1", lw=0.4, ls=":", zorder=5))
    ax.plot([cx - r * 0.92, cx + r * 0.92], [cy, cy], color="#CBD5E1", lw=0.4, ls=":", zorder=5)
    ax.plot([cx, cx], [cy - r * 0.92, cy + r * 0.92], color="#CBD5E1", lw=0.4, ls=":", zorder=5)
    # Standard electrode dots
    for nm, (px, py) in [("Fz", (0, 0.46)), ("Cz", (0, 0)), ("C3", (-0.44, 0)), ("C4", (0.44, 0)),
                         ("F3", (-0.37, 0.45)), ("F4", (0.37, 0.45)), ("P3", (-0.37, -0.45)), ("P4", (0.37, -0.45)),
                         ("O1", (-0.27, -0.80)), ("O2", (0.27, -0.80)), ("T7", (-0.80, 0)), ("T8", (0.80, 0))]:
        col = C_TEAL if nm in ("C3", "C4") else "#64748B"
        sz = 1.6 if nm in ("C3", "C4") else 0.95
        ax.plot(cx + px * r, cy + py * r, "o", ms=sz, color=col, zorder=6)
    if highlight_refs:
        # Highlight Pz (Iowa) and CPz (UNM) and TP9/TP10 (mastoid proxy)
        ax.plot(cx, cy - 0.46 * r, "s", ms=2.4, color=C_BLUE, mec="white", mew=0.3, zorder=7)
        ax.plot(cx, cy - 0.22 * r, "^", ms=2.7, color=C_ORANGE, mec="white", mew=0.3, zorder=7)
        ax.plot(cx - 0.88 * r, cy - 0.22 * r, "D", ms=2.1, color=C_PURPLE, mec="white", mew=0.3, zorder=7)
        ax.plot(cx + 0.88 * r, cy - 0.22 * r, "D", ms=2.1, color=C_PURPLE, mec="white", mew=0.3, zorder=7)


def _draw_accel_axes(ax, cx, cy, s=3.4):
    """#10: Clean 3D orthogonal hand accelerometer axes icon."""
    ax.add_patch(FancyBboxPatch((cx - 2.0, cy - 1.3), 4.0, 2.6,
                                boxstyle="round,pad=0,rounding_size=0.4",
                                fc="#FFFFFF", ec=C_ORANGE, lw=0.7, zorder=5))
    ax.text(cx, cy, "ACC", ha="center", va="center", fontsize=3.8, fontweight="bold", color=C_ORANGE, zorder=6)
    # Orthogonal x, y, z arrows
    _arr(ax, (cx + 2.0, cy), (cx + 2.0 + s, cy), col=C_RED, lw=0.7, hl=1.8, hw=1.1, zorder=7)
    _arr(ax, (cx, cy + 1.3), (cx, cy + 1.3 + s * 0.85), col=C_TEAL, lw=0.7, hl=1.8, hw=1.1, zorder=7)
    _arr(ax, (cx - 1.7, cy - 1.0), (cx - 1.7 - s * 0.62, cy - 1.0 - s * 0.50), col=C_BLUE, lw=0.7, hl=1.8, hw=1.1, zorder=7)
    ax.text(cx + 2.2 + s, cy, "x", ha="left", va="center", fontsize=4.2, color=C_RED, fontweight="bold", zorder=7)
    ax.text(cx + 0.5, cy + 1.5 + s * 0.85, "y", ha="left", va="center", fontsize=4.2, color=C_TEAL, fontweight="bold", zorder=7)
    ax.text(cx - 2.2 - s * 0.62, cy - 1.1 - s * 0.50, "z", ha="right", va="center", fontsize=4.2, color=C_BLUE, fontweight="bold", zorder=7)


def _draw_real_topo_inset(fig, bbox_fig, chs, topo_diff):
    """#12: Real interpolated 61-channel PD-HC theta-alpha slowing topography inside Fig 1."""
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
    mask = (gx ** 2 + gy ** 2) > 0.98 ** 2
    gz[mask] = np.nan
    vlim = float(np.nanpercentile(np.abs(gz), 96)) if np.any(np.isfinite(gz)) else 0.1
    iax.contourf(gx, gy, gz, levels=12, cmap="RdBu_r", vmin=-vlim, vmax=vlim, extend="both")
    iax.contour(gx, gy, gz, levels=4, colors="#334155", linewidths=0.28, alpha=0.45)
    # Head circle, ears, nose
    th = np.linspace(0, 2 * np.pi, 100)
    iax.plot(0.98 * np.cos(th), 0.98 * np.sin(th), color=C_SLATE, lw=0.75)
    iax.plot([-0.15, 0, 0.15], [0.97, 1.14, 0.97], color=C_SLATE, lw=0.7)
    iax.plot(xs, ys, ".", ms=1.0, color="#0F172A", alpha=0.45)
    # Mark C3/C4/Pz/CPz
    for ch, col in (("C3", C_TEAL), ("C4", C_TEAL), ("Pz", C_BLUE), ("CPz", C_ORANGE)):
        if ch in CH_XY:
            iax.plot(CH_XY[ch][0], CH_XY[ch][1], "o", ms=2.1, color=col, mec="white", mew=0.25)
    iax.set_xlim(-1.12, 1.12)
    iax.set_ylim(-1.08, 1.22)
    iax.set_aspect("equal")
    iax.axis("off")


def generate_fig1_v4_and_drawio() -> None:
    _apply_rc()
    freqs, psd_hc, psd_pd, ep, chs, topo_diff, corr_mini = _load_real_iowa()

    # Exact 1:1 IEEE JBHI double-column width!
    W_IN, H_IN = 7.16, 4.18
    fig = plt.figure(figsize=(W_IN, H_IN), facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    # Logical canvas: 100 x 58.4 (isotropic-ish aspect)
    LW, LH = 100.0, 58.4
    ax.set_xlim(0, LW)
    ax.set_ylim(0, LH)
    ax.axis("off")

    # =========================================================================
    # #1: Three Pastel Horizontal Swimlanes + #14 Bottom Reproducibility Strip
    # =========================================================================
    bands = [
        (39.4, 16.0, "#F2F7FD", "#B8D2EC", "A  Acquisition, QC & Signal Prep"),
        (20.6, 17.6, "#F1F8F6", "#A9D6CC", "B  Dual Reference-Invariant Engine & Fusion"),
        (5.6,  13.8, "#FFF6EE", "#E6B17E", "C  Frozen External Shift, Tremor & Conformal Audit"),
    ]
    for by, bh, bfc, bec, blbl in bands:
        _rbox(ax, 0.7, by, 98.6, bh, fc=bfc, ec=bec, lw=0.72, rad=0.8, zorder=0)
        # Left rotated vertical band ribbon (compact & crisp)
        _rbox(ax, 0.7, by, 2.35, bh, fc=bec, ec=bec, lw=0.4, rad=0.5, zorder=1)
        ax.text(1.88, by + bh / 2, blbl.split("  ")[0], ha="center", va="center",
                fontsize=7.2, fontweight="bold", color=C_NAVY, zorder=2)

    # Top title banner strip (subtle, minimal height)
    ax.text(50.0, 56.9,
            "SpectroHelmert & FP-CSW: End-to-End Reference-Invariant Pipeline Across Three CC0 OpenNeuro Cohorts",
            ha="center", va="center", fontsize=7.6, fontweight="bold", color=C_NAVY)

    # #15: Three Vertical Dashed Zones spanning Bands A-C
    zones = [
        (3.55, 29.1, "Zone 1: Multi-Site Cohorts, Montage & QC", C_BLUE_SEC),
        (33.4, 34.4, "Zone 2: Preprocessing & Dual Spectral-Riemannian Streams", C_TEAL),
        (68.55, 30.15, "Zone 3: Fusion, Attribution & Reliability", C_ORANGE),
    ]
    for zx, zw, zlbl, zcol in zones:
        ax.add_patch(FancyBboxPatch(
            (zx, 5.95), zw, 49.0,
            boxstyle="round,pad=0,rounding_size=0.6",
            facecolor="none", edgecolor=zcol, lw=0.6, ls=(0, (3.2, 2.2)), alpha=0.65, zorder=1,
        ))
        ax.text(zx + zw / 2, 54.45, zlbl, ha="center", va="center",
                fontsize=5.65, fontweight="bold", color=zcol, zorder=3,
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=zcol, lw=0.4, alpha=0.92))

    # =========================================================================
    # BAND A (y = 39.4 .. 55.4): Cohorts/Sensors | 2x2 Preproc | 61-ch Topo + CV
    # =========================================================================
    # --- A1: Anatomical Head + 3D Accel + QC Funnel (#10, #11) ---
    _hdr_card(ax, 4.3, 40.3, 27.5, 13.0, "Multi-Site CC0 Cohorts & Sensor Geometry", C_BLUE, hh=2.65, fs=5.45)
    _draw_head_sensor_icon(ax, 9.6, 46.1, r=3.95, highlight_refs=True)
    # Mini sensor legend right under head
    ax.plot(5.2, 41.4, "s", ms=2.1, color=C_BLUE, zorder=6)
    ax.text(5.9, 41.4, r"$P_z$", fontsize=4.6, va="center", color=C_SLATE)
    ax.plot(7.8, 41.4, "^", ms=2.3, color=C_ORANGE, zorder=6)
    ax.text(8.55, 41.4, r"$CP_z$", fontsize=4.6, va="center", color=C_SLATE)
    ax.plot(11.3, 41.4, "D", ms=1.9, color=C_PURPLE, zorder=6)
    ax.text(12.0, 41.4, r"$A_1A_2$", fontsize=4.4, va="center", color=C_SLATE)

    # 3D accel mini-icon
    _draw_accel_axes(ax, 17.5, 46.3, s=2.25)
    ax.text(17.5, 42.1, "3-axis hand\naccel (UNM)", ha="center", va="center", fontsize=4.2, color=C_ORANGE, linespacing=1.05)

    # Compact QC Funnel (#11)
    fx0, fw_top, fw_mid, fw_bot = 22.0, 8.9, 7.3, 5.7
    ax.add_patch(Polygon([(fx0, 50.0), (fx0 + fw_top, 50.0), (fx0 + fw_top - 0.8, 47.6), (fx0 + 0.8, 47.6)],
                         closed=True, fc="#DCEAFB", ec=C_BLUE, lw=0.55, zorder=4))
    ax.text(fx0 + fw_top / 2, 48.8, "6 OpenNeuro", ha="center", va="center", fontsize=4.25, fontweight="bold", color=C_NAVY, zorder=5)
    ax.add_patch(Polygon([(fx0 + 0.8, 47.3), (fx0 + fw_top - 0.8, 47.3), (fx0 + fw_top - 1.5, 44.9), (fx0 + 1.5, 44.9)],
                         closed=True, fc="#FDE4DF", ec=C_RED, lw=0.55, zorder=4))
    ax.text(fx0 + fw_top / 2, 46.1, "Excl. 3*", ha="center", va="center", fontsize=4.25, fontweight="bold", color=C_RED, zorder=5)
    ax.add_patch(Polygon([(fx0 + 1.5, 44.6), (fx0 + fw_top - 1.5, 44.6), (fx0 + fw_top - 1.5, 41.3), (fx0 + 1.5, 41.3)],
                         closed=True, fc="#DDF3EB", ec=C_TEAL, lw=0.55, zorder=4))
    ax.text(fx0 + fw_top / 2, 42.95, "3 CC0\nN=287\n0 overlap", ha="center", va="center", fontsize=4.15, fontweight="bold", color=C_TEAL, linespacing=1.05, zorder=5)

    # --- A2: #2 2x2 Preprocessing Card (REAL Iowa Waveform -> P1/P2/P3) ---
    _hdr_card(ax, 34.3, 40.3, 32.6, 13.0, "Three Standardized Preprocessing Arms (P1 / P2 / P3)", C_TEAL, hh=2.65, fs=5.45)
    # Real waveform subplot inset inside left half (actual C3 and Cz channels!)
    idx_c3 = chs.index("C3") if "C3" in chs else 8
    idx_cz = chs.index("Cz") if "Cz" in chs else 18
    t_w = np.linspace(0, 2.0, 250)
    raw_sig = (ep[idx_c3, :250] - np.mean(ep[idx_c3, :250])) / (np.std(ep[idx_c3, :250]) + 1e-9)
    clean_sig = (ep[idx_cz, :250] - np.mean(ep[idx_cz, :250])) / (np.std(ep[idx_cz, :250]) + 1e-9)

    w_ax = fig.add_axes([0.354, 0.708, 0.145, 0.142])
    w_ax.plot(t_w, raw_sig + 2.0, color=C_BLUE, lw=0.55)
    w_ax.plot(t_w, clean_sig - 1.8, color=C_TEAL, lw=0.55)
    w_ax.set_xlim(0, 2.0)
    w_ax.set_ylim(-4.9, 5.4)
    w_ax.set_xticks([0, 1, 2])
    w_ax.set_xticklabels(["0", "1", "2s"], fontsize=4.3, color=C_MUTED)
    w_ax.set_yticks([])
    for sp in ("top", "right", "left"):
        w_ax.spines[sp].set_visible(False)
    w_ax.spines["bottom"].set_linewidth(0.45)
    w_ax.tick_params(length=1.5, pad=1.0)
    w_ax.set_title("Iowa ds004584 EO (real)", fontsize=4.5, pad=1.3, color=C_SLATE, fontweight="bold")
    w_ax.text(0.02, 0.93, "C3", transform=w_ax.transAxes, fontsize=4.1, color=C_BLUE, fontweight="bold",
              bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.85))
    w_ax.text(0.02, 0.14, "Cz", transform=w_ax.transAxes, fontsize=4.1, color=C_TEAL, fontweight="bold",
              bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.85))

    # Compact 3-arm pipeline pills on right half
    arms_meta = [
        (46.9, "P1", "Minimal BPF + Notch", "#EDF4FC", C_BLUE),
        (44.0, "P2", "Autoreject Epochs", "#E7F4F1", C_TEAL),
        (41.1, "P3", "AR + ICLabel (Rank)", "#F5EFF9", C_PURPLE),
    ]
    for ay, tag, desc, afc, aec in arms_meta:
        _rbox(ax, 51.0, ay, 14.9, 2.35, fc=afc, ec=aec, lw=0.6, rad=0.45, zorder=4)
        ax.text(52.5, ay + 1.18, tag, ha="center", va="center", fontsize=4.8, fontweight="bold", color=aec, zorder=5)
        ax.text(59.6, ay + 1.18, desc, ha="center", va="center", fontsize=4.5, color=C_SLATE, zorder=5)

    # --- A3: #12 Real Scalp Topo + 8-Fold Subject-Disjoint CV Blocks ---
    _hdr_card(ax, 69.5, 40.3, 28.3, 13.0, "Real 61-Ch Contrast & Subject-Disjoint CV", C_NAVY, hh=2.65, fs=5.4)
    _draw_real_topo_inset(fig, [0.703, 0.704, 0.098, 0.160], chs, topo_diff)
    ax.text(75.2, 40.95, r"PD$-$HC ($\theta-\alpha$)", ha="center", va="center", fontsize=4.35, color=C_SLATE, fontweight="bold")

    # 8-fold CV mini-block matrix (stratified by diagnosis + MoCA>=26)
    ax.text(89.1, 49.0, "8-Fold Disjoint CV", ha="center", va="center", fontsize=4.7, fontweight="bold", color=C_NAVY)
    ax.text(89.1, 47.6, r"Stratified: PD/HC, MoCA$\geq$26", ha="center", va="center", fontsize=4.05, color=C_MUTED)
    bx0, by0, bw, bh = 81.8, 43.0, 1.55, 0.85
    for r in range(3):
        for c in range(8):
            fc = C_ORANGE if c == r else C_BLUE_SEC
            ax.add_patch(Rectangle((bx0 + c * (bw + 0.25), by0 + (2 - r) * (bh + 0.30)),
                                   bw, bh, facecolor=fc, edgecolor="white", lw=0.35, zorder=5))
    ax.text(89.1, 41.7, "Train (7)  |  Val (1)  |  UNM = Frozen", ha="center", va="center",
            fontsize=4.0, color=C_MUTED)

    # Arrows Band A
    _arr(ax, (31.9, 46.8), (34.2, 46.8), col=C_NAVY, lw=0.95)
    _arr(ax, (67.0, 46.8), (69.4, 46.8), col=C_NAVY, lw=0.95)

    # =========================================================================
    # BAND B (y = 20.6 .. 38.2): Cohorts | Dual Streams (#6, #8, #12) | Fusion
    # =========================================================================
    # --- B1: Train Cohort Summary Cards (Zero-Overlap Locked) ---
    _hdr_card(ax, 4.3, 21.6, 27.5, 15.6, "Locked Training & Reference Specification", C_BLUE, hh=2.65, fs=5.45)
    _rbox(ax, 5.2, 30.2, 25.7, 3.6, fc="#FFFFFF", ec=C_BLUE, lw=0.72, rad=0.5, zorder=4)
    ax.text(18.05, 32.0, "Iowa Train  (ds004584,  CC0 v1.0.0)\n"
                          r"$N=149$ (100 PD, 49 HC; 36.9% F) | $P_z$-ref | EO | 500 Hz",
            ha="center", va="center", fontsize=4.65, color=C_SLATE, linespacing=1.35, zorder=5)

    # Helmert Invariance Highlight Pill
    _rbox(ax, 5.2, 22.8, 25.7, 6.2, fc=C_TEAL_BG, ec=C_TEAL, lw=0.85, rad=0.55, zorder=4)
    ax.text(18.05, 27.6, "Project-First Helmert Invariance  (312 / 312 Real Rec.)",
            ha="center", va="center", fontsize=4.75, fontweight="bold", color=C_TEAL, zorder=5)
    ax.text(18.05, 25.05,
            r"$\tilde{\mathbf{x}}(t)=\mathbf{Q}^\top(\mathbf{x}(t)-v_{\mathrm{ref}}\mathbf{1}_C)=\mathbf{Q}^\top\mathbf{x}(t)\in\mathbb{R}^{C-1}$"
            "\nSwap err: med. $\\leq 8.92\\times 10^{-16}$  |  0/312 Tyler NaNs",
            ha="center", va="center", fontsize=4.5, color=C_SLATE, linespacing=1.40, zorder=5)

    # --- B2: #6 + #8 + #12 Dual Physics Streams (REAL PSD + REAL SPD!) ---
    # Stream 1 (Top half of Band B Zone 2)
    _hdr_card(ax, 34.3, 29.7, 32.6, 7.5, "Stream 1: PartCoh-LogFOOOF  (fp32, TF32=False)", C_BLUE, hh=2.3, fs=5.2)
    ax.text(42.2, 29.7 + 2.6,
            "2–45 Hz Fixed $\\log_{10}$ PSD\n"
            "Scalp-cent. ApOff & HC ApExp\n"
            "Osc. resid. + PARCOR(6)\n"
            "8-fold × 10 seeds (Iowa only)",
            ha="center", va="center", fontsize=4.45, color=C_SLATE, linespacing=1.32, zorder=5)
    # REAL Iowa PSD mini-plot (#12!)
    pax = fig.add_axes([0.508, 0.522, 0.136, 0.077])
    pax.plot(freqs, psd_hc, color=C_BLUE, lw=0.85, label="HC")
    pax.plot(freqs, psd_pd, color=C_RED, lw=0.85, label="PD")
    pax.axvspan(4, 8, color="#FDE68A", alpha=0.45, zorder=0)
    pax.axvspan(8, 13, color="#BBF7D0", alpha=0.40, zorder=0)
    pax.set_xlim(2, 45)
    pax.set_xticks([2, 13, 30, 45])
    pax.set_xticklabels(["2", "13", "30", "45Hz"], fontsize=3.9, color=C_MUTED)
    pax.set_yticks([])
    for sp in ("top", "right"):
        pax.spines[sp].set_visible(False)
    pax.spines["left"].set_linewidth(0.4)
    pax.spines["bottom"].set_linewidth(0.4)
    pax.tick_params(length=1.2, pad=0.8)
    pax.legend(fontsize=3.8, frameon=False, loc="upper right", handlelength=1.0, labelspacing=0.1)

    # Stream 2 (Bottom half of Band B Zone 2)
    _hdr_card(ax, 34.3, 21.5, 32.6, 7.5, "Stream 2: Helmert-BuresEEG  (fp64 LAPACK, 1-thread)", C_TEAL, hh=2.3, fs=5.05)
    ax.text(42.9, 21.5 + 2.6,
            r"Post-Helmert Huber/Tyler $\mathbf{C}_b \in \mathcal{S}_{++}^{C-1}$" "\n"
            "6-band SPD ($r=20$) + 5 ER\n"
            r"BW barycenter $\mathbf{B}_{\mathrm{src}}$ & $\mathbf{T}_\gamma$ ($\gamma=0.70$)" "\n"
            "Zero target labels used",
            ha="center", va="center", fontsize=4.4, color=C_SLATE, linespacing=1.32, zorder=5)
    # REAL Post-Helmert SPD Heatmap (#8!)
    sax_spd = fig.add_axes([0.535, 0.378, 0.068, 0.081])
    sax_spd.imshow(corr_mini, cmap="YlGnBu", vmin=-0.2, vmax=1.0, aspect="auto")
    sax_spd.set_xticks([])
    sax_spd.set_yticks([])
    for sp in sax_spd.spines.values():
        sp.set_linewidth(0.55)
        sp.set_color(C_TEAL)
    sax_spd.set_title(r"$\mathbf{C}_b$ (SPD)", fontsize=4.1, pad=1.0, color=C_TEAL, fontweight="bold")
    # Small Monge transport arrow + mini target cone glyph beside heatmap
    ax.text(63.4, 24.1, r"$\mathbf{T}_\gamma(\mathbf{B})$" "\nBW OT", ha="center", va="center",
            fontsize=4.2, color=C_TEAL, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", fc=C_TEAL_BG, ec=C_TEAL, lw=0.55))
    _arr(ax, (60.4, 24.1), (61.55, 24.1), col=C_TEAL, lw=0.75, hl=1.9, hw=1.2)

    # --- B3: Fusion & Purpose-Dependent Ranking (#8 U-loop right side) ---
    _hdr_card(ax, 69.5, 21.6, 28.3, 15.6, "SpectroHelmert Fusion & Model Selection", C_NAVY, hh=2.65, fs=5.35)
    _rbox(ax, 70.6, 28.7, 26.1, 4.9, fc="#FFFFFF", ec=C_NAVY, lw=0.75, rad=0.5, zorder=4)
    ax.text(83.65, 31.15,
            r"Temperature-Clamped Equal-$z$ Fusion  ($T \geq 1.0$, 0 wt. DoF)" "\n"
            r"$\ell_{\mathrm{eq}} = \frac{1}{2}(z_1 + z_2)$   vs. shrunk convex & entropy-wt. abl." "\n"
            "Exact Procrustes TSA-AIRM + 16 baselines",
            ha="center", va="center", fontsize=4.4, color=C_SLATE, linespacing=1.36, zorder=5)

    # Mini purpose-dependent winner badges (clean scannable summary)
    badges = [
        (70.6, "Rank #1 Overall\n2.79 (12 UNM)", C_BLUE_BG, C_BLUE),
        (79.4, "P1 Iowa OOF\n0.819 AUROC", C_TEAL_BG, C_TEAL),
        (88.2, "P3 AIRM EC-OFF\n0.842 AUROC", C_ORANGE_BG, C_ORANGE),
    ]
    for bx, btxt, bfc, bec in badges:
        _rbox(ax, bx, 22.8, 8.3, 4.7, fc=bfc, ec=bec, lw=0.7, rad=0.45, zorder=4)
        ax.text(bx + 4.15, 25.15, btxt, ha="center", va="center", fontsize=4.35, fontweight="bold", color=bec, linespacing=1.22, zorder=5)

    # Arrows Band B
    _arr(ax, (31.9, 32.0), (34.2, 33.4), col=C_BLUE, lw=0.95)
    _arr(ax, (31.9, 25.9), (34.2, 25.2), col=C_TEAL, lw=0.95)
    _arr(ax, (67.0, 33.4), (69.4, 31.8), col=C_BLUE, lw=0.95)
    _arr(ax, (67.0, 25.2), (69.4, 30.2), col=C_TEAL, lw=0.95)
    # Vertical flow Band A -> Band B
    _arr(ax, (18.0, 40.2), (18.0, 37.3), col=C_BLUE, lw=0.85, ls="-")
    _arr(ax, (50.6, 40.2), (50.6, 37.3), col=C_TEAL, lw=0.85, ls="-")
    _arr(ax, (83.6, 40.2), (83.6, 37.3), col=C_NAVY, lw=0.85, ls="-")

    # =========================================================================
    # BAND C (y = 5.6 .. 19.4): #3 HIGHLIGHTED FROZEN EXTERNAL RIBBON + AUDIT
    # =========================================================================
    # --- C1: #3 Highlighted Frozen External Cohorts (UNM + AHEPA) ---
    _hdr_card(ax, 4.3, 6.6, 27.5, 11.7, "Frozen External Cohorts (Zero Target Labels)", C_ORANGE, ec=C_ORANGE, fc="#FFFBF6", hh=2.6, fs=5.25)
    _rbox(ax, 5.2, 11.5, 25.7, 3.7, fc="#FFFFFF", ec=C_ORANGE, lw=0.82, rad=0.45, zorder=4)
    ax.text(18.05, 13.35, "UNM External (ds003490, CC0 v1.1.0)\n"
                          r"$N=50$ (75 ses: ON/OFF) | $CP_z$-ref + 3-axis Acc | EO/EC",
            ha="center", va="center", fontsize=4.35, color=C_SLATE, linespacing=1.28, zorder=5)
    _rbox(ax, 5.2, 7.3, 25.7, 3.55, fc="#FFFFFF", ec=C_PURPLE, lw=0.82, rad=0.45, zorder=4)
    ax.text(18.05, 9.08, "AHEPA Track 2 OOD (ds004504, CC0 v1.0.8)\n"
                         r"$N=88$ (36 AD, 23 FTD, 29 CN) | 19-ch $A_1A_2$ | EC",
            ha="center", va="center", fontsize=4.25, color=C_SLATE, linespacing=1.28, zorder=5)

    # --- C2: Two-Bound Tremor Partialization & Surrogates ---
    _hdr_card(ax, 34.3, 6.6, 32.6, 11.7, "CAR + Hjorth M1 Tremor Partialization & PSI", C_RED, ec=C_RED, fc="#FFFAFA", hh=2.6, fs=5.15)
    ax.text(44.2, 11.0,
            r"Zero-Lag $\Delta_{\mathrm{ZL}}$ (Nolte) vs. Wiener $\Delta_{\mathrm{WF}}$" "\n"
            r"Tikhonov $\mathbf{S}_{AA}+\lambda\mathbf{I}_3$ ($\lambda=0.05\,\mathrm{tr}/3$)" "\n"
            "200 epoch-common-phase nulls\n"
            r"4 nulls: $0.025$–$0.050$ | chirp*: $0.375$",
            ha="center", va="center", fontsize=4.35, color=C_SLATE, linespacing=1.36, zorder=5)
    # Mini bar glyph for null FPR vs coupled power (#12)
    bax = fig.add_axes([0.548, 0.126, 0.104, 0.100])
    bax.bar([0, 1, 2, 3, 4], [0.05, 0.05, 0.025, 0.375, 1.0],
            color=[C_TEAL, C_TEAL, C_TEAL, C_AMBER_BD, C_RED], width=0.68, edgecolor=C_SLATE, lw=0.35)
    bax.axhline(0.05, color="black", ls="--", lw=0.5)
    bax.set_ylim(0, 1.18)
    bax.set_xticks([0, 1, 2, 3, 4])
    bax.set_xticklabels(["W", "AR", "Env", "Ch*", "Cpl"], fontsize=3.7, color=C_SLATE)
    bax.set_yticks([0, 0.5, 1.0])
    bax.set_yticklabels(["0", ".5", "1"], fontsize=3.7, color=C_MUTED)
    for sp in ("top", "right"):
        bax.spines[sp].set_visible(False)
    bax.spines["left"].set_linewidth(0.4)
    bax.spines["bottom"].set_linewidth(0.4)
    bax.tick_params(length=1.0, pad=0.8)
    bax.set_title("FPR / Power", fontsize=3.9, pad=1.0, color=C_RED, fontweight="bold")

    # --- C3: FP-CSW Conformal Sets + OOD Gate + Subgroup Audits ---
    _hdr_card(ax, 69.5, 6.6, 28.3, 11.7, "FP-CSW, ON/OFF ICC, 4G Parity & OOD Audit", C_ORANGE, ec=C_ORANGE, fc="#FFFBF6", hh=2.6, fs=5.2)
    _rbox(ax, 70.5, 7.4, 13.0, 7.6, fc="#FFFFFF", ec=C_ORANGE, lw=0.72, rad=0.45, zorder=4)
    ax.text(77.0, 11.2, "CV+ Mondrian\n"
                        r"$\alpha\in\{.10,.15,.20\}$" "\n"
                        "Iowa: 83.2% sel.\n(86.6% set cov.)\nvs. matched CC-Naive",
            ha="center", va="center", fontsize=4.25, color=C_SLATE, linespacing=1.28, zorder=5)
    _rbox(ax, 84.1, 7.4, 12.7, 7.6, fc="#FFFFFF", ec=C_PURPLE, lw=0.72, rad=0.45, zorder=4)
    ax.text(90.45, 11.2, "OOD & Audits\n"
                         "Scalar Maha (0.46)\n"
                         "LOSO EC: 0.690\n"
                         "(6.9% CN alarms)\nMoCA/NAART/Sex",
            ha="center", va="center", fontsize=4.25, color=C_SLATE, linespacing=1.28, zorder=5)

    # Arrows Band C + #8 U-loop return from B3 down to C3
    _arr(ax, (31.9, 13.2), (34.2, 13.2), col=C_ORANGE, lw=0.95)
    _arr(ax, (31.9, 14.3), (35.0, 21.4), col=C_ORANGE, lw=0.75, ls="--", rad=-0.08)
    _arr(ax, (67.0, 12.4), (69.4, 12.4), col=C_RED, lw=0.95)
    _arr(ax, (83.6, 21.5), (83.6, 18.4), col=C_NAVY, lw=0.95)
    # Dashed AHEPA -> OOD visual feed beneath boxes
    _arr(ax, (18.0, 7.2), (88.0, 7.2), col=C_PURPLE, lw=0.68, ls=":", rad=0.055)

    # =========================================================================
    # #14: Bottom Dark Reproducibility, Open-Science & Exclusion Strip
    # =========================================================================
    _rbox(ax, 0.7, 0.85, 98.6, 3.8, fc=C_NAVY, ec=C_NAVY, lw=0.5, rad=0.6, zorder=2)
    ax.text(50.0, 2.75,
            "Reproducibility:  N = 287 unique (312 rec., 0 overlap)  |  "
            "*Excl.: ds007020, ds002778, ds006036  |  "
            "TF32 = False (fp32/fp64)  |  "
            "2,000-bootstrap CIs & Holm-Bonferroni  |  "
            "TRIPOD+AI  |  MIT Code",
            ha="center", va="center", fontsize=4.55, color="white", fontweight="bold", zorder=3)

    pdf_p = FIG_DIR / "fig1_spectrohelmert_v8.pdf"
    png_p = FIG_DIR / "fig1_spectrohelmert_v8.png"
    fig.savefig(pdf_p, pad_inches=0.02)
    fig.savefig(png_p, dpi=600, pad_inches=0.02)
    plt.close(fig)
    print(f"  [SAVED] {pdf_p.name} & {png_p.name} ({W_IN}x{H_IN} in, JNE)")

    # =========================================================================
    # Synced Editable Draw.io XML (exact 3-band, 3-zone, highlighted ribbon!)
    # =========================================================================
    _write_drawio_v4(FIG_DIR / "fig1_spectrohelmert_v8.drawio")


def _write_drawio_v4(out_path: Path) -> None:
    cells = ['<mxCell id="0"/>', '<mxCell id="1" parent="0"/>']

    # 3 pastel horizontal swimlanes (#1)
    lanes = [
        ("laneA", "A  Acquisition, QC &amp; Signal Prep", 10, 34, 1080, 170, "#F2F7FD", "#B8D2EC"),
        ("laneB", "B  Dual Reference-Invariant Engine &amp; Fusion", 10, 214, 1080, 186, "#F1F8F6", "#A9D6CC"),
        ("laneC", "C  Frozen External Shift, Tremor &amp; Conformal Audit", 10, 410, 1080, 152, "#FFF6EE", "#E6B17E"),
    ]
    for lid, llbl, x, y, w, h, fc, ec in lanes:
        cells.append(
            f'<mxCell id="{lid}" value="{llbl}" style="swimlane;horizontal=0;startSize=26;'
            f'fillColor={fc};strokeColor={ec};strokeWidth=1.5;fontColor={C_NAVY};fontStyle=1;fontSize=10;rounded=1;" '
            f'vertex="1" parent="1"><mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>'
        )

    # Top banner
    cells.append(
        f'<mxCell id="banner" value="SpectroHelmert &amp; FP-CSW: End-to-End Reference-Invariant Pipeline Across Three CC0 OpenNeuro Cohorts" '
        f'style="text;html=1;align=center;verticalAlign=middle;fontStyle=1;fontSize=13;fontColor={C_NAVY};" '
        f'vertex="1" parent="1"><mxGeometry x="10" y="4" width="1080" height="24" as="geometry"/></mxCell>'
    )

    # 3 vertical dashed workflow zones (#15)
    for zid, zlbl, zx, zw, zcol in [
        ("z1", "Zone 1: Multi-Site Cohorts, Montage &amp; QC", 42, 316, C_BLUE_SEC),
        ("z2", "Zone 2: Preprocessing &amp; Dual Spectral-Riemannian Streams", 370, 368, C_TEAL),
        ("z3", "Zone 3: Fusion, Attribution &amp; Reliability", 750, 330, C_ORANGE),
    ]:
        cells.append(
            f'<mxCell id="{zid}" value="{zlbl}" style="rounded=1;dashed=1;dashPattern=4 3;verticalAlign=top;'
            f'fillColor=none;strokeColor={zcol};strokeWidth=1.2;fontColor={zcol};fontStyle=1;fontSize=10;spacingTop=2;" '
            f'vertex="1" parent="1"><mxGeometry x="{zx}" y="38" width="{zw}" height="520" as="geometry"/></mxCell>'
        )

    nodes = [
        # Band A
        ("a1", "Multi-Site Cohorts &amp; Sensor Geometry<br/>Scalp 10-10 Cap (Pz, CPz, A1-A2, C3/C4)<br/>3-Axis Hand Accel (x,y,z) | QC Funnel: 6 -&gt; Excl. 3* -&gt; 3 CC0 (N=287)", 54, 64, 292, 124, "#FFFFFF", C_BLUE),
        ("a2", "Three Standardized Preprocessing Arms<br/>Real Iowa ds004584 EO (C3/Cz) | 2x2 Cleaning<br/>P1: Minimal BPF+Notch | P2: Autoreject | P3: AR+ICLabel", 384, 64, 340, 124, "#FFFFFF", C_TEAL),
        ("a3", "Real 61-Ch Contrast &amp; Disjoint CV<br/>PD-HC (theta-alpha) Scalp Topography<br/>8-Fold Subject-Disjoint CV (Stratified: PD/HC, MoCA&gt;=26)", 764, 64, 302, 124, "#FFFFFF", C_NAVY),
        # Band B
        ("b1", "Iowa Train (ds004584, CC0 v1.0.0)<br/>N=149 (100 PD, 49 HC; 36.9% F) | Pz-ref | EO | 500 Hz<br/>Project-First Helmert: Q^T(x - v_ref 1) = Q^T x in R^(C-1)<br/>312/312 Rec. | Swap err med &lt;= 8.92e-16 | 0/312 Tyler NaNs", 54, 236, 292, 146, "#E7F4F1", C_TEAL),
        ("b2", "Stream 1: PartCoh-LogFOOOF (fp32, TF32=False)<br/>2-45 Hz Fixed log10 PSD | Scalp-cent. ApOff &amp; HC ApExp<br/>Osc. resid. + PARCOR(6) | 8-fold x 10 seeds (Iowa only)", 384, 232, 340, 72, "#FFFFFF", C_BLUE),
        ("b3", "Stream 2: Helmert-BuresEEG (fp64 LAPACK, 1-thread)<br/>Post-Helmert Huber/Tyler C_b SPD | 6-band (r=20) + 5 ER<br/>BW Barycenter B_src &amp; Monge T_gamma (gamma=0.70) | 0 target labels", 384, 314, 340, 72, "#FFFFFF", C_TEAL),
        ("b4", "SpectroHelmert Fusion &amp; Model Selection<br/>Temp-Clamped Equal-z (T&gt;=1.0, 0 wt DoF) vs shrunk convex<br/>Exact Procrustes TSA-AIRM + 16 baselines<br/>Rank #1: 2.79 (12 UNM) | BalAcc 74.5% | AIRM EC-OFF: 0.842", 764, 236, 302, 146, "#FFFFFF", C_NAVY),
        # Band C (#3 Highlighted Orange Ribbon!)
        ("c1", "Frozen External Cohorts (0 Target Labels)<br/>UNM (ds003490, CC0 v1.1.0): N=50 (75 ses ON/OFF), CPz + 3-axis Acc<br/>AHEPA (ds004504, CC0 v1.0.8): N=88 (36 AD, 23 FTD, 29 CN), 19-ch A1-A2", 54, 432, 292, 114, "#FFFBF6", C_ORANGE),
        ("c2", "Two-Bound Tremor Partialization &amp; Null Cal.<br/>Zero-Lag Nolte vs Full Wiener | S_AA + lambda I_3<br/>Hjorth M1 + Bin-wise PSI + 200 Nulls (0.025-0.050)<br/>Disclosed crossing-chirp FPR*: 0.375 | Coupled power: 1.000", 384, 432, 340, 114, "#FFFAFA", C_RED),
        ("c3", "FP-CSW Reliability, OOD &amp; Fairness Audits<br/>CV+ Mondrian + 1-wk ON/OFF ICC + 4G parity (0.0-1.0 pp)<br/>Scalar Maha (0.46) | LOSO EC Spectral OOD: 0.690 (6.9% CN)<br/>MoCA-resid 0.762 | PD-OFF NAART rho=-0.556 | Sex gap disclosed", 764, 432, 302, 114, "#FFFBF6", C_ORANGE),
    ]
    for nid, lbl, x, y, w, h, fc, ec in nodes:
        cells.append(
            f'<mxCell id="{nid}" value="{sax.escape(lbl)}" style="rounded=1;whiteSpace=wrap;html=1;'
            f'fillColor={fc};strokeColor={ec};strokeWidth=2;fontColor={C_SLATE};fontSize=9.5;fontFamily=Times New Roman;" '
            f'vertex="1" parent="1"><mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>'
        )

    # Bottom footer strip (#14)
    cells.append(
        f'<mxCell id="footer" value="Reproducibility &amp; Standards: N=287 unique (312 rec., 0 overlap) | *Excluded: ds007020, ds002778, ds006036 | TF32=False (fp32/fp64) | 2,000-bootstrap CIs &amp; Holm-Bonferroni | TRIPOD+AI | MIT Code" '
        f'style="rounded=1;whiteSpace=wrap;html=1;fillColor={C_NAVY};strokeColor={C_NAVY};fontColor=#FFFFFF;fontStyle=1;fontSize=9.5;fontFamily=Times New Roman;" '
        f'vertex="1" parent="1"><mxGeometry x="10" y="570" width="1080" height="32" as="geometry"/></mxCell>'
    )

    edges = [
        ("a1", "a2", C_NAVY, ""), ("a2", "a3", C_NAVY, ""),
        ("a1", "b1", C_BLUE, ""), ("a2", "b2", C_TEAL, ""), ("a3", "b4", C_NAVY, ""),
        ("b1", "b2", C_BLUE, ""), ("b1", "b3", C_TEAL, ""),
        ("b2", "b4", C_BLUE, ""), ("b3", "b4", C_TEAL, ""),
        ("c1", "c2", C_ORANGE, ""), ("c1", "b3", C_ORANGE, "dashed=1;"),
        ("c2", "c3", C_RED, ""), ("b4", "c3", C_NAVY, ""),
    ]
    for i, (s, d, col, extra) in enumerate(edges):
        cells.append(
            f'<mxCell id="e{i}" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;'
            f'html=1;strokeColor={col};strokeWidth=1.6;endArrow=block;{extra}" '
            f'edge="1" parent="1" source="{s}" target="{d}"><mxGeometry relative="1" as="geometry"/></mxCell>'
        )

    xml = (
        '<mxfile host="app.diagrams.net"><diagram name="SpectroHelmert_v4">'
        '<mxGraphModel dx="1150" dy="660" grid="1" gridSize="10" page="1" pageWidth="1100" pageHeight="615">'
        f'<root>{"".join(cells)}</root></mxGraphModel></diagram></mxfile>'
    )
    out_path.write_text(xml, encoding="utf-8")
    print(f"  [SAVED] {out_path.name}")


if __name__ == "__main__":
    generate_fig1_v4_and_drawio()

