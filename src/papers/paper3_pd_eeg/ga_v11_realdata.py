"""Graphical Abstract for Paper 3 (SpectroHelmert + FP-CSW, IOP JNE).

Adapted from the Top 5 benchmarked Nature/npj/Sci.Rep. cohort figures:
- 3-column Invariance -> Cross-Site -> Auditing spine (Nat. Commun. 2022)
- Subtle amber highlight band wrapping frozen external UNM testing (Nature Medicine 2026)
- Clean horizontal lollipop/bar endpoints (Nature Aging 2023)
- Pure white canvas, hairline borders, 100% real JSON plots (npj Digit. Med. 2024; Sci. Rep. 2024)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np

INK = "#111827"
SLATE = "#475569"
RULE = "#CBD5E1"
GRID = "#ECEFF3"
BLUE = "#1F4E79"
TEAL = "#0F766E"
RED = "#B91C1C"
AMBER = "#B45309"
EXT_BG = "#FFFBF2"
EXT_EC = "#E5B567"


def _apply_rc() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.0,
        "axes.titlesize": 8.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.4,
        "xtick.labelsize": 6.9,
        "ytick.labelsize": 6.9,
        "legend.fontsize": 6.0,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.72,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.dpi": 300,
        "savefig.facecolor": "white",
    })


def _stage_hdr(fig, x0: float, x1: float, y: float, num: str, title: str, color: str) -> None:
    fig.text(x0, y, f"{num}  {title}", fontsize=8.4, fontweight="bold", color=color, va="center", ha="left")
    fig.add_artist(plt.Line2D([x0, x1], [y - 0.022, y - 0.022], transform=fig.transFigure, color=color, lw=1.1))


def build_ga() -> None:
    root = Path(__file__).resolve().parents[3]
    rdir = root / "PAPER3_JNE_V10_CAMERA_READY" / "spectrohelmert_code" / "results" / "paper3_pd_eeg"

    t4 = json.load(open(rdir / "v9" / "v9_table4_rankfix_controls.json", encoding="utf-8"))
    r8 = json.load(open(rdir / "v8" / "v8_full_precision_ranks_and_holm.json", encoding="utf-8"))
    mcal = json.load(open(rdir / "v9" / "v9_matched_calibration_table3.json", encoding="utf-8"))
    ahepa = json.load(open(rdir / "v8" / "v8_track2_ahepa_fixed.json", encoding="utf-8"))
    tr = json.load(open(rdir / "v9" / "v9_stream1_ablations_and_tremor_impact.json", encoding="utf-8"))
    cal = json.load(open(rdir / "v7" / "v7_calibration_fairness_and_aperiodic.json", encoding="utf-8"))

    _apply_rc()
    fig = plt.figure(figsize=(10.6, 4.65), facecolor="white")

    # Minimal editorial header
    fig.text(0.022, 0.962, "SpectroHelmert + FP-CSW: Reference-Invariant Cross-Site PD Resting EEG",
             fontsize=11.8, fontweight="bold", color=INK, va="top", ha="left")
    fig.text(0.978, 0.955, "3 CC0 OpenNeuro Cohorts  |  N = 287 Subjects (312 Rec.)  |  Zero Overlap  |  J. Neural Eng.",
             fontsize=7.6, color=SLATE, va="top", ha="right")
    fig.add_artist(plt.Line2D([0.022, 0.978], [0.908, 0.908], transform=fig.transFigure, color=INK, lw=0.85))

    _stage_hdr(fig, 0.022, 0.312, 0.865, "1.", "Project-First Helmert Invariance", BLUE)
    _stage_hdr(fig, 0.344, 0.658, 0.865, "2.", "Frozen Cross-Site & Matched Calibration", AMBER)
    _stage_hdr(fig, 0.690, 0.978, 0.865, "3.", "Tremor, Fairness & Open-Set Audits", TEAL)

    for x_a, x_b in [(0.316, 0.340), (0.662, 0.686)]:
        fig.add_artist(FancyArrowPatch((x_a, 0.865), (x_b, 0.865), transform=fig.transFigure,
                                       arrowstyle="-|>,head_length=4.5,head_width=2.6", color=SLATE, lw=0.9))

    # Nature Medicine 2026 subtle amber band wrapping frozen external Stage 2
    fig.patches.append(Rectangle((0.336, 0.075), 0.328, 0.762, transform=fig.transFigure,
                                 facecolor=EXT_BG, edgecolor=EXT_EC, lw=0.8, zorder=0))

    # --- STAGE 1: Real log-kappa & Tyler NaN elimination (312 -> 0) ---
    sites = [("iowa_pz_to_cpz", "Iowa\n(Pz)"), ("unm_eo_cpz_to_pz", "UNM EO\n(CPz)"), ("ahepa_a1a2_common_mode", "AHEPA\n(A1-A2)")]
    xs = np.arange(3)
    ax_a1 = fig.add_axes([0.074, 0.455, 0.230, 0.340])
    car_k = [t4[s]["car_drop_last_unreg"]["cond_median"] for s, _ in sites]
    post_k = [t4[s]["post_helmert_tyler_unreg"]["cond_median"] for s, _ in sites]
    ax_a1.bar(xs - 0.19, car_k, width=0.35, color="#94A3B8", label="CAR + drop-last")
    ax_a1.bar(xs + 0.19, post_k, width=0.35, color=TEAL, label="Post-Helmert")
    ax_a1.set_yscale("log")
    ax_a1.set_ylim(100, 3e5)
    for i, (ck, pk) in enumerate(zip(car_k, post_k)):
        ax_a1.text(i - 0.19, ck * 1.18, f"{ck/1000:.1f}k" if ck >= 1000 else f"{ck:.0f}", ha="center", va="bottom", fontsize=6.0, color=INK)
        ax_a1.text(i + 0.19, pk * 1.18, f"{pk/1000:.1f}k" if pk >= 1000 else f"{pk:.0f}", ha="center", va="bottom", fontsize=6.0, color=TEAL, fontweight="bold")
    ax_a1.set_xticks(xs)
    ax_a1.set_xticklabels([l for _, l in sites], fontsize=6.8)
    ax_a1.set_ylabel("Median κ (unreg., log)", fontsize=6.9)
    ax_a1.set_title("a  Conditioning vs. CAR+drop-last", loc="left", pad=4, fontsize=7.5)
    ax_a1.grid(axis="y", color=GRID, lw=0.5)
    ax_a1.spines["top"].set_visible(False)
    ax_a1.spines["right"].set_visible(False)
    ax_a1.legend(loc="upper right", frameon=False, fontsize=5.9, handlelength=1.1)

    ax_a2 = fig.add_axes([0.074, 0.145, 0.230, 0.215])
    nan_pre = [t4[s]["pre_helmert_tyler_unreg"]["nan_count"] for s, _ in sites]
    nan_post = [t4[s]["post_helmert_tyler_unreg"]["nan_count"] for s, _ in sites]
    ax_a2.bar(xs - 0.19, nan_pre, width=0.35, color=RED, alpha=0.88, label="Pre-Helmert NaNs")
    ax_a2.bar(xs + 0.19, nan_post, width=0.35, color=TEAL, label="Post-Helmert NaNs")
    for i, (np_, npo) in enumerate(zip(nan_pre, nan_post)):
        ax_a2.text(i - 0.19, np_ + 5, str(np_), ha="center", va="bottom", fontsize=6.1, color=RED, fontweight="bold")
        ax_a2.text(i + 0.19, npo + 5, str(npo), ha="center", va="bottom", fontsize=6.1, color=TEAL, fontweight="bold")
    ax_a2.set_xticks(xs)
    ax_a2.set_xticklabels(["Iowa", "UNM EO", "AHEPA"], fontsize=6.8)
    ax_a2.set_ylabel("Tyler NaNs", fontsize=6.9)
    ax_a2.set_title("b  Rank-Deficiency Failures (312→0)", loc="left", pad=3, fontsize=7.4)
    ax_a2.set_ylim(0, 225)
    ax_a2.grid(axis="y", color=GRID, lw=0.5)
    ax_a2.spines["top"].set_visible(False)
    ax_a2.spines["right"].set_visible(False)
    ax_a2.legend(loc="upper center", bbox_to_anchor=(0.50, 1.03), ncol=2, frameon=False, fontsize=5.6, handlelength=1.0, columnspacing=0.6)
    ax_a2.text(0.50, 0.56, "Shrunk swap err:\n≤ 8.92×10⁻¹⁶", transform=ax_a2.transAxes,
               ha="center", va="center", fontsize=5.7, color=INK,
               bbox=dict(boxstyle="square,pad=0.18", facecolor="white", edgecolor=RULE, lw=0.5))

    # --- STAGE 2 (amber frozen external band): 5-arm AUROC + matched affine BalAcc ---
    ax_b1 = fig.add_axes([0.390, 0.455, 0.258, 0.340])
    ax_b1.set_facecolor(EXT_BG)
    p1_rows = {r["model"]: r for r in r8["s1_51rows"] if r["arm"] == "P1"}
    arms = [("iowa", "Iowa\nOOF"), ("eo_on", "UNM\nEO-ON"), ("eo_off", "UNM\nEO-OFF"), ("ec_on", "UNM\nEC-ON"), ("ec_off", "UNM\nEC-OFF")]
    xb = np.arange(5)
    for mk, col, mkr, ls, lw, lbl in [
        ("SpectroHelmert", TEAL, "o", "-", 1.8, "SpectroHelmert (#1, 2.79)"),
        ("Helmert-AIRM", BLUE, "s", "--", 1.3, "Helmert-AIRM (2.00 arm-avg)"),
        ("Helmert-BW", AMBER, "^", ":", 1.25, "Helmert-BW (no trans.)"),
        ("ShallowConvNet (fp32)", RED, "d", "-.", 1.1, "ShallowConvNet"),
    ]:
        if mk in p1_rows:
            ax_b1.plot(xb, [p1_rows[mk][ak] for ak, _ in arms], ls=ls, marker=mkr, color=col, lw=lw, ms=4.0, label=lbl)
    ax_b1.axhline(0.50, color=SLATE, ls=":", lw=0.6)
    ax_b1.set_xticks(xb)
    ax_b1.set_xticklabels([l for _, l in arms], fontsize=6.5)
    ax_b1.set_ylabel("Subject AUROC (P1)", fontsize=6.9)
    ax_b1.set_title("c  17-Model Frozen UNM Transfer", loc="left", pad=4, fontsize=7.5)
    ax_b1.set_ylim(0.45, 0.91)
    ax_b1.grid(color="#EBDDC3", lw=0.5)
    ax_b1.spines["top"].set_visible(False)
    ax_b1.spines["right"].set_visible(False)
    ax_b1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=EXT_EC, fontsize=5.55, handlelength=1.35)

    ax_b2 = fig.add_axes([0.390, 0.145, 0.258, 0.215])
    ax_b2.set_facecolor(EXT_BG)
    cal_models = [("SpectroHelmert", "Spectro-\nHelmert"), ("Helmert-AIRM", "Helmert-\nAIRM"), ("PartCoh-LogFOOOF", "PartCoh-\nLogFOOOF"), ("ShallowConvNet", "Shallow-\nConvNet"), ("EEGNet", "EEGNet")]
    xcm = np.arange(len(cal_models))
    raw_b = [100.0 * mcal["models"][k]["raw"]["ext_bal"] for k, _ in cal_models if k in mcal["models"]]
    aff_b = [100.0 * mcal["models"][k]["bal_affine_oof"]["ext_bal"] for k, _ in cal_models if k in mcal["models"]]
    ax_b2.bar(xcm - 0.18, raw_b, width=0.34, color="#94A3B8", label="Raw τ=0.50")
    ax_b2.bar(xcm + 0.18, aff_b, width=0.34, color=BLUE, label="Matched affine")
    for i, av in enumerate(aff_b):
        ax_b2.text(i + 0.18, av + 1.2, f"{av:.1f}", ha="center", va="bottom", fontsize=5.8, color=BLUE, fontweight="bold")
    ax_b2.set_xticks(xcm)
    ax_b2.set_xticklabels([l for k, l in cal_models if k in mcal["models"]], fontsize=6.1)
    ax_b2.set_ylabel("Ext. BalAcc (%)", fontsize=6.9)
    ax_b2.set_title("d  Matched Affine Calibration (Iowa-fit)", loc="left", pad=3, fontsize=7.4)
    ax_b2.set_ylim(45, 93)
    ax_b2.grid(axis="y", color="#EBDDC3", lw=0.5)
    ax_b2.spines["top"].set_visible(False)
    ax_b2.spines["right"].set_visible(False)
    ax_b2.legend(loc="upper right", ncol=2, frameon=False, fontsize=5.6, columnspacing=0.6, handlelength=1.1)

    # --- STAGE 3: Tremor partialization + AHEPA OOD & 2G/4G Sex Gap ---
    ax_c1 = fig.add_axes([0.742, 0.455, 0.228, 0.340])
    tp = tr["tremor_partialized_classifier"]["P1"]["PartCoh_LogFOOOF"]
    eo_on_t = [tp["raw"]["eo_on_auroc"], tp["zl"]["eo_on_auroc"], tp["wf"]["eo_on_auroc"]]
    eo_off_t = [tp["raw"]["eo_off_auroc"], tp["zl"]["eo_off_auroc"], tp["wf"]["eo_off_auroc"]]
    xt = np.arange(3)
    ax_c1.plot(xt, eo_on_t, "-o", color=BLUE, lw=1.7, ms=4.3, label="EO-ON")
    ax_c1.plot(xt, eo_off_t, "-s", color=TEAL, lw=1.7, ms=4.3, label="EO-OFF")
    for i, (vo, vf) in enumerate(zip(eo_on_t, eo_off_t)):
        ax_c1.text(i, vo - 0.004, f"{vo:.3f}", ha="center", va="top", fontsize=5.9, color=BLUE)
        ax_c1.text(i, vf + 0.003, f"{vf:.3f}", ha="center", va="bottom", fontsize=5.9, color=TEAL)
    ax_c1.set_xticks(xt)
    ax_c1.set_xticklabels(["Raw", "Zero-Lag", "Wiener"], fontsize=6.8)
    ax_c1.set_ylabel("UNM EO AUROC", fontsize=6.9)
    ax_c1.set_title("e  200-Surr. Tremor Partialization", loc="left", pad=4, fontsize=7.5)
    ax_c1.set_ylim(0.708, 0.758)
    ax_c1.grid(color=GRID, lw=0.5)
    ax_c1.spines["top"].set_visible(False)
    ax_c1.spines["right"].set_visible(False)
    ax_c1.legend(loc="upper left", ncol=2, frameon=False, fontsize=5.9, handlelength=1.2)
    ax_c1.text(0.98, 0.07, "12/12 non-neg.\nHjorth n=6, p=0.076", transform=ax_c1.transAxes,
               ha="right", va="bottom", fontsize=5.6, color=SLATE)

    ax_c2 = fig.add_axes([0.742, 0.145, 0.228, 0.215])
    g_a = ahepa["ood_unsupervised_spectral_ec_to_ahepa"]["groups"]
    g_2 = cal["calibration_fairness"]["P1"]["base_2g_mondrian"]["cov_gap_pp"]
    g_4 = cal["calibration_fairness"]["P1"]["base_4g_mondrian"]["cov_gap_pp"]
    cats_c = ["AHEPA\nCN %", "AHEPA\nAD %", "AHEPA\nFTD %", "2G Sex\nGap (pp)", "4G Sex\nGap (pp)"]
    vals_c = [g_a["CN"]["ood_rate"]*100, g_a["AD"]["ood_rate"]*100, g_a["FTD"]["ood_rate"]*100, g_2, g_4]
    cols_c = ["#94A3B8", RED, AMBER, RED, TEAL]
    x2 = np.arange(5)
    ax_c2.bar(x2, vals_c, width=0.56, color=cols_c, alpha=0.88)
    for i, v in enumerate(vals_c):
        ax_c2.text(i, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=6.0, color=INK, fontweight="bold" if i in (1, 2, 4) else "normal")
    ax_c2.axvline(2.5, color=RULE, lw=0.75)
    ax_c2.set_xticks(x2)
    ax_c2.set_xticklabels(cats_c, fontsize=6.0)
    ax_c2.set_ylabel("Rate % / pp", fontsize=6.8)
    ax_c2.set_title("f  Open-Set OOD & Sex-Parity Closure", loc="left", pad=3, fontsize=7.4)
    ax_c2.set_ylim(0, 24)
    ax_c2.grid(axis="y", color=GRID, lw=0.5)
    ax_c2.spines["top"].set_visible(False)
    ax_c2.spines["right"].set_visible(False)

    # Footer
    fig.add_artist(plt.Line2D([0.022, 0.978], [0.048, 0.048], transform=fig.transFigure, color=RULE, lw=0.65))
    fig.text(
        0.022, 0.017,
        "AHEPA EC-matched spectral OOD AUROC = 0.690–0.703 (vs. PD).  "
        "True per-fold FP-CSW (α=0.10): 88–94% coverage (0 empty; 2/7/6 vs. CC-Naive).  "
        "1-week ON/OFF ICC: raw 1/f 0.829–0.910, centered ApOff 0.437–0.547.  No external funding.",
        fontsize=6.0, color=SLATE, va="bottom", ha="left",
    )

    for od in [
        root / "PAPER3_JNE_V11_CAMERA_READY",
        root / "PAPER3_JNE_V11_CAMERA_READY" / "figures",
        Path(r"C:\Users\asus\.gemini\antigravity\scratch\spectrohelmert_release\figures"),
    ]:
        od.mkdir(parents=True, exist_ok=True)
        fig.savefig(od / "GA_SpectroHelmert_JNE_v11.pdf")
        fig.savefig(od / "GA_SpectroHelmert_JNE_v11.png", dpi=300)
    plt.close(fig)
    print("WROTE ADAPTED GA_SpectroHelmert_JNE_v11.{pdf,png}")


if __name__ == "__main__":
    build_ga()
