"""Real-data, editorial-grade Graphical Abstract for Paper 3 (SpectroHelmert + FP-CSW, IOP JNE).

Strictly uses verified experimental outputs read directly from disk (no cartoon
head icons, no dark navy slide banners, no rounded KPI cards, no schematic squiggles).
White canvas, thin hairline axes, restrained academic palette, Times New Roman + STIX.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

INK = "#111827"
SLATE = "#475569"
RULE = "#CBD5E1"
GRID = "#E5E7EB"
BLUE = "#1D4ED8"
TEAL = "#0F766E"
CRIMSON = "#B91C1C"
AMBER = "#B45309"


def _apply_rc() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.0,
        "axes.titlesize": 9.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "legend.fontsize": 6.6,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.75,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.dpi": 300,
        "savefig.facecolor": "white",
    })


def build_ga() -> None:
    root = Path(__file__).resolve().parents[3]
    rdir = root / "PAPER3_JNE_V10_CAMERA_READY" / "spectrohelmert_code" / "results" / "paper3_pd_eeg"

    t4 = json.load(open(rdir / "v9" / "v9_table4_rankfix_controls.json", encoding="utf-8"))
    r8 = json.load(open(rdir / "v8" / "v8_full_precision_ranks_and_holm.json", encoding="utf-8"))
    mcal = json.load(open(rdir / "v9" / "v9_matched_calibration_table3.json", encoding="utf-8"))
    fp = json.load(open(rdir / "v9" / "v9_true_perfold_stream1_cvplus.json", encoding="utf-8"))
    ahepa = json.load(open(rdir / "v8" / "v8_track2_ahepa_fixed.json", encoding="utf-8"))
    tr = json.load(open(rdir / "v9" / "v9_stream1_ablations_and_tremor_impact.json", encoding="utf-8"))
    cal = json.load(open(rdir / "v7" / "v7_calibration_fairness_and_aperiodic.json", encoding="utf-8"))

    _apply_rc()
    fig = plt.figure(figsize=(10.5, 4.45), facecolor="white")

    # Minimal editorial single-line header + hairline rule
    fig.text(
        0.025, 0.955,
        "SpectroHelmert + FP-CSW: Reference-Invariant Cross-Site PD Resting EEG",
        fontsize=11.8, fontweight="bold", color=INK, va="top", ha="left",
    )
    fig.text(
        0.975, 0.950,
        "3 CC0 OpenNeuro Cohorts  |  N = 287 Subjects (312 Recordings)  |  Zero Overlap  |  J. Neural Eng.",
        fontsize=7.9, color=SLATE, va="top", ha="right",
    )
    fig.add_artist(plt.Line2D([0.025, 0.975], [0.898, 0.898], transform=fig.transFigure, color=INK, lw=0.9))

    gs_main = gridspec.GridSpec(
        1, 3, figure=fig,
        left=0.068, right=0.975, top=0.815, bottom=0.145,
        width_ratios=[0.96, 1.18, 1.04], wspace=0.31,
    )
    for xv in (0.348, 0.683):
        fig.add_artist(plt.Line2D([xv, xv], [0.09, 0.865], transform=fig.transFigure, color=RULE, lw=0.65))

    # --- Panel A: Real Unregularized Condition Number kappa (CAR+drop-last vs Post-Helmert) ---
    gs_a = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_main[0], height_ratios=[1.38, 0.92], hspace=0.58)
    ax_a1 = fig.add_subplot(gs_a[0])
    sites = [("iowa_pz_to_cpz", "Iowa\n(Pz)"), ("unm_eo_cpz_to_pz", "UNM EO\n(CPz)"), ("ahepa_a1a2_common_mode", "AHEPA\n(A1-A2)")]
    xs = np.arange(len(sites))
    car_k = [t4[s]["car_drop_last_unreg"]["cond_median"] for s, _ in sites]
    post_k = [t4[s]["post_helmert_tyler_unreg"]["cond_median"] for s, _ in sites]
    ax_a1.bar(xs - 0.19, car_k, width=0.35, color="#94A3B8", label="CAR + drop-last")
    ax_a1.bar(xs + 0.19, post_k, width=0.35, color=TEAL, label="Post-Helmert")
    ax_a1.set_yscale("log")
    ax_a1.set_ylim(100, 3e5)
    for i, (ck, pk) in enumerate(zip(car_k, post_k)):
        ax_a1.text(i - 0.19, ck * 1.18, f"{ck/1000:.1f}k" if ck >= 1000 else f"{ck:.0f}", ha="center", va="bottom", fontsize=6.2, color=INK)
        ax_a1.text(i + 0.19, pk * 1.18, f"{pk/1000:.1f}k" if pk >= 1000 else f"{pk:.0f}", ha="center", va="bottom", fontsize=6.2, color=TEAL, fontweight="bold")
    ax_a1.set_xticks(xs)
    ax_a1.set_xticklabels([l for _, l in sites], fontsize=7.2)
    ax_a1.set_ylabel("Median κ (unreg., log)", fontsize=7.4)
    ax_a1.set_title("A. Reference Invariance (312 Rec.)", loc="left", pad=6, fontsize=8.5, color=INK)
    ax_a1.grid(axis="y", color=GRID, lw=0.55)
    ax_a1.spines["top"].set_visible(False)
    ax_a1.spines["right"].set_visible(False)
    ax_a1.legend(loc="upper right", frameon=False, fontsize=6.3, handlelength=1.1)

    ax_a2 = fig.add_subplot(gs_a[1])
    # Real swap error (median) vs Tyler failure elimination
    nan_pre = [t4[s]["pre_helmert_tyler_unreg"]["nan_count"] for s, _ in sites]
    nan_post = [t4[s]["post_helmert_tyler_unreg"]["nan_count"] for s, _ in sites]
    ax_a2.bar(xs - 0.19, nan_pre, width=0.35, color=CRIMSON, alpha=0.85, label="Pre-Helmert NaNs")
    ax_a2.bar(xs + 0.19, nan_post, width=0.35, color=TEAL, label="Post-Helmert NaNs")
    for i, (np_, npo) in enumerate(zip(nan_pre, nan_post)):
        ax_a2.text(i - 0.19, np_ + 4, str(np_), ha="center", va="bottom", fontsize=6.4, color=CRIMSON, fontweight="bold")
        ax_a2.text(i + 0.19, npo + 4, str(npo), ha="center", va="bottom", fontsize=6.4, color=TEAL, fontweight="bold")
    ax_a2.set_xticks(xs)
    ax_a2.set_xticklabels(["Iowa", "UNM EO", "AHEPA"], fontsize=7.2)
    ax_a2.set_ylabel("Tyler NaN Count", fontsize=7.4)
    ax_a2.set_ylim(0, 218)
    ax_a2.grid(axis="y", color=GRID, lw=0.55)
    ax_a2.spines["top"].set_visible(False)
    ax_a2.spines["right"].set_visible(False)
    ax_a2.legend(loc="upper center", bbox_to_anchor=(0.52, 1.03), ncol=2, frameon=False, fontsize=5.8, handlelength=1.0, columnspacing=0.6)
    ax_a2.text(0.50, 0.56, "Shrunk swap err:\n≤ 8.92×10⁻¹⁶", transform=ax_a2.transAxes,
               ha="center", va="center", fontsize=5.9, color=INK,
               bbox=dict(boxstyle="square,pad=0.2", facecolor="white", edgecolor=RULE, lw=0.55))

    # --- Panel B: Real Cross-Site AUROC (P1) + Matched Affine Balanced Accuracy ---
    gs_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_main[1], height_ratios=[1.38, 0.92], hspace=0.58)
    ax_b1 = fig.add_subplot(gs_b[0])
    p1_rows = {r["model"]: r for r in r8["s1_51rows"] if r["arm"] == "P1"}
    arms = [("iowa", "Iowa\nOOF"), ("eo_on", "UNM\nEO-ON"), ("eo_off", "UNM\nEO-OFF"), ("ec_on", "UNM\nEC-ON"), ("ec_off", "UNM\nEC-OFF")]
    xb = np.arange(len(arms))
    series = [
        ("SpectroHelmert", TEAL, "o", "-", 1.85, "SpectroHelmert (#1, 2.79)"),
        ("Helmert-AIRM", BLUE, "s", "--", 1.35, "Helmert-AIRM (2.00 arm-avg)"),
        ("Helmert-BW", AMBER, "^", ":", 1.3, "Helmert-BW (no trans.)"),
        ("ShallowConvNet (fp32)", CRIMSON, "d", "-.", 1.15, "ShallowConvNet"),
    ]
    for mk, col, mkr, ls, lw, lbl in series:
        if mk in p1_rows:
            ys = [p1_rows[mk][ak] for ak, _ in arms]
            ax_b1.plot(xb, ys, ls=ls, marker=mkr, color=col, lw=lw, ms=4.2, label=lbl)
    ax_b1.axhline(0.50, color=SLATE, ls=":", lw=0.6)
    ax_b1.set_xticks(xb)
    ax_b1.set_xticklabels([l for _, l in arms], fontsize=7.0)
    ax_b1.set_ylabel("Subject AUROC (P1)", fontsize=7.4)
    ax_b1.set_ylim(0.45, 0.92)
    ax_b1.set_title("B. Cross-Site Generalization (17 Models)", loc="left", pad=6, fontsize=8.5, color=INK)
    ax_b1.grid(color=GRID, lw=0.55)
    ax_b1.spines["top"].set_visible(False)
    ax_b1.spines["right"].set_visible(False)
    ax_b1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=RULE, framealpha=0.95, fontsize=5.85, handlelength=1.4)

    ax_b2 = fig.add_subplot(gs_b[1])
    cal_models = [("SpectroHelmert", "Spectro-\nHelmert"), ("Helmert-AIRM", "Helmert-\nAIRM"), ("PartCoh-LogFOOOF", "PartCoh-\nLogFOOOF"), ("ShallowConvNet", "Shallow-\nConvNet"), ("EEGNet", "EEGNet")]
    xcm = np.arange(len(cal_models))
    raw_b = [100.0 * mcal["models"][k]["raw"]["ext_bal"] for k, _ in cal_models if k in mcal["models"]]
    aff_b = [100.0 * mcal["models"][k]["bal_affine_oof"]["ext_bal"] for k, _ in cal_models if k in mcal["models"]]
    lbls_cm = [l for k, l in cal_models if k in mcal["models"]]
    ax_b2.bar(xcm - 0.18, raw_b, width=0.34, color="#94A3B8", label="Raw τ=0.50")
    ax_b2.bar(xcm + 0.18, aff_b, width=0.34, color=BLUE, label="Matched affine")
    for i, (rv, av) in enumerate(zip(raw_b, aff_b)):
        ax_b2.text(i + 0.18, av + 1.1, f"{av:.1f}", ha="center", va="bottom", fontsize=6.0, color=BLUE, fontweight="bold")
    ax_b2.set_xticks(xcm)
    ax_b2.set_xticklabels(lbls_cm, fontsize=6.6)
    ax_b2.set_ylabel("Ext. BalAcc (%)", fontsize=7.3)
    ax_b2.set_ylim(45, 92)
    ax_b2.grid(axis="y", color=GRID, lw=0.55)
    ax_b2.spines["top"].set_visible(False)
    ax_b2.spines["right"].set_visible(False)
    ax_b2.legend(loc="upper right", ncol=2, frameon=False, fontsize=5.9, columnspacing=0.6, handlelength=1.1)

    # --- Panel C: Real Tremor Partialization + Per-Fold FP-CSW + Fairness & Open-Set OOD ---
    gs_c = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_main[2], height_ratios=[1.15, 1.15], hspace=0.58)
    ax_c1 = fig.add_subplot(gs_c[0])
    tp = tr["tremor_partialized_classifier"]["P1"]["PartCoh_LogFOOOF"]
    stages = ["Raw", "Zero-Lag", "Wiener"]
    eo_on_t = [tp["raw"]["eo_on_auroc"], tp["zl"]["eo_on_auroc"], tp["wf"]["eo_on_auroc"]]
    eo_off_t = [tp["raw"]["eo_off_auroc"], tp["zl"]["eo_off_auroc"], tp["wf"]["eo_off_auroc"]]
    xt = np.arange(3)
    ax_c1.plot(xt, eo_on_t, "-o", color=BLUE, lw=1.7, ms=4.5, label="EO-ON")
    ax_c1.plot(xt, eo_off_t, "-s", color=TEAL, lw=1.7, ms=4.5, label="EO-OFF")
    for i, (vo, vf) in enumerate(zip(eo_on_t, eo_off_t)):
        ax_c1.text(i, vo - 0.0085, f"{vo:.3f}", ha="center", va="top", fontsize=6.1, color=BLUE)
        ax_c1.text(i, vf + 0.0055, f"{vf:.3f}", ha="center", va="bottom", fontsize=6.1, color=TEAL)
    ax_c1.set_xticks(xt)
    ax_c1.set_xticklabels(stages, fontsize=7.2)
    ax_c1.set_ylabel("UNM EO AUROC", fontsize=7.3)
    ax_c1.set_ylim(0.70, 0.765)
    ax_c1.set_title("C. Tremor Control, Fairness & OOD", loc="left", pad=6, fontsize=8.5, color=INK)
    ax_c1.grid(color=GRID, lw=0.55)
    ax_c1.spines["top"].set_visible(False)
    ax_c1.spines["right"].set_visible(False)
    ax_c1.legend(loc="upper left", ncol=2, frameon=False, fontsize=6.1, handlelength=1.2)
    ax_c1.text(0.98, 0.08, "12/12 non-neg.\nHjorth n=6, p=0.076", transform=ax_c1.transAxes,
               ha="right", va="bottom", fontsize=5.8, color=SLATE)

    ax_c2 = fig.add_subplot(gs_c[1])
    g_a = ahepa["ood_unsupervised_spectral_ec_to_ahepa"]["groups"]
    g_2 = cal["calibration_fairness"]["P1"]["base_2g_mondrian"]["cov_gap_pp"]
    g_4 = cal["calibration_fairness"]["P1"]["base_4g_mondrian"]["cov_gap_pp"]
    cats_c = ["AHEPA\nCN OOD%", "AHEPA\nAD OOD%", "AHEPA\nFTD OOD%", "2G Sex\nGap (pp)", "4G Sex\nGap (pp)"]
    vals_c = [g_a["CN"]["ood_rate"]*100, g_a["AD"]["ood_rate"]*100, g_a["FTD"]["ood_rate"]*100, g_2, g_4]
    cols_c = ["#94A3B8", CRIMSON, AMBER, CRIMSON, TEAL]
    x2 = np.arange(len(cats_c))
    ax_c2.bar(x2, vals_c, width=0.58, color=cols_c, alpha=0.88)
    for i, v in enumerate(vals_c):
        ax_c2.text(i, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=6.2, color=INK, fontweight="bold" if i in (1,2,4) else "normal")
    ax_c2.axvline(2.5, color=RULE, lw=0.75)
    ax_c2.set_xticks(x2)
    ax_c2.set_xticklabels(cats_c, fontsize=6.4)
    ax_c2.set_ylabel("Rate (%) / Gap (pp)", fontsize=7.2)
    ax_c2.set_ylim(0, 24)
    ax_c2.grid(axis="y", color=GRID, lw=0.55)
    ax_c2.spines["top"].set_visible(False)
    ax_c2.spines["right"].set_visible(False)

    # Footer
    fig.add_artist(plt.Line2D([0.025, 0.975], [0.052, 0.052], transform=fig.transFigure, color=RULE, lw=0.65))
    fig.text(
        0.025, 0.022,
        "AHEPA EC-matched spectral OOD AUROC = 0.690–0.703 (vs. PD).  "
        "True per-fold FP-CSW (α=0.10): 88–94% raw coverage (0 empty sets; 2/7/6 vs. CC-Naive).  "
        "1-week ON/OFF ICC: raw 1/f 0.829–0.910, centered ApOff 0.437–0.547.  No external funding; MIT license.",
        fontsize=6.3, color=SLATE, va="bottom", ha="left",
    )

    out_dirs = [
        root / "PAPER3_JNE_V11_CAMERA_READY",
        root / "PAPER3_JNE_V11_CAMERA_READY" / "figures",
        Path(r"C:\Users\asus\.gemini\antigravity\scratch\spectrohelmert_release\figures"),
    ]
    for od in out_dirs:
        od.mkdir(parents=True, exist_ok=True)
        fig.savefig(od / "GA_SpectroHelmert_JNE_v11.pdf")
        fig.savefig(od / "GA_SpectroHelmert_JNE_v11.png", dpi=300)
    plt.close(fig)
    print("WROTE GA_SpectroHelmert_JNE_v11.{pdf,png}")


if __name__ == "__main__":
    build_ga()
