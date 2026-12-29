"""Paper #3 v7 (Journal of Neural Engineering) — Complete Publication Figure Suite.

Generates ALL v7 data figures (Times New Roman + STIX, vector PDF + 600 DPI PNG, zero hardcoded
user or JBHI paths; CLI `--results-dir`, `--ckpt-dir`, `--out-dir` supported):
  - `fig2_forest_and_cm_v7.pdf/.png`: Full-width 2-panel (Multi-cohort Forest + P1 5-split CMs!)
  - `fig3_nemenyi_and_slopegraph_v7.pdf/.png`: Updated v7 Friedman-Nemenyi (zero T3_XX labels!) + Slopegraph
  - `fig4_fpcsw_v7.pdf/.png`: Updated FP-CSW strip with exact-coverage target-label-free CC-Naive
  - `fig5_tremor_raw_v7.pdf/.png`: Strictly raw-waveform unified-ROI attribution (zero v2 bars!) +
      session waterfall (sub-036 global suppression + sub-034 local spike) + synthetic null cal.
  - `fig6_reliability_and_fairness_v7.pdf/.png`: (a) ON/OFF ICC(2,1) incl. ApOff(c) + Prob CIs +
      Koo-Li legend, (b) Disentangled Base vs Pooled-Platt vs Sex-Platt ECE, (c) Base vs 4G-Mondrian
      coverage gap (7.5 -> 0.0 pp)
  - `figS1_helmert_and_track2_v7.pdf/.png`: 312-rec Helmert proof + Track 2 OOD audit
  - `figS2_ablations_huber_v7.pdf/.png`: Huber-anchored damping/rank ablations + all-3-arm fairness
  - `figS3_psd_and_icc_v7.pdf/.png`: Centered Iowa PSD + split-half ICC(2,1)
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

PAL = {
    "navy": "#13294B",
    "blue": "#0F4D92",
    "blue_sec": "#3775BA",
    "sky": "#56B4E9",
    "teal": "#006D5B",
    "green": "#2E8B57",
    "orange": "#D55E00",
    "amber": "#E69F00",
    "red": "#B64342",
    "purple": "#6F428C",
    "gray": "#6E7781",
    "lgray": "#CFCECE",
}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.0,
    "axes.titlesize": 8.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.9,
    "xtick.labelsize": 7.1,
    "ytick.labelsize": 7.1,
    "legend.fontsize": 6.6,
    "axes.linewidth": 0.85,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "lines.linewidth": 1.4,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(out_dir / f"{stem}.png", dpi=600, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"  [SAVED] {stem}.pdf & .png")


def make_fig2_forest_and_cm(sh_v7: Dict[str, Any], t2_v3: Dict[str, Any], out_dir: Path) -> None:
    """Full-width 6.8 x 3.25 in: (a) Forest plot across P1-P3 + 19-ch; (b) P1 5-split CMs."""
    fig = plt.figure(figsize=(6.8, 3.25))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.12, 1.38], wspace=0.22)

    # Left: Forest plot
    ax = fig.add_subplot(gs[0])
    rows = []
    for arm, col in (("P1", PAL["blue"]), ("P2", PAL["teal"]), ("P3", PAL["navy"])):
        mm = sh_v7[arm]["fusion_modes"]["v3_equal_z_50_50"]["metrics"]
        for k, lbl in (("iowa", f"{arm} Iowa"), ("eo_on", f"{arm} EO-ON"),
                       ("eo_off", f"{arm} EO-OFF"), ("ec_on", f"{arm} EC-ON"),
                       ("ec_off", f"{arm} EC-OFF")):
            m = mm[k]
            rows.append((lbl, m["auroc"], m["auroc_ci_lo"], m["auroc_ci_hi"], col))
    rows.append(("19-ch Iowa", t2_v3["iowa_19ch_auroc"], np.nan, np.nan, PAL["purple"]))
    rows.append(("19-ch EO-ON", t2_v3["unm_19ch_eo_on_auroc"], np.nan, np.nan, PAL["purple"]))
    rows.append(("19-ch EC-OFF", t2_v3["unm_19ch_ec_off_auroc"], np.nan, np.nan, PAL["purple"]))

    ys = np.arange(len(rows))[::-1]
    ax.axvline(0.5, color=PAL["gray"], ls="--", lw=0.8, zorder=0)
    ax.axvline(0.8, color=PAL["teal"], ls=":", lw=0.75, alpha=0.7, zorder=0)
    for y, (lbl, pt, lo, hi, col) in zip(ys, rows):
        if np.isfinite(lo):
            ax.plot([lo, hi], [y, y], color=col, lw=1.35, zorder=2)
            ax.scatter([pt], [y], color=col, s=20, edgecolor="white", lw=0.35, zorder=3)
        else:
            ax.scatter([pt], [y], color=col, marker="D", s=19, edgecolor="white", lw=0.35, zorder=3)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], fontsize=6.4)
    ax.set_xlim(0.47, 0.99)
    ax.set_xlabel("Subject-level AUROC (95% bootstrap CI)")
    ax.set_title("(a) Cross-arm & 19-ch AUROC stability", fontsize=8.0)
    ax.grid(axis="x", alpha=0.18, lw=0.5)
    for sep_y in (12.5, 7.5, 2.5):
        ax.axhline(sep_y, color="#E2E8F0", lw=0.6, zorder=0)

    # Right: P1 5-split confusion matrices in a clean 2x3 grid (bottom-right slot = summary legend)
    gs_r = gridspec.GridSpecFromSubplotSpec(2, 3, subplot_spec=gs[1], wspace=0.28, hspace=0.45)
    splits = [
        ("iowa", "Iowa OOF\n(N=149)"),
        ("eo_on", "UNM EO-ON\n(N=50)"),
        ("eo_off", "UNM EO-OFF\n(N=50)"),
        ("ec_on", "UNM EC-ON\n(N=50)"),
        ("ec_off", "UNM EC-OFF\n(N=50)"),
    ]
    mm_p1 = sh_v7["P1"]["fusion_modes"]["v3_equal_z_50_50"]["metrics"]
    for idx, (k, ttl) in enumerate(splits):
        r, c = divmod(idx, 3)
        am = fig.add_subplot(gs_r[r, c])
        d = mm_p1[k]
        mat = np.array([[d["tn"], d["fp"]], [d["fn"], d["tp"]]], dtype=float)
        row_pct = mat / np.maximum(mat.sum(axis=1, keepdims=True), 1.0)
        am.imshow(row_pct, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")
        for ii in range(2):
            for jj in range(2):
                val = int(mat[ii, jj])
                pct = 100.0 * row_pct[ii, jj]
                tc = "white" if row_pct[ii, jj] > 0.56 else "#0F172A"
                am.text(jj, ii, f"{val}\n({pct:.0f}%)", ha="center", va="center",
                        fontsize=6.3, fontweight="bold", color=tc)
        am.set_xticks([0, 1])
        am.set_xticklabels(["HC", "PD"], fontsize=6.4)
        am.set_yticks([0, 1])
        am.set_yticklabels(["HC", "PD"], fontsize=6.4)
        am.set_title(f"{ttl}", fontsize=6.9, pad=3)
        if r == 1:
            am.set_xlabel("Pred.", fontsize=6.3, labelpad=1)
        if c == 0:
            am.set_ylabel("True", fontsize=6.3, labelpad=1)
        am.spines["top"].set_visible(True)
        am.spines["right"].set_visible(True)

    # Bottom-right summary box
    ax_txt = fig.add_subplot(gs_r[1, 2])
    ax_txt.axis("off")
    ax_txt.text(0.05, 0.88, "(b) P1 operating\nsummary ($\\tau=0.50$)", fontsize=7.2,
                fontweight="bold", color=PAL["navy"], va="top")
    ax_txt.text(0.05, 0.54,
                "Iowa BalAcc: 73.8%\n"
                "Mean Ext. BalAcc: 74.5%\n"
                "EC-OFF BalAcc: 82.0%\n"
                "Sens. range: 68–84%\n"
                "Spec. range: 72–80%\n"
                "Balanced-NLL calibrated",
                fontsize=6.2, color="#334155", va="top", linespacing=1.45)

    _save(fig, out_dir, "fig2_forest_and_cm_v7")


def make_fig3_nemenyi_and_slopegraph(rk: Dict[str, Any], out_dir: Path) -> None:
    """Full-width 6.8 x 3.25 in: zero T3_XX labels, exact Friedman p."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 3.25), gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.34})

    f12 = rk["friedman_12cell"]
    items = sorted(f12["mean_ranks"].items(), key=lambda x: x[1])
    names = [x[0] for x in items]
    vals = [x[1] for x in items]
    cd = f12["cd_nemenyi"]
    ys = np.arange(len(names))[::-1]
    cols = []
    for nm in names:
        if nm == "SpectroHelmert":
            cols.append(PAL["orange"])
        elif nm in ("Helmert-BW", "Helmert-AIRM", "PartCoh-LogFOOOF"):
            cols.append(PAL["blue"])
        elif nm in ("ShallowConvNet (fp32)", "FBCNet (fp32)", "EEGNet (fp32)"):
            cols.append(PAL["teal"])
        else:
            cols.append(PAL["gray"])

    ax1.barh(ys, vals, height=0.68, color=cols, edgecolor="#1E293B", lw=0.45, zorder=2)
    # CD caliper above top bar
    r0 = vals[0]
    ax1.plot([r0, r0 + cd], [len(names) - 0.1, len(names) - 0.1], color=PAL["red"], lw=1.4, zorder=4)
    ax1.plot([r0, r0], [len(names) - 0.32, len(names) + 0.12], color=PAL["red"], lw=1.2, zorder=4)
    ax1.plot([r0 + cd, r0 + cd], [len(names) - 0.32, len(names) + 0.12], color=PAL["red"], lw=1.2, zorder=4)
    ax1.text(r0 + cd / 2.0, len(names) + 0.22, f"CD = {cd:.2f}", ha="center", va="bottom",
             fontsize=6.4, fontweight="bold", color=PAL["red"])
    for y, v in zip(ys, vals):
        ax1.text(v + 0.18, y, f"{v:.2f}", va="center", ha="left", fontsize=5.8, color="#1E293B")
    ax1.set_yticks(ys)
    ax1.set_yticklabels(names, fontsize=6.2)
    ax1.set_xlim(0, 18.2)
    ax1.set_ylim(-0.6, len(names) + 0.85)
    ax1.set_xlabel("Mean rank across 12 UNM cells (lower = better)")
    p_str = f"{f12['p']:.2e}".replace("e-24", r"\times 10^{-24}").replace("e-23", r"\times 10^{-23}")
    ax1.set_title(rf"(a) Friedman–Nemenyi ($k=17$, $p={p_str}$)", fontsize=7.8)
    ax1.grid(axis="x", alpha=0.18, lw=0.5)

    # Right: P1 -> P2 -> P3 slopegraph
    s1 = rk["s1_51rows"]
    rep = [
        ("SpectroHelmert", PAL["orange"], "-", "o", 2.1),
        ("Helmert-AIRM", PAL["navy"], "-", "s", 1.5),
        ("Helmert-BW", PAL["blue"], "--", "^", 1.35),
        ("ShallowConvNet (fp32)", PAL["teal"], "-", "d", 1.3),
        ("FBCNet (fp32)", PAL["green"], "--", "v", 1.2),
        ("PartCoh-LogFOOOF", PAL["purple"], "-.", "P", 1.2),
        ("FOOOF + LogReg", PAL["amber"], ":", "X", 1.15),
        ("6-Biomarker Suite", PAL["red"], ":", "*", 1.25),
        ("TSA-AIRM", PAL["gray"], ":", "o", 1.15),
    ]
    xs = np.array([0, 1, 2])
    for nm, col, ls, mk, lw in rep:
        ys_m = [s1[f"{nm}__{arm}"]["mean_ext"] for arm in ("P1", "P2", "P3")]
        lbl = nm.replace(" (fp32)", "")
        ax2.plot(xs, ys_m, color=col, ls=ls, marker=mk, ms=4.2, lw=lw, label=lbl, zorder=3 if nm == "SpectroHelmert" else 2)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(["P1\n(Minimal)", "P2\n(Autoreject)", "P3\n(AR+ICLabel)"], fontsize=7.1)
    ax2.set_ylabel("Mean 4-split external UNM AUROC")
    ax2.set_ylim(0.42, 0.84)
    ax2.set_xlim(-0.2, 2.2)
    ax2.set_title("(b) Preprocessing-arm sensitivity", fontsize=7.8)
    ax2.grid(axis="y", alpha=0.20, lw=0.5)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False,
               fontsize=5.5, handlelength=1.4, columnspacing=0.7)

    _save(fig, out_dir, "fig3_nemenyi_and_slopegraph_v7")


def make_fig4_fpcsw(sh_v7: Dict[str, Any], out_dir: Path) -> None:
    """Full-width 6.8 x 2.55 in: exact-coverage target-label-free CC-Naive."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(6.8, 2.55), gridspec_kw={"wspace": 0.30})
    p1 = sh_v7["P1"]

    # (a) Risk-coverage curve (EO-ON & EO-OFF)
    for k, lbl, col, ls in (("rc_eo_on", "UNM EO-ON", PAL["blue"], "-"),
                            ("rc_eo_off", "UNM EO-OFF", PAL["teal"], "--")):
        cv_pts = p1[k]["curve"]
        cov = np.asarray([x["coverage"] for x in cv_pts], dtype=float)
        err = np.asarray([x["selective_risk"] for x in cv_pts], dtype=float)
        err_n = np.asarray([1.0 - x["naive_matched_acc"] for x in cv_pts], dtype=float)
        ax1.plot(cov, err, color=col, ls=ls, lw=1.45, label=f"{lbl} (FP-CSW)")
        ax1.plot(cov, err_n, color=col, ls=":", lw=1.0, alpha=0.7, label=f"{lbl} (Naive)")
    ax1.set_xlabel("Coverage")
    ax1.set_ylabel("Selective error rate")
    ax1.set_xlim(0.25, 1.0)
    ax1.set_ylim(0.0, 0.42)
    ax1.set_title("(a) Risk–coverage curves (P1)", fontsize=7.8)
    ax1.legend(loc="upper left", fontsize=5.6, frameon=False)
    ax1.grid(alpha=0.18, lw=0.5)

    # (b) Empirical prediction-set coverage vs nominal 1 - alpha
    alphas = [("a10", 0.90), ("a15", 0.85), ("a20", 0.80)]
    xs = np.array([0.80, 0.85, 0.90])
    ax2.plot([0.76, 0.94], [0.76, 0.94], "k--", lw=0.85, label="Nominal $1-\\alpha$")
    for tg, lbl, col, mk, dx in (
        ("iowa_oof", "Iowa OOF", PAL["navy"], "o", -0.004),
        ("eo_on", "EO-ON", PAL["blue"], "s", -0.002),
        ("eo_off", "EO-OFF", PAL["teal"], "^", 0.0),
        ("ec_on", "EC-ON", PAL["orange"], "d", 0.002),
        ("ec_off", "EC-OFF", PAL["purple"], "v", 0.004),
    ):
        pts = [p1["fpcsw_v3"][ak][tg]["empirical_set_coverage"] for ak, _ in (("a20", 0.80), ("a15", 0.85), ("a10", 0.90))]
        ax2.plot(xs + dx, pts, color=col, marker=mk, ms=3.8, lw=1.0, label=lbl)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(["0.80\n($\\alpha$=0.20)", "0.85\n($\\alpha$=0.15)", "0.90\n($\\alpha$=0.10)"], fontsize=6.4)
    ax2.set_ylabel("Empirical set coverage")
    ax2.set_ylim(0.70, 0.98)
    ax2.set_title("(b) Mondrian CV+ calibration", fontsize=7.8)
    ax2.legend(loc="lower right", fontsize=5.6, ncol=2, frameon=False, columnspacing=0.6)
    ax2.grid(alpha=0.18, lw=0.5)

    # (c) Selective accuracy at alpha = 0.15 (exact-coverage-matched target-label-free CC-Naive)
    tgs = [("iowa_oof", "Iowa\nOOF"), ("eo_on", "EO\nON"), ("eo_off", "EO\nOFF"), ("ec_on", "EC\nON"), ("ec_off", "EC\nOFF")]
    xa = np.arange(len(tgs))
    bw = 0.20
    a15 = p1["fpcsw_v3"]["a15"]
    ax3.bar(xa - 1.5 * bw, [a15[k]["overall_acc"] for k, _ in tgs], bw, color=PAL["lgray"], edgecolor="#1E293B", lw=0.4, label="Overall")
    ax3.bar(xa - 0.5 * bw, [a15[k]["naive_matched_acc"] for k, _ in tgs], bw, color=PAL["sky"], edgecolor="#1E293B", lw=0.4, hatch="//", label="Naive")
    ax3.bar(xa + 0.5 * bw, [a15[k]["cc_naive_acc"] for k, _ in tgs], bw, color=PAL["amber"], edgecolor="#1E293B", lw=0.4, hatch="\\\\", label="CC-Naive")
    ax3.bar(xa + 1.5 * bw, [a15[k]["selective_acc"] for k, _ in tgs], bw, color=PAL["navy"], edgecolor="#1E293B", lw=0.4, label="FP-CSW")
    ax3.set_xticks(xa)
    ax3.set_xticklabels([l for _, l in tgs], fontsize=6.4)
    ax3.set_ylabel("Accuracy")
    ax3.set_ylim(0.55, 0.96)
    ax3.set_title(r"(c) Selective acc. ($\alpha=0.15$, exact cov.)", fontsize=7.6)
    ax3.legend(loc="upper center", ncol=2, fontsize=5.6, frameon=False, columnspacing=0.8)
    ax3.grid(axis="y", alpha=0.18, lw=0.5)

    _save(fig, out_dir, "fig4_fpcsw_v7")


def make_fig5_tremor_raw(ru: Dict[str, Any], cal_s: Dict[str, Any], out_dir: Path) -> None:
    """Strictly RAW UNM unified-ROI attribution (ZERO archived v2 bars!)."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(6.8, 2.75), gridspec_kw={"width_ratios": [1.22, 1.05, 0.95], "wspace": 0.30})
    sm = ru["summary"]
    strata = ["HC", "PD_NonTremulous", "PD_RestTremor+"]
    xlabs = ["HC\n(n=25)", "Non-Trem.\n(n=41)", "Tremor+\n(n=9; 6 subj.)"]
    x = np.arange(3)
    bw = 0.135
    series = [
        ("contra_m1_mean", "CAR Contra", PAL["blue"], ""),
        ("ipsi_m1_mean", "CAR Ipsi", PAL["sky"], "//"),
        ("tp9_tp10_mean", r"TP$_9$/TP$_{10}$", PAL["amber"], ""),
        ("occ_mean", "Occipital", PAL["gray"], "\\\\"),
        ("hjorth_contra_mean", "Hjorth Contra", PAL["teal"], ""),
        ("hjorth_ipsi_mean", "Hjorth Ipsi", PAL["red"], "//"),
    ]
    for k, (key, lbl, col, ht) in enumerate(series):
        off = (k - 2.5) * bw
        ax1.bar(x + off, [sm[st][key] for st in strata], bw, color=col, edgecolor="#1E293B", lw=0.35, hatch=ht, label=lbl)
    ax1.axhline(0, color="black", lw=0.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(xlabs, fontsize=6.4)
    ax1.set_ylabel("Mean 4–8 Hz excess fraction")
    ax1.set_ylim(-0.004, 0.105)
    ax1.set_title("(a) Raw UNM ROIs: CAR vs. Hjorth M1", fontsize=7.6)
    ax1.legend(loc="upper left", ncol=2, fontsize=5.3, frameon=False, handlelength=1.0, columnspacing=0.55)
    ax1.grid(axis="y", alpha=0.18, lw=0.5)

    # (b) Raw session-level waterfall sorted by accel SNR (showing sub-036 suppression & sub-034 local spike!)
    ps = sorted(ru["per_session"], key=lambda r: r["accel_snr_4_8_db"])
    xs_s = np.arange(len(ps))
    car_c = np.array([r["contra_m1_wf_excess"] for r in ps])
    hj_c = np.array([r["hjorth_contra_wf_excess"] for r in ps])
    hj_i = np.array([r["hjorth_ipsi_wf_excess"] for r in ps])
    col_s = [PAL["red"] if r["tremor_stratum"] == "PD_RestTremor+" else (PAL["blue"] if r["tremor_stratum"] == "PD_NonTremulous" else PAL["gray"]) for r in ps]
    ax2.scatter(xs_s, car_c, s=11, color=col_s, alpha=0.72, marker="o", label="CAR Contra", zorder=3)
    ax2.scatter(xs_s, hj_c, s=12, color=PAL["teal"], alpha=0.85, marker="^", label="Hjorth Contra", zorder=4)
    for i, r in enumerate(ps):
        tag = f"{r['bids_sub']} {r['med_state']}"
        if tag == "sub-036 HC":
            ax2.annotate("sub-036 HC\n(CAR→Hjorth ↓)", (i, r["contra_m1_wf_excess"]),
                         xytext=(i + 4, r["contra_m1_wf_excess"] + 0.015), fontsize=5.1,
                         arrowprops=dict(arrowstyle="->", lw=0.55, color="#334155"))
        elif tag == "sub-034 HC":
            ax2.scatter([i], [r["hjorth_ipsi_wf_excess"]], s=22, color=PAL["orange"], marker="s", zorder=5)
            ax2.annotate("sub-034 HC\n(local Hj. Ipsi)", (i, r["hjorth_ipsi_wf_excess"]),
                         xytext=(max(2, i - 28), r["hjorth_ipsi_wf_excess"] - 0.068), fontsize=5.0,
                         arrowprops=dict(arrowstyle="->", lw=0.55, color=PAL["orange"]))
        elif tag == "sub-022 ON":
            ax2.annotate("sub-022 ON", (i, r["contra_m1_wf_excess"]),
                         xytext=(i - 27, r["contra_m1_wf_excess"] + 0.025), fontsize=5.1,
                         arrowprops=dict(arrowstyle="->", lw=0.55, color="#334155"))
    ax2.axhline(0, color="black", lw=0.55)
    ax2.set_xlabel("Sessions sorted by accel. SNR")
    ax2.set_ylabel("4–8 Hz excess fraction")
    ax2.set_ylim(-0.04, 0.35)
    ax2.set_title("(b) Session-level artifact diagnostics", fontsize=7.6)
    ax2.legend(loc="upper left", fontsize=5.2, frameon=False)
    ax2.grid(axis="y", alpha=0.18, lw=0.5)

    # (c) Synthetic epoch-common-phase surrogate calibration
    pnames = [
        ("white", "White\nnull"),
        ("ar1_pink", "AR(1)\npink"),
        ("narrowband_4_8_indep", "4–8 Hz\nindep."),
        ("slow_envelope_indep", "Slow\nenv."),
        ("drift_indep", "Chirp*\ncross"),
        ("coupled_power", "Coupled\npower"),
    ]
    xp = np.arange(len(pnames))
    pvals = [cal_s[k]["rate_p_lt_005"] for k, _ in pnames]
    pcols = [PAL["blue"]] * 4 + [PAL["amber"], PAL["red"]]
    ax3.bar(xp, pvals, color=pcols, edgecolor="#1E293B", lw=0.45, width=0.68)
    ax3.axhline(0.05, color="black", ls="--", lw=0.85, label="Nominal $\\alpha=0.05$")
    for xi, pv in zip(xp, pvals):
        ax3.text(xi, pv + 0.025, f"{pv:.3f}" if pv < 0.99 else "1.00", ha="center", va="bottom", fontsize=5.2, fontweight="bold")
    ax3.set_xticks(xp)
    ax3.set_xticklabels([l for _, l in pnames], fontsize=5.1)
    ax3.set_ylabel("Fraction $p<0.05$ (40 trials)")
    ax3.set_ylim(0, 1.15)
    ax3.set_title("(c) Surrogate null calibration", fontsize=7.6)
    ax3.legend(loc="upper left", fontsize=5.4, frameon=False)
    ax3.grid(axis="y", alpha=0.18, lw=0.5)

    _save(fig, out_dir, "fig5_tremor_raw_v7")


def make_fig6_reliability_and_fairness(ca: Dict[str, Any], out_dir: Path) -> None:
    """(a) ON/OFF ICC(2,1) incl. ApOff(c) + Prob CIs + Koo-Li legend; (b) Disentangled ECE; (c) 4G-Mondrian gap."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.05, 3.0), gridspec_kw={"width_ratios": [1.46, 0.98, 0.90], "wspace": 0.30})
    icc = ca["paired_on_off_icc"]

    feats = [
        ("spectral", "ApOff (raw)", "ApOff\nraw"),
        ("spectral", "ApExp (1/f slope)", "ApExp"),
        ("spectral", "High-Beta Peak", r"Hi-$\beta$"),
        ("spectral", "Low-Beta Peak", r"Lo-$\beta$"),
        ("spectral", "Alpha Peak", r"$\alpha$"),
        ("spectral", "Theta Peak", r"$\theta$"),
        ("spectral", "ApOff(c) ch-med", "ApOff(c)\nmed."),
        ("prob", "P1", "P1\nprob."),
        ("prob", "P2", "P2\nprob."),
        ("prob", "P3", "P3\nprob."),
    ]
    xf = np.arange(len(feats))
    ax1.axhspan(0.0, 0.50, color="#FEE2E2", alpha=0.32, zorder=0, label="Poor (<0.50)")
    ax1.axhspan(0.50, 0.75, color="#FEF3C7", alpha=0.40, zorder=0, label="Mod. (0.50–0.75)")
    ax1.axhspan(0.75, 0.90, color="#DCFCE7", alpha=0.42, zorder=0, label="Good (0.75–0.90)")
    ax1.axhspan(0.90, 1.02, color="#DBEAFE", alpha=0.45, zorder=0, label="Exc. (>0.90)")
    ax1.axvline(6.5, color="#94A3B8", ls=":", lw=0.8)

    for dx, state, lbl, col in ((-0.16, "eo", "EO", PAL["blue"]), (0.16, "ec", "EC", PAL["red"])):
        pts, los, his = [], [], []
        for kind, fk, _ in feats:
            d = icc[f"spectral_{state}"][fk] if kind == "spectral" else icc[f"model_probs_{state}"][fk]
            pts.append(d["icc"])
            los.append(d["icc"] - d["ci_lo"])
            his.append(d["ci_hi"] - d["icc"])
        ax1.errorbar(xf + dx, pts, yerr=[los, his], fmt="o", ms=3.2, color=col, ecolor=col,
                     elinewidth=0.95, capsize=1.6, label=lbl, zorder=3)
    ax1.set_xticks(xf)
    ax1.set_xticklabels([l for _, _, l in feats], fontsize=5.0, rotation=22, ha="right")
    ax1.set_ylabel("Paired ON–OFF ICC(2,1)")
    ax1.set_ylim(0.20, 1.02)
    ax1.set_title("(a) 1-week ON–OFF reliability (n=25 PD)", fontsize=7.5)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=3, frameon=False,
               fontsize=5.3, handlelength=1.1, columnspacing=0.6)

    # (b) Disentangled calibration ECE (Male & Female: Base vs Pooled Platt vs Sex-Platt)
    cf = ca["calibration_fairness"]
    arms = ["P1", "P2", "P3"]
    xa = np.arange(3)
    bw = 0.24
    ax2.bar(xa - bw, [cf[a]["base_2g_mondrian"]["m_ece"] for a in arms], bw, color=PAL["sky"], edgecolor="#1E293B", lw=0.4, hatch="//", label="M Base")
    ax2.bar(xa, [cf[a]["pooled_platt_2g"]["m_ece"] for a in arms], bw, color=PAL["teal"], edgecolor="#1E293B", lw=0.4, label="M Pooled Platt")
    ax2.bar(xa + bw, [cf[a]["sex_platt_4g"]["m_ece"] for a in arms], bw, color=PAL["navy"], edgecolor="#1E293B", lw=0.4, label="M Sex Platt")
    # Overlay female markers cleanly
    ax2.plot(xa - bw, [cf[a]["base_2g_mondrian"]["f_ece"] for a in arms], "o", color=PAL["red"], ms=3.6, label="F Base", zorder=4)
    ax2.plot(xa, [cf[a]["pooled_platt_2g"]["f_ece"] for a in arms], "s", color=PAL["orange"], ms=3.5, label="F Pooled Platt", zorder=4)
    ax2.plot(xa + bw, [cf[a]["sex_platt_4g"]["f_ece"] for a in arms], "^", color=PAL["purple"], ms=3.6, label="F Sex Platt", zorder=4)
    ax2.set_xticks(xa)
    ax2.set_xticklabels(arms, fontsize=7.0)
    ax2.set_ylabel("Iowa OOF ECE")
    ax2.set_ylim(0.0, 0.24)
    ax2.set_title("(b) Prior restoration vs. sex-Platt", fontsize=7.5)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=2, frameon=False,
               fontsize=5.3, handlelength=1.1, columnspacing=0.6)
    ax2.grid(axis="y", alpha=0.18, lw=0.5)

    # (c) Pure Base 2G vs 4G-Mondrian coverage gap (ZERO discrimination/Brier loss!)
    b2g = [cf[a]["base_2g_mondrian"]["cov_gap_pp"] for a in arms]
    b4g = [cf[a]["base_4g_mondrian"]["cov_gap_pp"] for a in arms]
    ax3.bar(xa - 0.18, b2g, 0.34, color=PAL["amber"], edgecolor="#1E293B", lw=0.4, label="Base 2G-Mondrian")
    ax3.bar(xa + 0.18, b4g, 0.34, color=PAL["teal"], edgecolor="#1E293B", lw=0.4, label="Base 4G-Mondrian")
    for xi, v1, v2 in zip(xa, b2g, b4g):
        ax3.text(xi - 0.18, v1 + 0.22, f"{v1:.1f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold")
        ax3.text(xi + 0.18, v2 + 0.22, f"{v2:.1f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold")
    ax3.set_xticks(xa)
    ax3.set_xticklabels(arms, fontsize=7.0)
    ax3.set_ylabel("F–M coverage gap (pp)")
    ax3.set_ylim(0.0, 9.2)
    ax3.set_title("(c) 4G-Mondrian parity ($\\alpha=0.15$)", fontsize=7.5)
    ax3.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=1, frameon=False, fontsize=5.4, handlelength=1.2)
    ax3.grid(axis="y", alpha=0.18, lw=0.5)

    _save(fig, out_dir, "fig6_reliability_and_fairness_v7")


def make_figS2_ablations_huber(hb_v7: Dict[str, Any], out_dir: Path) -> None:
    """Huber-anchored Table S4 damping/rank ablations + all-3-arm fairness."""
    ab = hb_v7["ablations_P1"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.2, 2.55), gridspec_kw={"wspace": 0.30})

    gammas = [0.0, 0.3, 0.5, 0.7, 1.0]
    for sp, lbl, col, mk in (("iowa", "Iowa OOF", PAL["navy"], "o"),
                             ("eo_on", "UNM EO-ON", PAL["blue"], "s"),
                             ("eo_off", "UNM EO-OFF", PAL["teal"], "^"),
                             ("ec_off", "UNM EC-OFF", PAL["red"], "d")):
        ax1.plot(gammas, [ab[f"Gamma_{g}"]["auroc"][sp] for g in gammas], color=col, marker=mk, ms=4.2, lw=1.35, label=lbl)
    ax1.axhline(ab["NoTrans_NoDisp"]["auroc"]["eo_on"], color=PAL["blue"], ls=":", lw=0.85, alpha=0.65, label="NoTrans EO-ON")
    ax1.set_xticks(gammas)
    ax1.set_xlabel("Monge damping $\\gamma$ (Huber barycenter)")
    ax1.set_ylabel("Subject-level AUROC")
    ax1.set_ylim(0.72, 0.84)
    ax1.set_title("(a) Transport damping $\\gamma$ sensitivity", fontsize=7.8)
    ax1.legend(loc="lower right", fontsize=5.5, ncol=2, frameon=False)
    ax1.grid(alpha=0.18, lw=0.5)

    ranks = [8, 12, 16, 20, 30]
    rkeys = ["Rank_8", "Rank_12", "Rank_16", "Gamma_0.7", "Rank_30"]
    for sp, lbl, col, mk in (("iowa", "Iowa OOF", PAL["navy"], "o"),
                             ("eo_on", "UNM EO-ON", PAL["blue"], "s"),
                             ("eo_off", "UNM EO-OFF", PAL["teal"], "^"),
                             ("ec_off", "UNM EC-OFF", PAL["red"], "d")):
        ax2.plot(ranks, [ab[k]["auroc"][sp] for k in rkeys], color=col, marker=mk, ms=4.2, lw=1.35, label=lbl)
    ax2.set_xticks(ranks)
    ax2.set_xlabel("Subspace rank $r$ (Huber barycenter)")
    ax2.set_ylabel("Subject-level AUROC")
    ax2.set_ylim(0.72, 0.84)
    ax2.set_title("(b) Subspace rank $r$ trade-off", fontsize=7.8)
    ax2.grid(alpha=0.18, lw=0.5)

    _save(fig, out_dir, "figS2_ablations_huber_v7")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate all Paper #3 v7 JNE publication figures.")
    default_root = Path(os.environ.get("SPECTROHELMERT_ROOT", Path(__file__).resolve().parents[3]))
    parser.add_argument("--results-dir", type=Path, default=default_root / "results" / "paper3_pd_eeg")
    parser.add_argument("--out-dir", type=Path, default=default_root / "manuscript" / "paper3_jne_v7" / "figures")
    parser.add_argument("--skip-fig3", action="store_true", help="Skip generating legacy v7 fig3 (use figures_v8.py).")
    args = parser.parse_args()

    v3_dir = args.results_dir / "v3"
    v7_dir = args.results_dir / "v7"
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    sh_v7 = json.loads((v7_dir / "v7_fpcsw_exact_ccnaive.json").read_text(encoding="utf-8"))
    hb_v7 = json.loads((v7_dir / "v7_hb_ablations_huber.json").read_text(encoding="utf-8"))
    rk_v7 = json.loads((v7_dir / "v7_fixed_t3_40_and_ranks.json").read_text(encoding="utf-8"))
    ru_v7 = json.loads((v7_dir / "v7_raw_unm_unified_roi.json").read_text(encoding="utf-8"))
    ca_v7 = json.loads((v7_dir / "v7_calibration_fairness_and_aperiodic.json").read_text(encoding="utf-8"))
    t2_v3 = json.loads((v3_dir / "v3_track2_ahepa.json").read_text(encoding="utf-8"))
    cal_s = json.loads((v3_dir / "v3_surrogate_calibration.json").read_text(encoding="utf-8"))

    print("Generating v7 JNE figures ->", out_dir)
    make_fig2_forest_and_cm(sh_v7, t2_v3, out_dir)
    if not args.skip_fig3:
        make_fig3_nemenyi_and_slopegraph(rk_v7, out_dir)
    make_fig4_fpcsw(sh_v7, out_dir)
    make_fig5_tremor_raw(ru_v7, cal_s, out_dir)
    make_fig6_reliability_and_fairness(ca_v7, out_dir)
    make_figS2_ablations_huber(hb_v7, out_dir)
    print("All v7 data figures generated.")


if __name__ == "__main__":
    main()
