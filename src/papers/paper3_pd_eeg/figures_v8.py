"""Paper #3 v8 (Master Research Integrity Audit) — Updated Figures (`fig3` & `figS1`).

Regenerates strictly from verified `results/paper3_pd_eeg/v8/` JSON outputs:
  - `fig3_nemenyi_and_slopegraph_v8.pdf/.png`: Full-precision tie-preserving Friedman-Nemenyi
    (`k=17`, `p=4.93e-24`, `CD=7.13`, 8 exact ties) + P1-P3 slopegraph.
  - `figS1_helmert_and_track2_v8.pdf/.png`: (a) 312-rec Helmert swap proof (incl. CAR-ref AHEPA
    `0.297` pre-Helmert vs `8.32e-16` post-Helmert), (b) Track 2 OOD flagging rates with genuinely
    Iowa-EO-fit Spectral OOD (`0.490`) + UNM EC PD-ON LOSO (`0.690`), (c) Un-gated EO->EC FP(PD).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PAL = {
    "navy": "#13294B",
    "blue": "#0F4D92",
    "teal": "#006D5B",
    "green": "#2E8B57",
    "orange": "#D55E00",
    "amber": "#E69F00",
    "red": "#B64342",
    "purple": "#6F428C",
    "gray": "#6E7781",
}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.0,
    "axes.titlesize": 8.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.8,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 6.4,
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


def make_fig3_v8(rk: Dict[str, Any], out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 3.25), gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.34})

    f12 = rk["friedman_12cell"]
    items = sorted(f12["mean_ranks"].items(), key=lambda x: x[1])
    names = [x[0] for x in items]
    vals = [x[1] for x in items]
    cd = f12["nemenyi_cd"]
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
    p_str = f"{f12['friedman_p']:.2e}".replace("e-24", r"\times 10^{-24}").replace("e-23", r"\times 10^{-23}")
    ax1.set_title(rf"(a) Friedman–Nemenyi ($k=17$, $p={p_str}$)", fontsize=7.8)
    ax1.grid(axis="x", alpha=0.18, lw=0.5)

    # Index s1_51rows cleanly
    lookup = {(r["model"], r["arm"]): r["mean_ext"] for r in rk["s1_51rows"]}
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
        ys_m = [lookup[(nm, arm)] for arm in ("P1", "P2", "P3")]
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

    _save(fig, out_dir, "fig3_nemenyi_and_slopegraph_v8")


def make_figS1_v8(hs: Dict[str, Any], t2: Dict[str, Any], out_dir: Path) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.0, 2.50), gridspec_kw={"wspace": 0.32})

    # (a) 312-rec Helmert reference-swap error (log scale)
    cohorts = [("Iowa EO\n(149)", "iowa_pz_to_cpz"), ("UNM EO\n(75)", "unm_eo_cpz_to_pz"), ("AHEPA EC\n(88)", "ahepa_a1a2_common_mode")]
    xc = np.arange(3)
    pre_v = [hs[k]["pre_helmert_huber_rel_frob_median"] for _, k in cohorts]
    post_v = [hs[k]["post_helmert_cov_rel_frob_median"] for _, k in cohorts]
    ax1.bar(xc - 0.18, pre_v, width=0.35, color=PAL["red"], edgecolor="#1E293B", lw=0.45, label="Pre-Helmert Huber")
    ax1.bar(xc + 0.18, post_v, width=0.35, color=PAL["teal"], edgecolor="#1E293B", lw=0.45, label="Post-Helmert (Ours)")
    ax1.set_yscale("log")
    ax1.set_ylim(1e-17, 1e1)
    for xi, pv, qv in zip(xc, pre_v, post_v):
        ax1.text(xi - 0.18, pv * 1.8, f"{pv:.2f}", ha="center", va="bottom", fontsize=5.1, fontweight="bold", color=PAL["red"])
        ax1.text(xi + 0.18, qv * 2.2, f"{qv:.1e}", ha="center", va="bottom", fontsize=4.8, fontweight="bold", color=PAL["teal"])
    ax1.set_xticks(xc)
    ax1.set_xticklabels([l for l, _ in cohorts], fontsize=6.4)
    ax1.set_ylabel("Median rel. Frobenius error")
    ax1.set_title("(a) 312-rec. reference swap", fontsize=7.6)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, frameon=False, fontsize=5.4)
    ax1.grid(axis="y", alpha=0.18, lw=0.5)

    # (b) Track 2 OOD flagged rates on AHEPA (incl. FIXED Iowa-EO Spectral OOD!)
    grps = ["CN", "AD", "FTD"]
    xg = np.arange(3)
    bw = 0.21
    det_specs = [
        ("ood_per_fold_scalar_maha_eo_to_ahepa", "Scalar Maha (0.46)", PAL["gray"]),
        ("ood_unsupervised_dbw_eo_to_ahepa", r"$d_{\mathrm{BW}}$ (0.30)", PAL["navy"]),
        ("ood_unsupervised_spectral_iowa_to_ahepa", "EO Spec. (0.49)", PAL["orange"]),
        ("ood_unsupervised_spectral_ec_to_ahepa", "EC Spec. (0.69)", PAL["purple"]),
    ]
    for i, (dk, lbl, col) in enumerate(det_specs):
        vals = [t2[dk]["groups"][g]["ood_rate"] * 100.0 for g in grps]
        off = (i - 1.5) * bw
        ax2.bar(xg + off, vals, width=bw, color=col, edgecolor="#1E293B", lw=0.4, label=lbl)
        for xi, v in zip(xg, vals):
            if v >= 3.0:
                ax2.text(xi + off, v + 0.9, f"{v:.0f}%", ha="center", va="bottom", fontsize=4.3, fontweight="bold")
    ax2.set_xticks(xg)
    ax2.set_xticklabels(["CN\n(n=29)", "AD\n(n=36)", "FTD\n(n=23)"], fontsize=6.4)
    ax2.set_ylabel("OOD flagged rate (%)")
    ax2.set_ylim(0, 44)
    ax2.set_title("(b) Track 2 OOD detection", fontsize=7.6)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.24), ncol=2, frameon=False, fontsize=5.1, columnspacing=0.6)
    ax2.grid(axis="y", alpha=0.18, lw=0.5)

    # (c) Un-gated EO->EC FP(PD) rate at tau=0.50 with 95% Wilson CIs
    fpg = t2["ahepa_fp_groups_tau05"]
    pts = [fpg[g]["fp_pd_rate"] * 100.0 for g in grps]
    los = [pts[i] - fpg[grps[i]]["ci_lo"] * 100.0 for i in range(3)]
    his = [fpg[grps[i]]["ci_hi"] * 100.0 - pts[i] for i in range(3)]
    ax3.bar(xg, pts, width=0.58, color=[PAL["blue"], PAL["amber"], PAL["red"]], edgecolor="#1E293B", lw=0.45)
    ax3.errorbar(xg, pts, yerr=[los, his], fmt="none", ecolor="#0F172A", elinewidth=1.0, capsize=2.5)
    for xi, v, h in zip(xg, pts, his):
        ax3.text(xi, v + h + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=5.8, fontweight="bold")
    ax3.set_xticks(xg)
    ax3.set_xticklabels(["CN\n(n=29)", "AD\n(n=36)", "FTD\n(n=23)"], fontsize=6.4)
    ax3.set_ylabel("False-positive PD rate (%)")
    ax3.set_ylim(0, 78)
    ax3.set_title(rf"(c) Un-gated FP(PD), $\rho={t2['ahepa_spearman_prob_vs_mmse_rho']:.2f}$", fontsize=7.6)
    ax3.grid(axis="y", alpha=0.18, lw=0.5)

    _save(fig, out_dir, "figS1_helmert_and_track2_v8")


def main() -> None:
    default_root = Path(os.environ.get("SPECTROHELMERT_ROOT", Path(__file__).resolve().parents[3]))
    parser = argparse.ArgumentParser(description="Generate updated Paper #3 v8 figures (fig3 & figS1).")
    parser.add_argument("--results-dir", type=Path, default=default_root / "results" / "paper3_pd_eeg")
    parser.add_argument("--out-dir", type=Path, default=default_root / "manuscript" / "paper3_jne_v8" / "figures")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    v8 = args.results_dir / "v8"
    rk = json.loads((v8 / "v8_full_precision_ranks_and_holm.json").read_text(encoding="utf-8"))
    hs = json.loads((v8 / "v8_real_helmert_swap.json").read_text(encoding="utf-8"))
    t2 = json.loads((v8 / "v8_track2_ahepa_fixed.json").read_text(encoding="utf-8"))
    make_fig3_v8(rk, args.out_dir)
    make_figS1_v8(hs, t2, args.out_dir)


if __name__ == "__main__":
    main()
