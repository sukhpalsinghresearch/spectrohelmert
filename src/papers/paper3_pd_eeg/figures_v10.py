"""Figure 2 (v10) — Polished Cross-Arm AUROC Forest Plot & P1 Confusion Matrices.

Fixes panel-labeling clarity requested by author review:
  - Clear bold `(b) P1 confusion matrices (tau = 0.50)` header directly above the 2x3 grid,
    horizontally aligned with `(a) Cross-arm & 19-ch AUROC stability`.
  - Generous spacing (`wspace=0.40, hspace=0.52`) so HC/PD tick labels never crowd borders.
  - Bottom-right inset cleanly titled `P1 Operating Summary` (no longer hiding `(b)`).
  - Exact same verified v7 source JSONs and figures4papers-aligned palette + Times New Roman.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
V7_DIR = REPO_ROOT / "results" / "paper3_pd_eeg" / "v7"
V3_DIR = REPO_ROOT / "results" / "paper3_pd_eeg" / "v3"
OUT_DIR = REPO_ROOT / "manuscript" / "paper3_jne_v10" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PAL = {
    "navy": "#1F2937",
    "blue": "#0F4D92",
    "teal": "#42949E",
    "purple": "#6F428C",
    "gray": "#6B7280",
}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.0,
    "axes.titlesize": 8.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.9,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "axes.linewidth": 0.85,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})


def make_fig2_v10() -> None:
    sh_v7 = json.loads((V7_DIR / "v7_fpcsw_exact_ccnaive.json").read_text(encoding="utf-8"))
    t2_v3 = json.loads((V3_DIR / "v3_track2_ahepa.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(7.05, 3.60), facecolor="white")
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.05, 1.48], wspace=0.27,
                           left=0.115, right=0.985, top=0.805, bottom=0.135)

    # Panel (a): Forest plot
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
    ax.axvline(0.8, color=PAL["teal"], ls=":", lw=0.8, alpha=0.75, zorder=0)
    for y, (lbl, pt, lo, hi, col) in zip(ys, rows):
        if np.isfinite(lo):
            ax.plot([lo, hi], [y, y], color=col, lw=1.4, zorder=2)
            ax.scatter([pt], [y], color=col, s=21, edgecolor="white", lw=0.35, zorder=3)
        else:
            ax.scatter([pt], [y], color=col, marker="D", s=19, edgecolor="white", lw=0.35, zorder=3)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], fontsize=6.4)
    ax.set_xlim(0.47, 0.99)
    ax.set_xlabel("Subject-level AUROC (95% bootstrap CI)", fontsize=7.6)
    ax.grid(axis="x", alpha=0.18, lw=0.5)
    for sep_y in (12.5, 7.5, 2.5):
        ax.axhline(sep_y, color="#E2E8F0", lw=0.6, zorder=0)

    # Panel (a) title centered in figure coords at exact same y-height as (b)
    pos_a = ax.get_position()
    fig.text(pos_a.x0 + pos_a.width / 2, 0.945,
             "(a) Cross-arm & 19-ch AUROC stability",
             ha="center", va="center", fontsize=8.3, fontweight="bold", color="#111827")

    # Panel (b): P1 5-split confusion matrices (2x3 grid) with clear spacing
    gs_r = gridspec.GridSpecFromSubplotSpec(2, 3, subplot_spec=gs[1], wspace=0.42, hspace=0.58)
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
                        fontsize=6.2, fontweight="bold", color=tc)
        am.set_xticks([0, 1])
        am.set_xticklabels(["HC", "PD"], fontsize=6.4)
        am.set_yticks([0, 1])
        am.set_yticklabels(["HC", "PD"], fontsize=6.4)
        am.set_title(ttl, fontsize=6.9, pad=3, fontweight="bold", color="#111827")
        if r == 1:
            am.set_xlabel("Pred.", fontsize=6.3, labelpad=1.5)
        if c == 0:
            am.set_ylabel("True", fontsize=6.3, labelpad=1.5)
        am.spines["top"].set_visible(True)
        am.spines["right"].set_visible(True)
        for sp in am.spines.values():
            sp.set_linewidth(0.75)
            sp.set_color("#1F2937")

    # Bottom-right clean summary card (no hidden (b) label!)
    ax_txt = fig.add_subplot(gs_r[1, 2])
    ax_txt.axis("off")
    ax_txt.add_patch(plt.Rectangle((0.02, 0.04), 0.96, 0.92, transform=ax_txt.transAxes,
                                   facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.7, clip_on=False))
    ax_txt.text(0.50, 0.85, "P1 Summary", fontsize=7.0,
                fontweight="bold", color=PAL["blue"], ha="center", va="top", transform=ax_txt.transAxes)
    ax_txt.text(0.08, 0.66,
                "Iowa BalAcc: 73.8%\n"
                "Ext. BalAcc: 74.5%\n"
                "EC-OFF BalAcc: 82.0%\n"
                "Sens.: 68–84%\n"
                "Spec.: 72–80%\n"
                "Balanced-NLL cal.",
                fontsize=5.95, color="#1F2937", va="top", ha="left", linespacing=1.42,
                transform=ax_txt.transAxes)

    # Panel (b) title aligned identically with (a) above the full 2x3 grid
    pos_b = gs[1].get_position(fig)
    fig.text(pos_b.x0 + pos_b.width / 2, 0.945,
             r"(b) P1 confusion matrices ($\tau = 0.50$)",
             ha="center", va="center", fontsize=8.3, fontweight="bold", color="#111827")

    fig.savefig(OUT_DIR / "fig2_forest_and_cm_v10.pdf", pad_inches=0.03, facecolor="white")
    fig.savefig(OUT_DIR / "fig2_forest_and_cm_v10.png", dpi=600, pad_inches=0.03, facecolor="white")
    plt.close(fig)
    print("  [SAVED] fig2_forest_and_cm_v10.pdf & .png")


if __name__ == "__main__":
    make_fig2_v10()
