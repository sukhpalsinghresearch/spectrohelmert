"""Reproduce SpectroHelmert (Paper #3, JNE v8) figures, graphical abstract, summary tables, and optional audits."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _run_module(script_path: Path, args: list[str], env: dict[str, str]) -> None:
    cmd = [sys.executable, str(script_path), *args]
    print(f"[RUN] {' '.join(cmd)}")
    subprocess.run(cmd, check=True, env=env)


def _export_summary_tables(results_dir: Path, out_dir: Path) -> None:
    """Emit a verified Markdown summary table digest directly from bundled v7/v8 JSONs."""
    v8 = results_dir / "v8"
    v7 = results_dir / "v7"
    rk = json.loads((v8 / "v8_full_precision_ranks_and_holm.json").read_text(encoding="utf-8"))
    hs = json.loads((v8 / "v8_real_helmert_swap.json").read_text(encoding="utf-8"))
    t2 = json.loads((v8 / "v8_track2_ahepa_fixed.json").read_text(encoding="utf-8"))
    op = json.loads((v7 / "v7_operating_point_comparison.json").read_text(encoding="utf-8"))
    tr = json.loads((v8 / "v8_tremor_unique_subject.json").read_text(encoding="utf-8"))
    ps = json.loads((v8 / "v8_transductive_per_split_sensitivity.json").read_text(encoding="utf-8"))

    f12 = rk["friedman_12cell"]
    lines = [
        "# SpectroHelmert (JNE v8) — Reproduced Summary Tables",
        "",
        f"## 12-Cell Friedman–Nemenyi (k={f12['k_models']}, chi2={f12['friedman_chi2']:.2f}, p={f12['friedman_p']:.2e}, CD={f12['nemenyi_cd']:.2f})",
        "",
        "| Rank | Model | Mean Rank |",
        "| ---: | :--- | ---: |",
    ]
    for i, (m, r) in enumerate(f12["mean_ranks"].items(), 1):
        lines.append(f"| {i} | {m} | {r:.2f} |")
    lines += [
        "",
        "## P1 Operating-Point Metrics (tau=0.50)",
        "",
        "| Model | Iowa Acc | Iowa BalAcc | Mean Ext Acc | Mean Ext BalAcc | Mean Ext F1 | EC-OFF BalAcc |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m, d in op.items():
        lines.append(
            f"| {m} | {d['iowa']['acc']*100:.1f}% | {d['iowa']['bal_acc']*100:.1f}% | "
            f"{d['mean_ext_acc']*100:.1f}% | {d['mean_ext_bal_acc']*100:.1f}% | "
            f"{d['mean_ext_f1']:.3f} | {d['ec_off']['bal_acc']*100:.1f}% |"
        )
    lines += [
        "",
        "## Real-Data Helmert Reference-Swap Proof (312 Recordings)",
        "",
        "| Cohort | N | Proj Med | Post-Helmert Med | Pre-Helmert Huber | Pre-Helmert Tyler NaN |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k, lbl in (("iowa_pz_to_cpz", "Iowa EO"), ("unm_eo_cpz_to_pz", "UNM EO"), ("ahepa_a1a2_common_mode", "AHEPA EC (CAR)")):
        d = hs[k]
        lines.append(
            f"| {lbl} | {d['n_recordings']} | {d['proj_rel_frob_median']:.2e} | "
            f"{d['post_helmert_cov_rel_frob_median']:.2e} | {d['pre_helmert_huber_rel_frob_median']:.3f} | "
            f"{d['pre_helmert_tyler_nan_count']}/{d['n_recordings']} |"
        )
    lines += [
        "",
        "## Track 2 AHEPA OOD AUROC & Unique-Patient Tremor Summary",
        "",
        f"- Iowa-EO Spectral OOD AUROC: `{t2['ood_unsupervised_spectral_iowa_to_ahepa']['auroc_id_vs_ad_ftd']:.3f}`",
        f"- UNM EC PD-ON+HC LOSO Spectral OOD AUROC: `{t2['ood_unsupervised_spectral_ec_to_ahepa']['auroc_id_vs_ad_ftd']:.3f}`",
        f"- UNM EC PD-OFF+HC LOSO Spectral OOD AUROC: `{t2['ood_unsupervised_spectral_ec_off_sensitivity']['auroc_id_vs_ad_ftd']:.3f}`",
        f"- Unique-patient Tremor+ (n={tr['n_unique_subjects']}, df={tr['unique_subject_hjorth']['df']}): "
        f"Hjorth C={tr['unique_subject_hjorth']['mean_c']:+.4f} vs I={tr['unique_subject_hjorth']['mean_i']:+.4f}, "
        f"t={tr['unique_subject_hjorth']['t_stat']:.2f}, p={tr['unique_subject_hjorth']['p_t']:.3f}",
        f"- P1 Helmert-BW per-split N=50 vs pooled 75 deltas: `{ps['Helmert_BW_Huber']['delta_per_split_minus_pooled']}`",
    ]
    out_md = out_dir / "v8_summary_tables.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[SAVED] {out_md}")


def main() -> None:
    root = _repo_root()
    parser = argparse.ArgumentParser(
        description=(
            "Reproduce Paper #3 (SpectroHelmert, JNE v8) publication figures, graphical abstract, "
            "and summary tables from saved JSON outputs, or optionally re-run the v8 master audit suite."
        )
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=root / "results" / "paper3_pd_eeg",
        help="Path to results/paper3_pd_eeg directory containing tables/, v3/, v5/, v7/, and v8/.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=root / "out_figures",
        help="Output directory for generated PDF/PNG figures, graphical abstract, and v8_summary_tables.md.",
    )
    parser.add_argument(
        "--include-fig1",
        action="store_true",
        help="Also regenerate Figure 1 via fig1_v8.py (requires preprocessed Iowa checkpoint caches).",
    )
    parser.add_argument(
        "--skip-ga",
        action="store_true",
        help="Skip generating the standalone graphical abstract (GA_SpectroHelmert_JNE.png/.pdf).",
    )
    parser.add_argument(
        "--run-audit",
        action="store_true",
        help="Re-run run_v8_master_audit.py before plotting (requires cached checkpoints).",
    )
    args = parser.parse_args()

    env = os.environ.copy()
    src_dir = str(root / "src")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_dir
    env.setdefault("SPECTROHELMERT_ROOT", str(root))

    pkg_dir = root / "src" / "papers" / "paper3_pd_eeg"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.run_audit:
        _run_module(pkg_dir / "run_v8_master_audit.py", ["--force"], env)

    _run_module(
        pkg_dir / "figures_v7.py",
        ["--results-dir", str(args.results_dir), "--out-dir", str(args.out_dir), "--skip-fig3"],
        env,
    )
    _run_module(
        pkg_dir / "figures_v8.py",
        ["--results-dir", str(args.results_dir), "--out-dir", str(args.out_dir)],
        env,
    )
    if not args.skip_ga:
        _run_module(
            pkg_dir / "fig_ga_jne_v8.py",
            ["--out-dir", str(args.out_dir)],
            env,
        )
    if args.include_fig1:
        _run_module(pkg_dir / "fig1_v8.py", [], env)

    _export_summary_tables(args.results_dir, args.out_dir)
    print(f"[DONE] Outputs written to {args.out_dir}")


if __name__ == "__main__":
    main()
