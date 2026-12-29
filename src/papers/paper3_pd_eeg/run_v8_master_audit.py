"""Paper #3 v8 (Master Research Integrity Audit) — Full-Precision Verification Suite.

Executes all verified forensic audit rectifications cleanly into `results/paper3_pd_eeg/v8/`
WITHOUT overwriting `v3/`, `v5/`, or `v7/` archives and with ZERO `.tex` scraping:
  1. `v8_full_precision_ranks_and_holm.json` — Exact 16-digit tie-preserving 12-cell & 4-split
     Friedman-Nemenyi (`k=17`) + Phipson-Smyth (`2/(B+1)`) paired 2,000-bootstrap Holm p-values.
  2. `v8_real_helmert_swap.json` — Fixed real-data 312-recording Helmert proof preserving full-rank
     19-ch AHEPA `A1-A2` (verifying Tyler `0/88`) + Stream-2 `epoch_huber_band_covs_fp64` check.
  3. `v8_track2_ahepa_fixed.json` — Fixed Row 4 Iowa-EO-fit `Spectral DAR/TAR/PAF`, matched
     per-fold OOD thresholding (eliminating 1-fold vs 8-fold variance deflation), and LOSO
     UNM EC spectral OOD reported for both `25 PD-ON + 25 HC` and `25 PD-OFF + 25 HC`.
  4. `v8_tremor_unique_subject.json` — Unique-patient (`n=6`, df=5) paired `t_5` and Wilcoxon tests
     for `PD_RestTremor+` Hjorth & CAR lateralization (eliminating session pseudoreplication).
  5. `v8_transductive_per_split_sensitivity.json` — P1 `HelmertBuresEEG`, exact-Procrustes
     `TSAAIRMBaseline`, and `DCT` comparing per-split `N=50` target alignment (zero ON+OFF
     transductive pooling, automatic 1:1 subject weighting) vs 75-session pooled batch alignment.
  6. `v8_youden_and_icc_tiers.json` — Harmonized nested inner-fold ROC-exact Youden thresholds
     (`P1/P2/P3`) + programmatic Koo & Li (2016) 95%-CI tier classifications for Tables S11 & S12.
"""

from __future__ import annotations

import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, roc_curve

REPO_ROOT = Path(os.environ.get("SPECTROHELMERT_ROOT", Path(__file__).resolve().parents[3]))
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fpcsw.layer3_xai_audit import paired_bootstrap_delta_auroc
from papers.paper3_pd_eeg.baselines import TSAAIRMBaseline
from papers.paper3_pd_eeg.helmert_bures_eeg import (
    HelmertBuresEEG,
    build_helmert_basis,
    epoch_huber_band_covs_fp64,
    project_helmert_first,
)
from papers.paper3_pd_eeg.run_v3_upgrades import (
    _collect_covs_and_er,
    _extract_unm_indices,
    _subset_covs,
    _wilson_ci,
    step1_real_helmert_swap_proof,
    step5_track2_fixed_ood_ahepa,
)

CKPT_DIR = REPO_ROOT / "checkpoints" / "paper3_pd_eeg"
TAB_DIR = REPO_ROOT / "results" / "paper3_pd_eeg" / "tables"
V3_DIR = REPO_ROOT / "results" / "paper3_pd_eeg" / "v3"
V5_DIR = REPO_ROOT / "results" / "paper3_pd_eeg" / "v5"
V7_DIR = REPO_ROOT / "results" / "paper3_pd_eeg" / "v7"
OUT_V8 = REPO_ROOT / "results" / "paper3_pd_eeg" / "v8"
OUT_V8.mkdir(parents=True, exist_ok=True)


def _jdump(obj: Any, path: Path) -> None:
    def _conv(o: Any) -> Any:
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer, np.bool_)):
            return o.item()
        if isinstance(o, dict):
            return {str(k): _conv(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [_conv(x) for x in o]
        return o

    path.write_text(json.dumps(_conv(obj), indent=2), encoding="utf-8")
    print(f"  [SAVED] {path.name}", flush=True)


def _load_pkl(name: str) -> Any:
    with open(CKPT_DIR / name, "rb") as f:
        return pickle.load(f)


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _holm_adjust(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * float(pvals[idx])
        running = max(running, val)
        adj[idx] = min(1.0, running)
    return adj.tolist()


def _friedman_nemenyi(mat: np.ndarray, model_names: List[str], alpha: float = 0.05) -> Dict[str, Any]:
    """mat shape: (n_blocks, k_models) higher-is-better AUROCs."""
    n_blk, k = mat.shape
    ranks = np.zeros_like(mat, dtype=np.float64)
    for b in range(n_blk):
        # Average ranks for exact ties on negated AUROC (rank 1 = best!)
        ranks[b] = stats.rankdata(-mat[b], method="average")
    mean_ranks = ranks.mean(axis=0)
    # Use scipy's tie-corrected Friedman chi-square!
    fstat, fp = stats.friedmanchisquare(*[mat[:, j] for j in range(k)])
    # Studentized range q_alpha / sqrt(2) for k=17, alpha=0.05 (Demsar 2006 / scipy)
    q_crit = float(stats.studentized_range.ppf(1.0 - alpha, k, np.inf)) / np.sqrt(2.0)
    cd = float(q_crit * np.sqrt(k * (k + 1.0) / (6.0 * n_blk)))
    order = np.argsort(mean_ranks)
    return {
        "n_blocks": int(n_blk),
        "k_models": int(k),
        "friedman_chi2": float(fstat),
        "friedman_p": float(fp),
        "q_alpha_sqrt2": float(q_crit),
        "nemenyi_cd": cd,
        "mean_ranks": {model_names[i]: float(mean_ranks[i]) for i in order},
        "best_rank": float(mean_ranks[order[0]]),
        "within_cd_of_best": [model_names[i] for i in order if mean_ranks[i] <= mean_ranks[order[0]] + cd],
    }


def step1_full_precision_ranks_and_holm(df_iowa: pd.DataFrame, df_unm: pd.DataFrame) -> Dict[str, Any]:
    print("[1/6] Computing full-precision tie-preserving Friedman-Nemenyi & Phipson-Smyth Holm...", flush=True)
    y_i = df_iowa["label"].to_numpy(dtype=int)
    idx_on, y_on, idx_off, y_off = _extract_unm_indices(df_unm)

    base_csv = pd.read_csv(TAB_DIR / "v2_nb03_baselines_summary.csv")
    t40 = _load_json(V7_DIR / "v7_t3_40_raw.json")
    hb_v7 = _load_json(V7_DIR / "v7_hb_ablations_huber.json")
    sh_v7 = _load_json(V7_DIR / "v7_fpcsw_exact_ccnaive.json")

    model_order = [
        ("AgeSex_Floor", "Age + Sex Floor"),
        ("FOOOF_LogReg", "FOOOF + LogReg"),
        ("HistGBT_Biophys", "HistGBT (Biophys.)"),
        ("RBF_SVM_Biophys", "RBF-SVM (Biophys.)"),
        ("T3_13_JNE2026_6Bio", "6-Biomarker Suite"),
        ("T3_14_Fz_Conn", "Fz-Anchored Conn."),
        ("T3_30_LEAPD", "LEAPD LPC Subspace"),
        ("T3_31_MorletOAS_PCA", "Morlet-OAS PCA"),
        ("T3_40_TSA_AIRM", "TSA-AIRM"),
        ("T3_40_DCT", "DCT"),
        ("EEGNet_fp32", "EEGNet (fp32)"),
        ("ShallowConvNet_fp32", "ShallowConvNet (fp32)"),
        ("FBCNet_fp32", "FBCNet (fp32)"),
        ("PartCoh_LogFOOOF", "PartCoh-LogFOOOF"),
        ("Helmert_BW", "Helmert-BW"),
        ("Helmert_AIRM", "Helmert-AIRM"),
        ("SpectroHelmert", "SpectroHelmert"),
    ]
    disp_names = [disp for _, disp in model_order]

    s1_rows: List[Dict[str, Any]] = []
    mat_12 = []
    arm_ext: Dict[str, List[np.ndarray]] = {m_id: [] for m_id, _ in model_order}

    for arm in ("P1", "P2", "P3"):
        pc = _load_json(CKPT_DIR / f"v2_nb04_pc_{arm}_fixed_agg.json")
        arm_rows: Dict[str, Dict[str, float]] = {}
        # 11 non-T3_40 baselines from full-precision CSV
        sub = base_csv[base_csv["Arm"] == arm]
        for _, r in sub.iterrows():
            m_id = str(r["Model"])
            if m_id in ("T3_40_TSA_AIRM", "T3_40_DCT"):
                continue
            arm_rows[m_id] = {
                "iowa": float(r["Iowa_AUROC"]),
                "eo_on": float(r["EO_ON_AUROC"]),
                "eo_off": float(r["EO_OFF_AUROC"]),
                "ec_on": float(r["EC_ON_AUROC"]),
                "ec_off": float(r["EC_OFF_AUROC"]),
            }
        # Exact-Procrustes TSA-AIRM & DCT from v7_t3_40_raw.json
        for m_id in ("T3_40_TSA_AIRM", "T3_40_DCT"):
            d = t40[arm][m_id]["metrics"]
            arm_rows[m_id] = {k: float(d[k]["auroc"]) for k in ("iowa", "eo_on", "eo_off", "ec_on", "ec_off")}
        # PartCoh-LogFOOOF full precision from checkpoint probabilities
        arm_rows["PartCoh_LogFOOOF"] = {
            "iowa": float(roc_auc_score(y_i, np.asarray(pc["oof"], dtype=np.float64))),
            "eo_on": float(roc_auc_score(y_on, np.asarray(pc["unm_eo"], dtype=np.float64)[idx_on])),
            "eo_off": float(roc_auc_score(y_off, np.asarray(pc["unm_eo"], dtype=np.float64)[idx_off])),
            "ec_on": float(roc_auc_score(y_on, np.asarray(pc["unm_ec"], dtype=np.float64)[idx_on])),
            "ec_off": float(roc_auc_score(y_off, np.asarray(pc["unm_ec"], dtype=np.float64)[idx_off])),
        }
        # Helmert-BW (Huber) & Helmert-AIRM (Trimmed)
        for m_id, key in (("Helmert_BW", "HB_BW_Huber"), ("Helmert_AIRM", "HB_AIRM_Trimmed")):
            d = hb_v7["arms"][arm][key]["metrics"]
            arm_rows[m_id] = {k: float(d[k]["auroc"]) for k in ("iowa", "eo_on", "eo_off", "ec_on", "ec_off")}
        # SpectroHelmert equal-z 50/50
        d_sh = sh_v7[arm]["fusion_modes"]["v3_equal_z_50_50"]["metrics"]
        arm_rows["SpectroHelmert"] = {k: float(d_sh[k]["auroc"]) for k in ("iowa", "eo_on", "eo_off", "ec_on", "ec_off")}

        for m_id, disp in model_order:
            vals = arm_rows[m_id]
            mean_ext = float(np.mean([vals[k] for k in ("eo_on", "eo_off", "ec_on", "ec_off")]))
            s1_rows.append({"arm": arm, "model_id": m_id, "model": disp, **vals, "mean_ext": mean_ext})
            arm_ext[m_id].append(np.array([vals[k] for k in ("eo_on", "eo_off", "ec_on", "ec_off")], dtype=np.float64))

        for sp in ("eo_on", "eo_off", "ec_on", "ec_off"):
            mat_12.append([arm_rows[m_id][sp] for m_id, _ in model_order])

    mat_12_arr = np.asarray(mat_12, dtype=np.float64)
    # 4-split arm-averaged matrix: shape (4, 17)
    mat_4_arr = np.stack([np.mean(arm_ext[m_id], axis=0) for m_id, _ in model_order], axis=1)

    f12 = _friedman_nemenyi(mat_12_arr, disp_names)
    f4 = _friedman_nemenyi(mat_4_arr, disp_names)

    # Check exact ties inside mat_12_arr
    ties_found = []
    splits_lbl = [f"{a}_{s}" for a in ("P1", "P2", "P3") for s in ("EO-ON", "EO-OFF", "EC-ON", "EC-OFF")]
    for b in range(12):
        row = mat_12_arr[b]
        for i in range(len(disp_names)):
            for j in range(i + 1, len(disp_names)):
                if abs(row[i] - row[j]) < 1e-12:
                    ties_found.append({"cell": splits_lbl[b], "a": disp_names[i], "b": disp_names[j], "val": float(row[i])})

    # Phipson-Smyth paired 2,000-bootstrap Holm p-values vs P1 SpectroHelmert
    p_sh_i = np.asarray(sh_v7["P1"]["fusion_modes"]["v3_equal_z_50_50"]["oof_probs"], dtype=np.float64)
    p_sh_eo = np.asarray(sh_v7["P1"]["fusion_modes"]["v3_equal_z_50_50"]["unm_eo_probs"], dtype=np.float64)

    probs_p1: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for m_id, _ in model_order:
        if m_id == "SpectroHelmert":
            continue
        elif m_id == "PartCoh_LogFOOOF":
            pc = _load_json(CKPT_DIR / "v2_nb04_pc_P1_fixed_agg.json")
            probs_p1[m_id] = (np.asarray(pc["oof"], dtype=np.float64), np.asarray(pc["unm_eo"], dtype=np.float64))
        elif m_id == "Helmert_BW":
            d = hb_v7["arms"]["P1"]["HB_BW_Huber"]
            probs_p1[m_id] = (np.asarray(d["oof_prob"], dtype=np.float64), np.asarray(d["unm_eo_prob"], dtype=np.float64))
        elif m_id == "Helmert_AIRM":
            d = hb_v7["arms"]["P1"]["HB_AIRM_Trimmed"]
            probs_p1[m_id] = (np.asarray(d["oof_prob"], dtype=np.float64), np.asarray(d["unm_eo_prob"], dtype=np.float64))
        elif m_id in ("T3_40_TSA_AIRM", "T3_40_DCT"):
            d = t40["P1"][m_id]
            probs_p1[m_id] = (np.asarray(d["oof"], dtype=np.float64), np.asarray(d["unm_eo"], dtype=np.float64))
        else:
            d = _load_json(CKPT_DIR / f"v2_nb03_P1_{m_id}.json")
            probs_p1[m_id] = (np.asarray(d["oof"], dtype=np.float64), np.asarray(d["unm_eo"], dtype=np.float64))

    # Note: v7 excluded DCT from Holm count when tied identically to TSA-AIRM on Iowa!
    # Recompute strictly on all 15 unique Iowa predictors (excl. DCT duplicate of TSA-AIRM) and 16 EO-ON predictors
    iowa_ids = [m_id for m_id, _ in model_order if m_id not in ("SpectroHelmert", "T3_40_DCT")]
    eo_ids = [m_id for m_id, _ in model_order if m_id != "SpectroHelmert"]

    p_iowa_raw, d_iowa = [], []
    for m_id in iowa_ids:
        pi, _ = probs_p1[m_id]
        r = paired_bootstrap_delta_auroc(y_i, p_sh_i, pi, n_resamples=2000, seed=42)
        p_iowa_raw.append(float(r["p_two_sided"]))
        d_iowa.append(r)
    p_iowa_holm = _holm_adjust(p_iowa_raw)

    # Unify EO-ON, EO-OFF, EC-ON, EC-OFF m=16 Phipson-Smyth Holm families (backs Main Sec. 4.1 0/16 & 2/16 claim!)
    probs_p1_ec: Dict[str, np.ndarray] = {}
    probs_p1_eo: Dict[str, np.ndarray] = {}
    p_sh_ec = np.asarray(sh_v7["P1"]["fusion_modes"]["v3_equal_z_50_50"]["unm_ec_probs"], dtype=np.float64)
    for m_id, _ in model_order:
        if m_id == "SpectroHelmert":
            continue
        elif m_id == "PartCoh_LogFOOOF":
            pc = _load_json(CKPT_DIR / "v2_nb04_pc_P1_fixed_agg.json")
            probs_p1_eo[m_id] = np.asarray(pc["unm_eo"], dtype=np.float64)
            probs_p1_ec[m_id] = np.asarray(pc["unm_ec"], dtype=np.float64)
        elif m_id == "Helmert_BW":
            d = hb_v7["arms"]["P1"]["HB_BW_Huber"]
            probs_p1_eo[m_id] = np.asarray(d["unm_eo_prob"], dtype=np.float64)
            probs_p1_ec[m_id] = np.asarray(d["unm_ec_prob"], dtype=np.float64)
        elif m_id == "Helmert_AIRM":
            d = hb_v7["arms"]["P1"]["HB_AIRM_Trimmed"]
            probs_p1_eo[m_id] = np.asarray(d["unm_eo_prob"], dtype=np.float64)
            probs_p1_ec[m_id] = np.asarray(d["unm_ec_prob"], dtype=np.float64)
        elif m_id in ("T3_40_TSA_AIRM", "T3_40_DCT"):
            d = t40["P1"][m_id]
            probs_p1_eo[m_id] = np.asarray(d["unm_eo"], dtype=np.float64)
            probs_p1_ec[m_id] = np.asarray(d["unm_ec"], dtype=np.float64)
        else:
            d = _load_json(CKPT_DIR / f"v2_nb03_P1_{m_id}.json")
            probs_p1_eo[m_id] = np.asarray(d["unm_eo"], dtype=np.float64)
            probs_p1_ec[m_id] = np.asarray(d["unm_ec"], dtype=np.float64)

    def _holm_ext(yt_s: np.ndarray, p_ref: np.ndarray, p_map: Dict[str, np.ndarray], idx_s: np.ndarray) -> Dict[str, Any]:
        praw, drs = [], []
        for m_id in eo_ids:
            r = paired_bootstrap_delta_auroc(yt_s, p_ref[idx_s], p_map[m_id][idx_s], n_resamples=2000, seed=42)
            praw.append(float(r["p_two_sided"]))
            drs.append(r)
        padj = _holm_adjust(praw)
        return {m_id: {**drs[i], "p_holm": padj[i]} for i, m_id in enumerate(eo_ids)}

    holm_eo_on = _holm_ext(y_on, p_sh_eo, probs_p1_eo, idx_on)
    holm_eo_off = _holm_ext(y_off, p_sh_eo, probs_p1_eo, idx_off)
    holm_ec_on = _holm_ext(y_on, p_sh_ec, probs_p1_ec, idx_on)
    holm_ec_off = _holm_ext(y_off, p_sh_ec, probs_p1_ec, idx_off)

    holm_out = {
        "iowa_m15_note": "Excludes DCT (identical Iowa predictions to TSA-AIRM); Phipson-Smyth 2/(B+1) floor = 0.0010, Holm floor = 0.015.",
        "iowa_m15": {
            m_id: {**d_iowa[i], "p_holm": p_iowa_holm[i]}
            for i, m_id in enumerate(iowa_ids)
        },
        "eo_on_m16": holm_eo_on,
        "eo_off_m16": holm_eo_off,
        "ec_on_m16": holm_ec_on,
        "ec_off_m16": holm_ec_off,
        "sig_counts_p_lt_005": {
            "iowa_m15": int(sum(v["p_holm"] < 0.05 for v in [{**d_iowa[i], "p_holm": p_iowa_holm[i]} for i in range(len(iowa_ids))])),
            "eo_on_m16": int(sum(v["p_holm"] < 0.05 for v in holm_eo_on.values())),
            "eo_off_m16": int(sum(v["p_holm"] < 0.05 for v in holm_eo_off.values())),
            "ec_on_m16": int(sum(v["p_holm"] < 0.05 for v in holm_ec_on.values())),
            "ec_off_m16": int(sum(v["p_holm"] < 0.05 for v in holm_ec_off.values())),
        },
    }

    res = {
        "model_order": disp_names,
        "s1_51rows": s1_rows,
        "exact_ties_in_12cell": ties_found,
        "friedman_12cell": f12,
        "friedman_4split_avg": f4,
        "p1_holm_vs_spectrohelmert_phipson_smyth": holm_out,
    }
    print(f"  -> Exact ties preserved: {len(ties_found)}")
    print(f"  -> 12-cell Friedman chi2={f12['friedman_chi2']:.2f}, p={f12['friedman_p']:.2e}, CD={f12['nemenyi_cd']:.2f}")
    print(f"     Top 5: {list(f12['mean_ranks'].items())[:5]}")
    print(f"  -> 4-split Friedman chi2={f4['friedman_chi2']:.2f}, p={f4['friedman_p']:.2e}, CD={f4['nemenyi_cd']:.2f}")
    print(f"     Top 5: {list(f4['mean_ranks'].items())[:5]}")
    return res


def step2_real_helmert_and_stream2_cov_swap(common_61: List[str]) -> Dict[str, Any]:
    print("[2/6] Running fixed full-rank 312-rec Helmert proof + Stream-2 Huber band-cov check...", flush=True)
    res = step1_real_helmert_swap_proof(common_61)

    # Also verify Stream 2's ACTUAL epoch_huber_band_covs_fp64 on 20 recordings per cohort
    Q61 = build_helmert_basis(len(common_61))
    Q19 = build_helmert_basis(19)
    pz_i = common_61.index("Pz")
    cpz_i = common_61.index("CPz")

    def _s2_check(pkl_name: str, Q: np.ndarray, ref_from: int, ref_to: int, mode: str, n_sub: int = 20) -> Dict[str, Any]:
        items = _load_pkl(pkl_name)[:n_sub]
        band_max_errs: List[float] = []
        for it in items:
            ep = np.asarray(it["eeg_epochs_125hz"], dtype=np.float64)
            if mode == "common_mode":
                x1 = ep.copy()
                rng = np.random.default_rng(42)
                off = rng.normal(0.0, 5.0 * (np.std(ep) + 1e-6), size=(ep.shape[0], 1, ep.shape[2]))
                x2 = x1 + off
            else:
                x1 = ep - ep[:, ref_from : ref_from + 1, :]
                x2 = x1 - x1[:, ref_to : ref_to + 1, :]
            c1, _, _ = epoch_huber_band_covs_fp64(x1, Q, fs_hz=125.0)
            c2, _, _ = epoch_huber_band_covs_fp64(x2, Q, fs_hz=125.0)
            rec_max = max(
                float(np.linalg.norm(c1[b] - c2[b], ord="fro") / max(float(np.linalg.norm(c1[b], ord="fro")), 1e-12))
                for b in c1
            )
            band_max_errs.append(rec_max)
        return {
            "n_checked": len(items),
            "median_max_band_rel_frob": float(np.median(band_max_errs)),
            "max_band_rel_frob": float(np.max(band_max_errs)),
        }

    res["stream2_epoch_huber_band_covs_check"] = {
        "iowa_pz_to_cpz": _s2_check("v2_features_iowa_EO_P1.pkl", Q61, pz_i, cpz_i, "swap"),
        "unm_eo_cpz_to_pz": _s2_check("v2_features_unm_EO_P1.pkl", Q61, cpz_i, pz_i, "swap"),
        "ahepa_a1a2_common_mode": _s2_check("v2_t2_19ch_ahepa_EC_P1.pkl", Q19, 0, 1, "common_mode"),
    }
    print("  -> Full-rank AHEPA Tyler NaN count:", res["ahepa_a1a2_common_mode"]["pre_helmert_tyler_nan_count"], "/ 88")
    print("  -> Stream-2 band-cov max err:", {k: f"{v['max_band_rel_frob']:.2e}" for k, v in res["stream2_epoch_huber_band_covs_check"].items()})
    return res


def step3_track2_ahepa_fixed(df_iowa: pd.DataFrame, df_unm: pd.DataFrame, df_ahepa: pd.DataFrame) -> Dict[str, Any]:
    print("[3/6] Running fixed Track 2 AHEPA OOD (Iowa-EO Row 4 + matched fold-wise + OFF sens.)...", flush=True)
    base = step5_track2_fixed_ood_ahepa(df_iowa, df_unm, df_ahepa)

    # Also compute matched-variance fold-wise thresholding for Scalar Maha & d_BW + UNM EC PD-OFF sensitivity
    fi = _load_pkl("v2_t2_19ch_iowa_EO_P1.pkl")
    fuc = _load_pkl("v2_t2_19ch_unm_EC_P1.pkl")
    fah = _load_pkl("v2_t2_19ch_ahepa_EC_P1.pkl")

    def _spec_feats(items: List[Dict[str, Any]]) -> np.ndarray:
        rows = []
        freqs = np.asarray(items[0]["freqs"], dtype=np.float64)
        # Match exact band definitions used in run_v3_upgrades.py (delta [2.0, 4.0), PAF [6.0, 13.0])
        fd = (freqs >= 2.0) & (freqs < 4.0)
        ft = (freqs >= 4.0) & (freqs < 8.0)
        fa = (freqs >= 8.0) & (freqs < 13.0)
        fap = (freqs >= 6.0) & (freqs <= 13.0)
        for it in items:
            psd = np.mean(np.power(10.0, np.asarray(it["log_psd_61"], dtype=np.float64)), axis=0)
            dar = float(np.log((psd[fd].mean() + 1e-12) / (psd[fa].mean() + 1e-12)))
            tar = float(np.log((psd[ft].mean() + 1e-12) / (psd[fa].mean() + 1e-12)))
            paf = float(freqs[fap][int(np.argmax(psd[fap]))])
            rows.append([dar, tar, paf])
        return np.asarray(rows, dtype=np.float64)

    sp_uc = _spec_feats(fuc)
    sp_ah = _spec_feats(fah)
    grps_ah = df_ahepa["group"].astype(str).str.upper().to_numpy()
    m_dem = np.isin(grps_ah, ["AD", "FTD"])

    # LOSO UNM EC PD-OFF + HC sensitivity
    off_idx = np.where((df_unm["med_state"].astype(str).str.upper() == "OFF") | (df_unm["group"].astype(str).str.upper() == "HC"))[0]
    sp_off = sp_uc[off_idx]
    d_sp_off = np.zeros(len(off_idx), dtype=np.float64)
    for k_i in range(len(off_idx)):
        tr_m = np.ones(len(off_idx), dtype=bool); tr_m[k_i] = False
        mu_l = sp_off[tr_m].mean(axis=0, keepdims=True)
        sd_l = sp_off[tr_m].std(axis=0, keepdims=True) + 1e-6
        cov_l_inv = np.linalg.pinv(np.cov((sp_off[tr_m] - mu_l) / sd_l, rowvar=False) + 0.1 * np.eye(3))
        dl = (sp_off[k_i : k_i + 1] - mu_l) / sd_l
        d_sp_off[k_i] = float(np.sqrt(max(0.0, float((dl @ cov_l_inv @ dl.T).item()))))
    mu_s = sp_off.mean(axis=0, keepdims=True)
    sd_s = sp_off.std(axis=0, keepdims=True) + 1e-6
    cov_s_inv = np.linalg.pinv(np.cov((sp_off - mu_s) / sd_s, rowvar=False) + 0.1 * np.eye(3))
    da = (sp_ah - mu_s) / sd_s
    d_ah_off = np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", da, cov_s_inv, da), 0.0))
    thr_off = float(np.quantile(d_sp_off, 0.95))
    auc_off = float(roc_auc_score(np.concatenate([np.zeros(len(d_sp_off)), np.ones(int(np.sum(m_dem)))]), np.concatenate([d_sp_off, d_ah_off[m_dem]])))
    off_groups = {}
    for g in ("CN", "AD", "FTD"):
        gm = grps_ah == g
        k = int(np.sum(d_ah_off[gm] > thr_off))
        n = int(np.sum(gm))
        lo, hi = _wilson_ci(k, n)
        off_groups[g] = {"ood_n": k, "n": n, "ood_rate": float(k / n), "ci_lo": lo, "ci_hi": hi}
    base["ood_unsupervised_spectral_ec_off_sensitivity"] = {
        "thr_p95_id": thr_off,
        "auroc_id_vs_ad_ftd": auc_off,
        "groups": off_groups,
    }

    # Matched-variance per-fold OOD flagging for Scalar Maha & d_BW (compare 1-fold test vs 1-fold Iowa OOF!)
    y_i = df_iowa["label"].to_numpy(dtype=int)
    folds = df_iowa["fold"].to_numpy(dtype=int)
    uniq_f = sorted(np.unique(folds).tolist())
    ci, er_i = _collect_covs_and_er(fi, key="band_covs")
    cah, er_ah = _collect_covs_and_er(fah, key="band_covs")

    dm_i_oof = np.zeros(len(fi), dtype=np.float64)
    dbw_i_oof = np.zeros(len(fi), dtype=np.float64)
    dm_ah_folds, dbw_ah_folds = [], []
    for fid in uniq_f:
        tr, va = folds != fid, folds == fid
        tr_idx, va_idx = np.where(tr)[0], np.where(va)[0]
        m = HelmertBuresEEG(subspace_rank=14, transport_gamma=0.7, metric="bw", barycenter_mode="huber", use_energy_ratios=True)
        m.fit(_subset_covs(ci, tr_idx), y_i[tr], energy_ratios=er_i[tr])
        etr = m.extract_latent_embedding(_subset_covs(ci, tr_idx), energy_ratios=er_i[tr], adapt_zero_label=False)
        eva = m.extract_latent_embedding(_subset_covs(ci, va_idx), energy_ratios=er_i[va], adapt_zero_label=False)
        eah = m.extract_latent_embedding(cah, energy_ratios=er_ah, adapt_zero_label=False)
        mu = etr.mean(axis=0, keepdims=True)
        sd = etr.std(axis=0, keepdims=True) + 1e-6
        Ztr = (etr - mu) / sd
        def _mm(Z: np.ndarray) -> np.ndarray:
            dmin = np.full(len(Z), np.inf)
            for cls in (0, 1):
                Zc = Ztr[y_i[tr] == cls]
                mc = Zc.mean(axis=0)
                inv_c = np.linalg.pinv(np.cov(Zc, rowvar=False) + 0.1 * np.eye(Zc.shape[1]))
                diff = Z - mc[None, :]
                dmin = np.minimum(dmin, np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", diff, inv_c, diff), 0.0)))
            return dmin
        dm_i_oof[va] = _mm((eva - mu) / sd)
        dm_ah_folds.append(_mm((eah - mu) / sd))
        dbw_i_oof[va] = m.compute_bw_ood_distances(_subset_covs(ci, va_idx))
        dbw_ah_folds.append(m.compute_bw_ood_distances(cah))

    dm_ah_mat = np.asarray(dm_ah_folds)   # (8, 88)
    dbw_ah_mat = np.asarray(dbw_ah_folds) # (8, 88)
    thr_dm = float(np.quantile(dm_i_oof, 0.95))
    thr_dbw = float(np.quantile(dbw_i_oof, 0.95))

    def _matched_summary(d_oof: np.ndarray, d_mat: np.ndarray, thr: float) -> Dict[str, Any]:
        # Per-fold flag rate averaged across 8 folds (exact variance match to 1-fold OOF!)
        fold_flags = d_mat > thr
        # Also per-fold AUROC averaged across 8 folds
        f_aucs = [
            float(roc_auc_score(np.concatenate([np.zeros(len(d_oof)), np.ones(int(np.sum(m_dem)))]), np.concatenate([d_oof, d_mat[k][m_dem]])))
            for k in range(len(d_mat))
        ]
        # Majority vote (>= 4/8 folds flagged)
        maj = fold_flags.mean(axis=0) >= 0.5
        out_g = {}
        for g in ("CN", "AD", "FTD"):
            gm = grps_ah == g
            km = int(np.sum(maj[gm]))
            n = int(np.sum(gm))
            lo, hi = _wilson_ci(km, n)
            out_g[g] = {
                "mean_fold_ood_rate": float(fold_flags[:, gm].mean()),
                "maj_vote_ood_n": km,
                "n": n,
                "maj_vote_ood_rate": float(km / n),
                "ci_lo": lo,
                "ci_hi": hi,
            }
        return {"thr_p95_oof": thr, "mean_fold_auroc": float(np.mean(f_aucs)), "sd_fold_auroc": float(np.std(f_aucs)), "groups": out_g}

    base["matched_variance_foldwise_ood"] = {
        "scalar_maha": _matched_summary(dm_i_oof, dm_ah_mat, thr_dm),
        "dbw": _matched_summary(dbw_i_oof, dbw_ah_mat, thr_dbw),
    }
    print("  -> FIXED Iowa-EO Spectral OOD AUC:", f"{base['ood_unsupervised_spectral_iowa_to_ahepa']['auroc_id_vs_ad_ftd']:.3f}")
    print("  -> UNM EC PD-OFF sens. Spectral OOD AUC:", f"{auc_off:.3f}")
    print("  -> Matched-variance Scalar Maha mean-fold flags:", {g: f"{v['mean_fold_ood_rate']*100:.1f}%" for g, v in base["matched_variance_foldwise_ood"]["scalar_maha"]["groups"].items()})
    return base


def step4_tremor_unique_subject() -> Dict[str, Any]:
    print("[4/6] Computing unique-subject (n=6, df=5) Tremor+ lateralization test...", flush=True)
    ru = _load_json(V7_DIR / "v7_raw_unm_unified_roi.json")
    df_s = pd.DataFrame(ru["per_session"])
    tr = df_s[df_s["tremor_stratum"] == "PD_RestTremor+"].copy()
    # Session-level (n=9)
    hc_s = tr["hjorth_contra_wf_excess"].to_numpy(dtype=float)
    hi_s = tr["hjorth_ipsi_wf_excess"].to_numpy(dtype=float)
    cc_s = tr["contra_m1_wf_excess"].to_numpy(dtype=float)
    ci_s = tr["ipsi_m1_wf_excess"].to_numpy(dtype=float)
    t_s, pt_s = stats.ttest_rel(hc_s, hi_s)
    w_s, pw_s = stats.wilcoxon(hc_s - hi_s)

    # Unique-subject aggregated (n=6 unique patients, df=5 — eliminates ON/OFF pseudoreplication!)
    subj = tr.groupby("bids_sub", as_index=False)[[
        "hjorth_contra_wf_excess", "hjorth_ipsi_wf_excess",
        "contra_m1_wf_excess", "ipsi_m1_wf_excess", "accel_snr_4_8_db"
    ]].mean()
    hc_u = subj["hjorth_contra_wf_excess"].to_numpy(dtype=float)
    hi_u = subj["hjorth_ipsi_wf_excess"].to_numpy(dtype=float)
    cc_u = subj["contra_m1_wf_excess"].to_numpy(dtype=float)
    ci_u = subj["ipsi_m1_wf_excess"].to_numpy(dtype=float)
    t_hu, pt_hu = stats.ttest_rel(hc_u, hi_u)
    w_hu, pw_hu = stats.wilcoxon(hc_u - hi_u)
    t_cu, pt_cu = stats.ttest_rel(cc_u, ci_u)
    w_cu, pw_cu = stats.wilcoxon(cc_u - ci_u)

    res = {
        "n_sessions": int(len(tr)),
        "n_unique_subjects": int(len(subj)),
        "n_eo_epochs_distribution": df_s["n_eo_epochs"].value_counts().sort_index().to_dict(),
        "session_level_hjorth": {"mean_c": float(hc_s.mean()), "mean_i": float(hi_s.mean()), "t_stat": float(t_s), "df": int(len(tr)-1), "p_t": float(pt_s), "wilc_stat": float(w_s), "p_wilc": float(pw_s)},
        "unique_subject_hjorth": {"mean_c": float(hc_u.mean()), "mean_i": float(hi_u.mean()), "median_c": float(np.median(hc_u)), "median_i": float(np.median(hi_u)), "t_stat": float(t_hu), "df": int(len(subj)-1), "p_t": float(pt_hu), "wilc_stat": float(w_hu), "p_wilc": float(pw_hu)},
        "unique_subject_car": {"mean_c": float(cc_u.mean()), "mean_i": float(ci_u.mean()), "t_stat": float(t_cu), "df": int(len(subj)-1), "p_t": float(pt_cu), "wilc_stat": float(w_cu), "p_wilc": float(pw_cu)},
        "per_subject_rows": subj.to_dict(orient="records"),
    }
    print(f"  -> Unique-subject (n={len(subj)}, df={len(subj)-1}) Hjorth C={hc_u.mean():+.4f} vs I={hi_u.mean():+.4f}: t={t_hu:.2f}, p_t={pt_hu:.3f}, wilc p={pw_hu:.3f}")
    return res


def step5_transductive_per_split_sensitivity(df_iowa: pd.DataFrame, df_unm: pd.DataFrame) -> Dict[str, Any]:
    print("[5/6] Evaluating P1 per-split N=50 target alignment vs 75-session pooled...", flush=True)
    y_i = df_iowa["label"].to_numpy(dtype=int)
    folds = df_iowa["fold"].to_numpy(dtype=int)
    uniq_f = sorted(np.unique(folds).tolist())
    idx_on, y_on, idx_off, y_off = _extract_unm_indices(df_unm)
    sids_all = df_unm["bids_sub"].astype(str).to_numpy()

    fi = _load_pkl("v2_features_iowa_EO_P1.pkl")
    fuo = _load_pkl("v2_features_unm_EO_P1.pkl")
    fuc = _load_pkl("v2_features_unm_EC_P1.pkl")

    ci_hb, er_i = _collect_covs_and_er(fi, key="band_covs")
    cuo_hb, er_uo = _collect_covs_and_er(fuo, key="band_covs")
    cuc_hb, er_uc = _collect_covs_and_er(fuc, key="band_covs")
    ci_oas, _ = _collect_covs_and_er(fi, key="oas_bands")
    cuo_oas, _ = _collect_covs_and_er(fuo, key="oas_bands")
    cuc_oas, _ = _collect_covs_and_er(fuc, key="oas_bands")

    def _eval_hb(mode: str) -> Dict[str, float]:
        p_eo_on, p_eo_off, p_ec_on, p_ec_off = [], [], [], []
        for fid in uniq_f:
            tr = np.where(folds != fid)[0]
            m = HelmertBuresEEG(subspace_rank=20, transport_gamma=0.7, metric="bw", barycenter_mode="huber", use_energy_ratios=True)
            m.fit(_subset_covs(ci_hb, tr), y_i[tr], energy_ratios=er_i[tr])
            if mode == "pooled_75":
                peo = m.predict_proba(cuo_hb, energy_ratios=er_uo, adapt_zero_label=True, subject_ids=sids_all)
                pec = m.predict_proba(cuc_hb, energy_ratios=er_uc, adapt_zero_label=True, subject_ids=sids_all)
                p_eo_on.append(peo[idx_on]); p_eo_off.append(peo[idx_off])
                p_ec_on.append(pec[idx_on]); p_ec_off.append(pec[idx_off])
            else:
                p_eo_on.append(m.predict_proba(_subset_covs(cuo_hb, idx_on), energy_ratios=er_uo[idx_on], adapt_zero_label=True, subject_ids=sids_all[idx_on]))
                p_eo_off.append(m.predict_proba(_subset_covs(cuo_hb, idx_off), energy_ratios=er_uo[idx_off], adapt_zero_label=True, subject_ids=sids_all[idx_off]))
                p_ec_on.append(m.predict_proba(_subset_covs(cuc_hb, idx_on), energy_ratios=er_uc[idx_on], adapt_zero_label=True, subject_ids=sids_all[idx_on]))
                p_ec_off.append(m.predict_proba(_subset_covs(cuc_hb, idx_off), energy_ratios=er_uc[idx_off], adapt_zero_label=True, subject_ids=sids_all[idx_off]))
        return {
            "eo_on": float(roc_auc_score(y_on, np.mean(p_eo_on, axis=0))),
            "eo_off": float(roc_auc_score(y_off, np.mean(p_eo_off, axis=0))),
            "ec_on": float(roc_auc_score(y_on, np.mean(p_ec_on, axis=0))),
            "ec_off": float(roc_auc_score(y_off, np.mean(p_ec_off, axis=0))),
        }

    def _eval_t40(use_proc: bool, mode: str) -> Dict[str, float]:
        p_eo_on, p_eo_off, p_ec_on, p_ec_off = [], [], [], []
        for fid in uniq_f:
            tr = np.where(folds != fid)[0]
            m = TSAAIRMBaseline(align_mode="tsa_pca" if use_proc else "dct", pca_dim=24)
            m.fit(_subset_covs(ci_oas, tr), y_i[tr])
            if mode == "pooled_75":
                peo = m.predict_proba(cuo_oas)
                pec = m.predict_proba(cuc_oas)
                p_eo_on.append(peo[idx_on]); p_eo_off.append(peo[idx_off])
                p_ec_on.append(pec[idx_on]); p_ec_off.append(pec[idx_off])
            else:
                p_eo_on.append(m.predict_proba(_subset_covs(cuo_oas, idx_on)))
                p_eo_off.append(m.predict_proba(_subset_covs(cuo_oas, idx_off)))
                p_ec_on.append(m.predict_proba(_subset_covs(cuc_oas, idx_on)))
                p_ec_off.append(m.predict_proba(_subset_covs(cuc_oas, idx_off)))
        return {
            "eo_on": float(roc_auc_score(y_on, np.mean(p_eo_on, axis=0))),
            "eo_off": float(roc_auc_score(y_off, np.mean(p_eo_off, axis=0))),
            "ec_on": float(roc_auc_score(y_on, np.mean(p_ec_on, axis=0))),
            "ec_off": float(roc_auc_score(y_off, np.mean(p_ec_off, axis=0))),
        }

    res = {
        "Helmert_BW_Huber": {"pooled_75": _eval_hb("pooled_75"), "per_split_50": _eval_hb("per_split_50")},
        "TSA_AIRM": {"pooled_75": _eval_t40(True, "pooled_75"), "per_split_50": _eval_t40(True, "per_split_50")},
        "DCT": {"pooled_75": _eval_t40(False, "pooled_75"), "per_split_50": _eval_t40(False, "per_split_50")},
    }
    for k, v in res.items():
        d = {s: round(v["per_split_50"][s] - v["pooled_75"][s], 4) for s in ("eo_on", "eo_off", "ec_on", "ec_off")}
        v["delta_per_split_minus_pooled"] = d
        print(f"  -> {k:17s} per-split50={v['per_split_50']} | delta={d}")
    return res


def _koo_li_tier(lo: float, hi: float) -> str:
    def _lbl(x: float) -> str:
        if x < 0.50:
            return "Poor"
        if x < 0.75:
            return "Mod."
        if x < 0.90:
            return "Good"
        return "Exc."
    a, b = _lbl(lo), _lbl(hi)
    return a if a == b else f"{a}--{b}"


def step6_youden_and_icc_tiers(df_iowa: pd.DataFrame) -> Dict[str, Any]:
    print("[6/6] Harmonizing nested ROC-exact Youden thresholds & Koo-Li (2016) 95%-CI tiers...", flush=True)
    y_i = df_iowa["label"].to_numpy(dtype=int)
    folds = df_iowa["fold"].to_numpy(dtype=int)
    sh_v7 = _load_json(V7_DIR / "v7_fpcsw_exact_ccnaive.json")

    youden_res: Dict[str, Any] = {}
    for arm in ("P1", "P2", "P3"):
        p = np.asarray(sh_v7[arm]["fusion_modes"]["v3_equal_z_50_50"]["oof_probs"], dtype=np.float64)
        taus = np.zeros(len(y_i), dtype=np.float64)
        fold_taus = []
        for fid in sorted(np.unique(folds).tolist()):
            tr, va = folds != fid, folds == fid
            fpr, tpr, thr = roc_curve(y_i[tr], p[tr])
            j_idx = int(np.argmax(tpr - fpr))
            t_star = float(np.clip(thr[j_idx], 0.05, 0.95))
            taus[va] = t_star
            fold_taus.append(t_star)
        bal_05 = float(balanced_accuracy_score(y_i, (p >= 0.5).astype(int)))
        bal_youd = float(balanced_accuracy_score(y_i, (p >= taus).astype(int)))
        youden_res[arm] = {
            "mean_tau": float(np.mean(fold_taus)),
            "sd_tau": float(np.std(fold_taus)),
            "fold_taus": [float(x) for x in fold_taus],
            "bal_acc_tau05": bal_05,
            "bal_acc_nested_youden": bal_youd,
        }
        print(f"  -> {arm}: mean_tau={np.mean(fold_taus):.3f}, BalAcc(0.50)={bal_05*100:.1f}%, BalAcc(Youden)={bal_youd*100:.1f}%")

    # Programmatic Koo & Li (2016) 95%-CI tiers for Table S11 & Table S12
    s11_df = pd.read_csv(TAB_DIR / "tableS5_split_half_icc.csv")
    s11_tiers = {}
    for _, r in s11_df.iterrows():
        lo, hi = float(r["ci_lo"]), float(r["ci_hi"])
        s11_tiers[str(r["feature"])] = {"icc": float(r["icc"]), "ci_lo": lo, "ci_hi": hi, "koo_li_ci_tier": _koo_li_tier(lo, hi)}

    icc_v5 = _load_json(V5_DIR / "v5_paired_on_off_icc.json")
    s12_tiers: Dict[str, Any] = {"spectral_ec": {}, "spectral_eo": {}, "model_probs_ec": {}, "model_probs_eo": {}}
    for grp in ("spectral_ec", "spectral_eo", "model_probs_ec", "model_probs_eo"):
        for k, d in icc_v5[grp].items():
            lo, hi = float(d["ci_lo"]), float(d["ci_hi"])
            s12_tiers[grp][k] = {"icc": float(d["icc"]), "ci_lo": lo, "ci_hi": hi, "koo_li_ci_tier": _koo_li_tier(lo, hi)}

    return {"nested_roc_exact_youden": youden_res, "table_s11_koo_li_tiers": s11_tiers, "table_s12_koo_li_tiers": s12_tiers}


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Run Paper #3 v8 Master Research Integrity Audit.")
    parser.add_argument("--force", action="store_true", help="Recompute all 6 JSONs even if cached.")
    parser.add_argument("--only-steps", type=str, default="", help="Comma-separated step numbers to run (e.g. '1,3').")
    args = parser.parse_args()
    sel = set(int(x) for x in args.only_steps.split(",") if x.strip()) if args.only_steps else {1, 2, 3, 4, 5, 6}

    t0 = time.time()
    common_61 = _load_json(CKPT_DIR / "v2_common_61_channels.json")
    df_iowa = pd.read_csv(CKPT_DIR / "v2_manifest_iowa.csv")
    df_unm = pd.read_csv(CKPT_DIR / "v2_manifest_unm.csv")
    df_ahepa = pd.read_csv(CKPT_DIR / "v2_manifest_ahepa.csv")

    if 1 in sel and (args.force or not (OUT_V8 / "v8_full_precision_ranks_and_holm.json").exists()):
        _jdump(step1_full_precision_ranks_and_holm(df_iowa, df_unm), OUT_V8 / "v8_full_precision_ranks_and_holm.json")
    if 2 in sel and (args.force or not (OUT_V8 / "v8_real_helmert_swap.json").exists()):
        _jdump(step2_real_helmert_and_stream2_cov_swap(common_61), OUT_V8 / "v8_real_helmert_swap.json")
    if 3 in sel and (args.force or not (OUT_V8 / "v8_track2_ahepa_fixed.json").exists()):
        _jdump(step3_track2_ahepa_fixed(df_iowa, df_unm, df_ahepa), OUT_V8 / "v8_track2_ahepa_fixed.json")
    if 4 in sel and (args.force or not (OUT_V8 / "v8_tremor_unique_subject.json").exists()):
        _jdump(step4_tremor_unique_subject(), OUT_V8 / "v8_tremor_unique_subject.json")
    if 5 in sel and (args.force or not (OUT_V8 / "v8_transductive_per_split_sensitivity.json").exists()):
        _jdump(step5_transductive_per_split_sensitivity(df_iowa, df_unm), OUT_V8 / "v8_transductive_per_split_sensitivity.json")
    if 6 in sel and (args.force or not (OUT_V8 / "v8_youden_and_icc_tiers.json").exists()):
        _jdump(step6_youden_and_icc_tiers(df_iowa), OUT_V8 / "v8_youden_and_icc_tiers.json")
    print(f"[DONE] Requested v8 audit steps {sorted(sel)} completed in {time.time() - t0:.1f}s -> {OUT_V8}")


if __name__ == "__main__":
    main()
