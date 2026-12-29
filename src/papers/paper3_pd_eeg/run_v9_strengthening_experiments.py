#!/usr/bin/env python3
"""Targeted v9 strengthening experiments for Paper #3 (SpectroHelmert, JNE).

Saves outputs strictly under results/paper3_pd_eeg/v9/ (never overwriting v7/v8!).
Steps:
  1a: Table 4 rank-fix & estimator controls across all 312 real recordings
      (unreg pre-Helmert vs unreg post-Helmert vs shrunk post-Helmert vs
       CAR+drop-last unreg/shrunk vs CAR+shrunk vs OAS+PCA).
  1b: Stream 1 (PartCoh-LogFOOOF) 6-variant P1 ablations + P1-P3 Raw/ZL/WF
      tremor-partialized classifier impact (both Stream 1 and fused SpectroHelmert).
  1c: Matched Iowa-OOF balanced-NLL calibration across all Table 3 P1 models
      (temp-only T>=1 and affine a*logit+b, zero UNM touch).
  1d: All-3-arm (P1-P3) per-split (N=50) vs pooled (75-session) alignment
      sensitivity for Helmert-BW, Helmert-AIRM, and SpectroHelmert +
      unsupervised Riemannian Procrustes Analysis (RPA, raw-OAS & post-Helmert).
  1e: True per-fold (8, 75) Stream 1 (PartCoh-LogFOOOF) P1 logit export
      (fp32, TF32=False, 40 epochs x 10 seeds, CUDA/CPU) and full fold-disjoint
      external UNM Mondrian CV+ (Table 5) recomputation.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import wilcoxon
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sklearn.covariance import OAS
from fpcsw.layer2_conformal import cv_plus_conformal_sets, evaluate_dual_metrics, naive_confidence_selective_sets
from fpcsw.layer3_xai_audit import paired_bootstrap_delta_auroc
from papers.paper3_pd_eeg.helmert_bures_eeg import (
    HelmertBuresEEG,
    build_helmert_basis,
    fit_huber_tyler_spd_fp64,
    fit_naive_pre_helmert_tyler_audit,
    project_helmert_first,
    spd_invsqrt,
    spd_log,
    spd_sqrt,
)


def _ensure_spd(mat: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    m = 0.5 * (np.asarray(mat, dtype=np.float64) + np.asarray(mat, dtype=np.float64).T)
    ev, V = np.linalg.eigh(m)
    scale = max(float(np.max(ev)), 1e-12)
    ev = np.maximum(ev, eps * scale)
    return (V * ev[None, :]) @ V.T


def _oas_cov(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    X = X - X.mean(axis=1, keepdims=True)
    return OAS(assume_centered=True).fit(X.T).covariance_
from papers.paper3_pd_eeg.run_v3_upgrades import (
    _clopper_pearson_ci,
    _collect_covs_and_er,
    _conformal_set_diagnostics,
    _extract_unm_indices,
    _subset_covs,
)
from papers.paper3_pd_eeg.spectrohelmert import SpectroHelmertFusion

CKPT_DIR = REPO_ROOT / "checkpoints" / "paper3_pd_eeg"
OUT_DIR = REPO_ROOT / "results" / "paper3_pd_eeg" / "v9"
BANDS6 = ("broad", "theta", "alpha", "low_beta", "high_beta", "low_gamma")


def _jdump(obj: Any, path: Path) -> None:
    def _conv(x: Any) -> Any:
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, (np.floating,)):
            return None if not np.isfinite(float(x)) else float(x)
        if isinstance(x, (np.integer,)):
            return int(x)
        if isinstance(x, (np.bool_,)):
            return bool(x)
        if isinstance(x, float) and not np.isfinite(x):
            return None
        if isinstance(x, dict):
            return {str(k): _conv(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [_conv(v) for v in x]
        return x

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_conv(obj), indent=2), encoding="utf-8")


def _load_pkl(name: str) -> List[Dict[str, Any]]:
    with open(CKPT_DIR / name, "rb") as f:
        return pickle.load(f)


def _load_manifests() -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    df_i = pd.read_csv(CKPT_DIR / "v2_manifest_iowa.csv")
    df_u = pd.read_csv(CKPT_DIR / "v2_manifest_unm.csv")
    c61 = json.loads((CKPT_DIR / "v2_common_61_channels.json").read_text(encoding="utf-8"))
    return df_i, df_u, c61


def _safe_tyler_fp64(
    X: np.ndarray,
    *,
    shrinkage: float = 0.0,
    max_iter: int = 100,
    tol: float = 1e-7,
) -> Tuple[Optional[np.ndarray], bool, float]:
    """Direct fp64 Tyler scatter with optional linear shrinkage to trace-normalized I.

    Returns (cov_or_none, failed_bool, cond_num).
    """
    X = np.asarray(X, dtype=np.float64)
    p, n = X.shape
    X = X - X.mean(axis=1, keepdims=True)
    if n <= 1 or not np.all(np.isfinite(X)):
        return None, True, float("inf")
    S = (X @ X.T) / float(n)
    tr = float(np.trace(S))
    if not np.isfinite(tr) or tr <= 0.0:
        return None, True, float("inf")
    S = S / (tr / float(p))
    if shrinkage > 0.0:
        S = (1.0 - shrinkage) * S + shrinkage * np.eye(p, dtype=np.float64)
    for _ in range(max_iter):
        try:
            evals = np.linalg.eigvalsh(0.5 * (S + S.T))
            if not np.all(np.isfinite(evals)) or float(np.min(evals)) <= 1e-12 * max(float(np.max(evals)), 1e-18):
                return None, True, float("inf")
            S_inv = np.linalg.inv(0.5 * (S + S.T))
        except np.linalg.LinAlgError:
            return None, True, float("inf")
        q = np.einsum("it,ij,jt->t", X, S_inv, X)
        if not np.all(np.isfinite(q)) or float(np.min(q)) <= 1e-18:
            return None, True, float("inf")
        w = float(p) / q
        S_new = ((X * w) @ X.T) / float(n)
        S_new = 0.5 * (S_new + S_new.T)
        tr_new = float(np.trace(S_new))
        if not np.isfinite(tr_new) or tr_new <= 0.0:
            return None, True, float("inf")
        S_new = S_new / (tr_new / float(p))
        if shrinkage > 0.0:
            S_new = (1.0 - shrinkage) * S_new + shrinkage * np.eye(p, dtype=np.float64)
        diff = float(np.linalg.norm(S_new - S, ord="fro") / max(np.linalg.norm(S, ord="fro"), 1e-12))
        S = S_new
        if diff < tol:
            break
    ev = np.linalg.eigvalsh(0.5 * (S + S.T))
    if not np.all(np.isfinite(ev)) or float(np.min(ev)) <= 0.0:
        return None, True, float("inf")
    cond = float(np.max(ev) / max(float(np.min(ev)), 1e-30))
    return S, False, cond


def _rel_frob(A: Optional[np.ndarray], B: Optional[np.ndarray]) -> float:
    if A is None or B is None:
        return float("nan")
    return float(np.linalg.norm(A - B, ord="fro") / max(float(np.linalg.norm(A, ord="fro")), 1e-12))


# ---------------------------------------------------------------------------
# Step 1A: Table 4 rank-fix & estimator controls (312 real recordings)
# ---------------------------------------------------------------------------
def step1a_table4_rankfix_controls(common_61: List[str]) -> Dict[str, Any]:
    print("[1A] Running 312-recording rank-fix controls (unreg post-Helmert, CAR+drop-1, CAR+shrunk, OAS+PCA)...", flush=True)
    Q61 = build_helmert_basis(len(common_61))
    Q19 = build_helmert_basis(19)
    pz_i = common_61.index("Pz")
    cpz_i = common_61.index("CPz")

    def _run_cohort(pkl_name: str, Q: np.ndarray, ref_from: int, ref_to: int, mode: str, pca_r: int) -> Dict[str, Any]:
        items = _load_pkl(pkl_name)
        n_rec = len(items)
        methods = [
            "pre_helmert_tyler_unreg",
            "post_helmert_tyler_unreg",
            "post_helmert_tyler_shrunk",
            "car_drop_last_unreg",
            "car_drop_last_shrunk",
            "car_tyler_shrunk",
            "oas_pca",
        ]
        errs: Dict[str, List[float]] = {m: [] for m in methods}
        conds: Dict[str, List[float]] = {m: [] for m in methods}
        nans: Dict[str, int] = {m: 0 for m in methods}

        for it in items:
            ep = np.asarray(it["eeg_epochs_125hz"], dtype=np.float64)
            x = ep[:2].transpose(1, 0, 2).reshape(ep.shape[1], -1)
            if mode == "common_mode":
                x1 = x.copy()
                rng = np.random.default_rng(42)
                offset = rng.normal(0.0, 5.0 * (np.std(x) + 1e-6), size=(1, x.shape[1]))
                x2 = x1 + offset
            else:
                x1 = x - x[ref_from : ref_from + 1]
                x2 = x1 - x1[ref_to : ref_to + 1]

            # 1) Pre-Helmert unregularized Tyler (reference-included)
            b1 = fit_naive_pre_helmert_tyler_audit(x1, Q, eps_diag=0.0)
            if b1["tyler_singular_or_nan"]:
                nans["pre_helmert_tyler_unreg"] += 1

            # 2) Post-Helmert unregularized Tyler (alpha=0.0)
            t1 = project_helmert_first(x1, Q)
            t2 = project_helmert_first(x2, Q)
            hu1, f1, k1 = _safe_tyler_fp64(t1, shrinkage=0.0)
            hu2, f2, _ = _safe_tyler_fp64(t2, shrinkage=0.0)
            if f1 or f2:
                nans["post_helmert_tyler_unreg"] += 1
            else:
                errs["post_helmert_tyler_unreg"].append(_rel_frob(hu1, hu2))
                conds["post_helmert_tyler_unreg"].append(k1)

            # 3) Post-Helmert tyler_shrunk (alpha=0.05) — matches Table 4
            hs1 = fit_huber_tyler_spd_fp64(t1, estimator="tyler_shrunk", shrinkage=0.05, max_samples=1000)
            hs2 = fit_huber_tyler_spd_fp64(t2, estimator="tyler_shrunk", shrinkage=0.05, max_samples=1000)
            if not (np.all(np.isfinite(hs1)) and np.all(np.isfinite(hs2))):
                nans["post_helmert_tyler_shrunk"] += 1
            else:
                errs["post_helmert_tyler_shrunk"].append(_rel_frob(hs1, hs2))
                ev = np.linalg.eigvalsh(0.5 * (hs1 + hs1.T))
                conds["post_helmert_tyler_shrunk"].append(float(np.max(ev) / max(float(np.min(ev)), 1e-30)))

            # 4 & 5) Standard CAR + drop last channel (C-1 dim)
            c1 = x1 - x1.mean(axis=0, keepdims=True)
            c2 = x2 - x2.mean(axis=0, keepdims=True)
            cd1, cd2 = c1[:-1], c2[:-1]
            du1, df1, dk1 = _safe_tyler_fp64(cd1, shrinkage=0.0)
            du2, df2, _ = _safe_tyler_fp64(cd2, shrinkage=0.0)
            if df1 or df2:
                nans["car_drop_last_unreg"] += 1
            else:
                errs["car_drop_last_unreg"].append(_rel_frob(du1, du2))
                conds["car_drop_last_unreg"].append(dk1)

            ds1, dsf1, dsk1 = _safe_tyler_fp64(cd1, shrinkage=0.05)
            ds2, dsf2, _ = _safe_tyler_fp64(cd2, shrinkage=0.05)
            if dsf1 or dsf2:
                nans["car_drop_last_shrunk"] += 1
            else:
                errs["car_drop_last_shrunk"].append(_rel_frob(ds1, ds2))
                conds["car_drop_last_shrunk"].append(dsk1)

            # 6) Standard CAR + tyler_shrunk (alpha=0.05) in full C-dim (rank-deficient nullspace)
            cs1, csf1, csk1 = _safe_tyler_fp64(c1, shrinkage=0.05)
            cs2, csf2, _ = _safe_tyler_fp64(c2, shrinkage=0.05)
            if csf1 or csf2:
                nans["car_tyler_shrunk"] += 1
            else:
                errs["car_tyler_shrunk"].append(_rel_frob(cs1, cs2))
                conds["car_tyler_shrunk"].append(csk1)

            # 7) Standard T3_31/T3_44 OAS + PCA top-r covariance spectrum
            o1 = _oas_cov(c1)
            o2 = _oas_cov(c2)
            ev1 = np.sort(np.linalg.eigvalsh(0.5 * (o1 + o1.T)))[::-1][:pca_r]
            ev2 = np.sort(np.linalg.eigvalsh(0.5 * (o2 + o2.T)))[::-1][:pca_r]
            errs["oas_pca"].append(float(np.linalg.norm(ev1 - ev2) / max(float(np.linalg.norm(ev1)), 1e-12)))
            conds["oas_pca"].append(float(ev1[0] / max(float(ev1[-1]), 1e-30)))

        summary: Dict[str, Any] = {"n_recordings": n_rec, "mode": mode}
        for m in methods:
            summary[m] = {
                "nan_count": int(nans[m]),
                "err_median": float(np.median(errs[m])) if errs[m] else None,
                "err_max": float(np.max(errs[m])) if errs[m] else None,
                "cond_median": float(np.median(conds[m])) if conds[m] else None,
                "cond_max": float(np.max(conds[m])) if conds[m] else None,
            }
        return summary

    out = {
        "iowa_pz_to_cpz": _run_cohort("v2_features_iowa_EO_P1.pkl", Q61, pz_i, cpz_i, "swap", pca_r=20),
        "unm_eo_cpz_to_pz": _run_cohort("v2_features_unm_EO_P1.pkl", Q61, cpz_i, pz_i, "swap", pca_r=20),
        "ahepa_a1a2_common_mode": _run_cohort("v2_t2_19ch_ahepa_EC_P1.pkl", Q19, 0, 1, "common_mode", pca_r=14),
    }
    out["totals_nan_312"] = {
        m: int(sum(out[c][m]["nan_count"] for c in ("iowa_pz_to_cpz", "unm_eo_cpz_to_pz", "ahepa_a1a2_common_mode")))
        for m in ("pre_helmert_tyler_unreg", "post_helmert_tyler_unreg", "post_helmert_tyler_shrunk",
                  "car_drop_last_unreg", "car_drop_last_shrunk", "car_tyler_shrunk", "oas_pca")
    }
    print("  -> Total NaNs / 312:", out["totals_nan_312"], flush=True)
    for c in ("iowa_pz_to_cpz", "unm_eo_cpz_to_pz", "ahepa_a1a2_common_mode"):
        d = out[c]
        print(f"  -> {c}: post_unreg med={d['post_helmert_tyler_unreg']['err_median']:.2e} (cond={d['post_helmert_tyler_unreg']['cond_median']:.1f}), "
              f"car_drop1_unreg med={d['car_drop_last_unreg']['err_median']:.2e} (cond={d['car_drop_last_unreg']['cond_median']:.1f}), "
              f"car_shrunk cond={d['car_tyler_shrunk']['cond_median']:.1f}, oas_pca med={d['oas_pca']['err_median']:.2e}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Step 1B: Stream 1 ablations + P1-P3 tremor-partialized classifier impact
# ---------------------------------------------------------------------------
def step1b_stream1_ablations_and_tremor(df_iowa: pd.DataFrame, df_unm: pd.DataFrame) -> Dict[str, Any]:
    print("[1B] Computing Stream 1 6-variant ablations & P1-P3 Raw/ZL/WF tremor-partialized classifier impact...", flush=True)
    y_i = df_iowa["label"].to_numpy(dtype=int)
    folds = df_iowa["fold"].to_numpy(dtype=int)
    idx_on, y_on, idx_off, y_off = _extract_unm_indices(df_unm)
    strata = df_unm["tremor_stratum"].astype(str).to_numpy()
    bids = df_unm["bids_sub"].astype(str).to_numpy()

    def _p_boot(yt: np.ndarray, p_ref: np.ndarray, p_alt: np.ndarray) -> float:
        r = paired_bootstrap_delta_auroc(yt, p_ref, p_alt, n_resamples=2000, seed=42)
        return float(r["p_two_sided"] if isinstance(r, dict) else r.p_two_sided)

    # 1) Stream 1 P1 6-variant ablations
    ablations: Dict[str, Any] = {}
    ref_pc = json.loads((CKPT_DIR / "v2_nb04_pc_P1_fixed_agg.json").read_text(encoding="utf-8"))
    ref_oof = np.asarray(ref_pc["oof"], dtype=np.float64)
    ref_eo = np.asarray(ref_pc["unm_eo"], dtype=np.float64)
    ref_ec = np.asarray(ref_pc["unm_ec"], dtype=np.float64)

    for tag in ("fixed", "knee", "no_age", "no_apoff", "no_osc", "no_parcor"):
        d = json.loads((CKPT_DIR / f"v2_nb04_pc_P1_{tag}_agg.json").read_text(encoding="utf-8"))
        oof = np.asarray(d["oof"], dtype=np.float64)
        eo = np.asarray(d["unm_eo"], dtype=np.float64)
        ec = np.asarray(d["unm_ec"], dtype=np.float64)
        row = {
            "iowa": float(roc_auc_score(y_i, oof)),
            "eo_on": float(roc_auc_score(y_on, eo[idx_on])),
            "eo_off": float(roc_auc_score(y_off, eo[idx_off])),
            "ec_on": float(roc_auc_score(y_on, ec[idx_on])),
            "ec_off": float(roc_auc_score(y_off, ec[idx_off])),
        }
        row["mean_ext"] = float(np.mean([row["eo_on"], row["eo_off"], row["ec_on"], row["ec_off"]]))
        if tag != "fixed":
            row["p_vs_fixed_iowa"] = _p_boot(y_i, ref_oof, oof)
            row["p_vs_fixed_eo_on"] = _p_boot(y_on, ref_eo[idx_on], eo[idx_on])
            row["p_vs_fixed_eo_off"] = _p_boot(y_off, ref_eo[idx_off], eo[idx_off])
            row["p_vs_fixed_ec_on"] = _p_boot(y_on, ref_ec[idx_on], ec[idx_on])
            row["p_vs_fixed_ec_off"] = _p_boot(y_off, ref_ec[idx_off], ec[idx_off])
        ablations[tag] = row
        print(f"  -> S1 P1 {tag:10s}: Iowa={row['iowa']:.4f} EO={row['eo_on']:.4f}/{row['eo_off']:.4f} EC={row['ec_on']:.4f}/{row['ec_off']:.4f} MeanExt={row['mean_ext']:.4f}", flush=True)

    # 2) Tremor-partialized EO classifier impact across P1-P3 (Stream 1 AND fused SpectroHelmert)
    tremor_impact: Dict[str, Any] = {}
    v7_fpcsw = json.loads((REPO_ROOT / "results" / "paper3_pd_eeg" / "v7" / "v7_fpcsw_exact_ccnaive.json").read_text(encoding="utf-8"))
    v7_raw_t = json.loads((REPO_ROOT / "results" / "paper3_pd_eeg" / "v7" / "v7_t3_40_raw.json").read_text(encoding="utf-8"))
    for arm in ("P1", "P2", "P3"):
        pc = json.loads((CKPT_DIR / f"v2_nb04_pc_{arm}_fixed_agg.json").read_text(encoding="utf-8"))
        hb = json.loads((REPO_ROOT / "results" / "paper3_pd_eeg" / "v7" / "v7_hb_ablations_huber.json").read_text(encoding="utf-8"))["arms"][arm]["HB_BW_Huber"]

        # Stream 1 Raw / ZL / WF probabilities
        s1_raw = np.asarray(pc["unm_eo"], dtype=np.float64)
        s1_zl = np.asarray(pc["unm_eo_zl"], dtype=np.float64)
        s1_wf = np.asarray(pc["unm_eo_wf"], dtype=np.float64)

        # Fused SpectroHelmert (equal-z locked strictly on Iowa OOF, applied identically to Raw / ZL / WF Stream 1 logits)
        z_pc_i = np.asarray(pc["oof_logit"], dtype=np.float64)
        z_hb_i = np.asarray(hb["oof_logit"], dtype=np.float64)
        z_pc_raw = np.asarray(pc["unm_eo_logit"], dtype=np.float64)
        z_pc_zl = np.asarray(pc["unm_eo_zl_logit"], dtype=np.float64)
        z_pc_wf = np.asarray(pc["unm_eo_wf_logit"], dtype=np.float64)
        z_hb_eo = np.asarray(hb["unm_eo_logit"], dtype=np.float64)

        # Build (8, 75, 2) target tensors (broadcasting Stream 2 agg or saved fold logits if present)
        # Note: Equal-z is deterministic fold-by-fold linear combination; use Iowa-OOF fit directly
        fus = SpectroHelmertFusion(per_stream_temp=True, fusion_mode="equal_z", reg_strength=0.0).fit_nested_oof(
            {"partcoh": z_pc_i, "hb": z_hb_i},
            y_i, folds,
            logits_dict_targets={
                "raw": np.repeat(np.stack([z_pc_raw, z_hb_eo], axis=1)[None, :, :], 8, axis=0),
                "zl": np.repeat(np.stack([z_pc_zl, z_hb_eo], axis=1)[None, :, :], 8, axis=0),
                "wf": np.repeat(np.stack([z_pc_wf, z_hb_eo], axis=1)[None, :, :], 8, axis=0),
            },
        )
        sh_raw = fus["target_mean_probs"]["raw"]
        sh_zl = fus["target_mean_probs"]["zl"]
        sh_wf = fus["target_mean_probs"]["wf"]

        arm_dict: Dict[str, Any] = {}
        for mname, p_raw, p_zl, p_wf in (
            ("PartCoh_LogFOOOF", s1_raw, s1_zl, s1_wf),
            ("SpectroHelmert_EqualZ", sh_raw, sh_zl, sh_wf),
        ):
            def _stats_for(p: np.ndarray) -> Dict[str, float]:
                return {
                    "eo_on_auroc": float(roc_auc_score(y_on, p[idx_on])),
                    "eo_off_auroc": float(roc_auc_score(y_off, p[idx_off])),
                    "eo_on_bal": float(balanced_accuracy_score(y_on, (p[idx_on] >= 0.5).astype(int))),
                    "eo_off_bal": float(balanced_accuracy_score(y_off, (p[idx_off] >= 0.5).astype(int))),
                }

            stratum_stats: Dict[str, Any] = {}
            for st in ("HC", "PD_NonTremulous", "PD_RestTremor+"):
                m = strata == st
                dzl = p_zl[m] - p_raw[m]
                dwf = p_wf[m] - p_raw[m]
                w_zl = float(wilcoxon(dzl).pvalue) if np.any(dzl != 0) else 1.0
                w_wf = float(wilcoxon(dwf).pvalue) if np.any(dwf != 0) else 1.0
                sd = {
                    "n_sessions": int(m.sum()),
                    "n_unique": int(len(np.unique(bids[m]))),
                    "mean_d_zl": float(np.mean(dzl)),
                    "mean_abs_d_zl": float(np.mean(np.abs(dzl))),
                    "wilc_p_zl": w_zl,
                    "mean_d_wf": float(np.mean(dwf)),
                    "mean_abs_d_wf": float(np.mean(np.abs(dwf))),
                    "wilc_p_wf": w_wf,
                }
                if st == "PD_RestTremor+":
                    df_tmp = pd.DataFrame({"bids": bids[m], "dzl": dzl, "dwf": dwf}).groupby("bids").mean()
                    sd["unique_mean_d_zl"] = float(df_tmp["dzl"].mean())
                    sd["unique_mean_d_wf"] = float(df_tmp["dwf"].mean())
                    sd["unique_wilc_p_wf"] = float(wilcoxon(df_tmp["dwf"]).pvalue) if np.any(df_tmp["dwf"] != 0) else 1.0
                stratum_stats[st] = sd

            arm_dict[mname] = {
                "raw": _stats_for(p_raw),
                "zl": _stats_for(p_zl),
                "wf": _stats_for(p_wf),
                "p_wf_vs_raw_eo_on": _p_boot(y_on, p_raw[idx_on], p_wf[idx_on]),
                "p_wf_vs_raw_eo_off": _p_boot(y_off, p_raw[idx_off], p_wf[idx_off]),
                "strata": stratum_stats,
            }
            print(f"  -> {arm} {mname:21s} | EO-ON: {arm_dict[mname]['raw']['eo_on_auroc']:.4f}->{arm_dict[mname]['zl']['eo_on_auroc']:.4f}->{arm_dict[mname]['wf']['eo_on_auroc']:.4f} "
                  f"| EO-OFF: {arm_dict[mname]['raw']['eo_off_auroc']:.4f}->{arm_dict[mname]['zl']['eo_off_auroc']:.4f}->{arm_dict[mname]['wf']['eo_off_auroc']:.4f} "
                  f"(p_on={arm_dict[mname]['p_wf_vs_raw_eo_on']:.3f}, p_off={arm_dict[mname]['p_wf_vs_raw_eo_off']:.3f})", flush=True)
        tremor_impact[arm] = arm_dict

    return {"p1_stream1_ablations": ablations, "tremor_partialized_classifier": tremor_impact}


# ---------------------------------------------------------------------------
# Step 1C: Matched Iowa-OOF balanced-NLL calibration across all Table 3 P1 models
# ---------------------------------------------------------------------------
def _fit_bal_nll_temp(z: np.ndarray, y: np.ndarray) -> float:
    w = np.where(y == 1, 0.5 / max(1, np.sum(y == 1)), 0.5 / max(1, np.sum(y == 0)))
    def _nll(log_t: np.ndarray) -> float:
        t = np.exp(float(log_t[0]))
        p = np.clip(expit(z / t), 1e-7, 1.0 - 1e-7)
        return float(-np.sum(w * (y * np.log(p) + (1 - y) * np.log(1 - p))))
    res = minimize(_nll, x0=np.array([0.0]), bounds=[(0.0, np.log(10.0))], method="L-BFGS-B")
    return float(np.exp(res.x[0]))


def _fit_bal_nll_affine(z: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    w = np.where(y == 1, 0.5 / max(1, np.sum(y == 1)), 0.5 / max(1, np.sum(y == 0)))
    def _nll(params: np.ndarray) -> float:
        a, b = float(params[0]), float(params[1])
        p = np.clip(expit(a * z + b), 1e-7, 1.0 - 1e-7)
        return float(-np.sum(w * (y * np.log(p) + (1 - y) * np.log(1 - p))) + 1e-3 * (a - 1.0) ** 2 + 1e-3 * b ** 2)
    res = minimize(_nll, x0=np.array([1.0, 0.0]), bounds=[(0.05, 5.0), (-4.0, 4.0)], method="L-BFGS-B")
    return float(res.x[0]), float(res.x[1])


def _op_summary(y_i: np.ndarray, pi: np.ndarray, y_on: np.ndarray, y_off: np.ndarray, peo: np.ndarray, pec: np.ndarray, idx_on: np.ndarray, idx_off: np.ndarray) -> Dict[str, Any]:
    yh_i = (pi >= 0.5).astype(int)
    splits = [(y_on, peo[idx_on]), (y_off, peo[idx_off]), (y_on, pec[idx_on]), (y_off, pec[idx_off])]
    accs, bals, f1s, sns, sps = [], [], [], [], []
    for yt, pt in splits:
        yh = (pt >= 0.5).astype(int)
        accs.append(float(accuracy_score(yt, yh)))
        bals.append(float(balanced_accuracy_score(yt, yh)))
        f1s.append(float(f1_score(yt, yh, average="macro")))
        sns.append(float(np.mean(yh[yt == 1] == 1)))
        sps.append(float(np.mean(yh[yt == 0] == 0)))
    return {
        "iowa_acc": float(accuracy_score(y_i, yh_i)),
        "iowa_bal": float(balanced_accuracy_score(y_i, yh_i)),
        "iowa_sn": float(np.mean(yh_i[y_i == 1] == 1)),
        "iowa_sp": float(np.mean(yh_i[y_i == 0] == 0)),
        "ext_acc": float(np.mean(accs)),
        "ext_bal": float(np.mean(bals)),
        "ext_f1": float(np.mean(f1s)),
        "ext_sn_min": float(np.min(sns)),
        "ext_sn_max": float(np.max(sns)),
        "ext_sp_min": float(np.min(sps)),
        "ext_sp_max": float(np.max(sps)),
        "ec_off_bal": float(bals[3]),
    }


def step1c_matched_calibration_table3(df_iowa: pd.DataFrame, df_unm: pd.DataFrame) -> Dict[str, Any]:
    print("[1C] Running matched Iowa-OOF balanced-NLL calibration across all Table 3 P1 models...", flush=True)
    y_i = df_iowa["label"].to_numpy(dtype=int)
    folds = df_iowa["fold"].to_numpy(dtype=int)
    uniq_f = sorted(np.unique(folds).tolist())
    idx_on, y_on, idx_off, y_off = _extract_unm_indices(df_unm)

    v7_fp = json.loads((REPO_ROOT / "results" / "paper3_pd_eeg" / "v7" / "v7_fpcsw_exact_ccnaive.json").read_text(encoding="utf-8"))
    v7_t40 = json.loads((REPO_ROOT / "results" / "paper3_pd_eeg" / "v7" / "v7_t3_40_raw.json").read_text(encoding="utf-8"))
    sh_p1 = v7_fp["P1"]["fusion_modes"]["v3_equal_z_50_50"]

    def _load_nb03(name: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        d = json.loads((CKPT_DIR / f"v2_nb03_P1_{name}.json").read_text(encoding="utf-8"))
        return np.asarray(d["oof"], float), np.asarray(d["unm_eo"], float), np.asarray(d["unm_ec"], float)

    def _load_nb04(name: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        d = json.loads((CKPT_DIR / name).read_text(encoding="utf-8"))
        return np.asarray(d["oof"], float), np.asarray(d["unm_eo"], float), np.asarray(d["unm_ec"], float)

    v7_hb_p1 = json.loads((REPO_ROOT / "results" / "paper3_pd_eeg" / "v7" / "v7_hb_ablations_huber.json").read_text(encoding="utf-8"))["arms"]["P1"]
    models: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {
        "SpectroHelmert": (np.asarray(sh_p1["oof_probs"], float), np.asarray(sh_p1["unm_eo_probs"], float), np.asarray(sh_p1["unm_ec_probs"], float)),
        "Helmert-BW": (np.asarray(v7_hb_p1["HB_BW_Huber"]["oof_prob"], float), np.asarray(v7_hb_p1["HB_BW_Huber"]["unm_eo_prob"], float), np.asarray(v7_hb_p1["HB_BW_Huber"]["unm_ec_prob"], float)),
        "Helmert-AIRM": (np.asarray(v7_hb_p1["HB_AIRM_Trimmed"]["oof_prob"], float), np.asarray(v7_hb_p1["HB_AIRM_Trimmed"]["unm_eo_prob"], float), np.asarray(v7_hb_p1["HB_AIRM_Trimmed"]["unm_ec_prob"], float)),
        "PartCoh-LogFOOOF": _load_nb04("v2_nb04_pc_P1_fixed_agg.json"),
        "FBCNet": _load_nb03("FBCNet_fp32"),
        "ShallowConvNet": _load_nb03("ShallowConvNet_fp32"),
        "EEGNet": _load_nb03("EEGNet_fp32"),
        "FOOOF+LogReg": _load_nb03("FOOOF_LogReg"),
        "LEAPD": _load_nb03("T3_30_LEAPD"),
        "TSA-AIRM": (
            np.asarray(v7_t40["P1"]["T3_40_TSA_AIRM"]["oof"], float),
            np.asarray(v7_t40["P1"]["T3_40_TSA_AIRM"]["unm_eo"], float),
            np.asarray(v7_t40["P1"]["T3_40_TSA_AIRM"]["unm_ec"], float),
        ),
    }

    out: Dict[str, Any] = {"cnn_loss_note": "baselines.py:780 uses BCEWithLogitsLoss(pos_weight=n_neg/n_pos), identical positive weighting to PartCoh-LogFOOOF.", "models": {}}
    for mname, (pi, peo, pec) in models.items():
        zi = logit(np.clip(pi, 1e-6, 1.0 - 1e-6))
        zeo = logit(np.clip(peo, 1e-6, 1.0 - 1e-6))
        zec = logit(np.clip(pec, 1e-6, 1.0 - 1e-6))

        # Raw
        raw_s = _op_summary(y_i, pi, y_on, y_off, peo, pec, idx_on, idx_off)

        # Nested Iowa-OOF Temp-only (T>=1)
        pi_t = np.zeros_like(pi)
        peo_t_f, pec_t_f, ts = [], [], []
        for fid in uniq_f:
            tr, va = folds != fid, folds == fid
            t = _fit_bal_nll_temp(zi[tr], y_i[tr])
            ts.append(t)
            pi_t[va] = expit(zi[va] / t)
            peo_t_f.append(expit(zeo / t))
            pec_t_f.append(expit(zec / t))
        temp_s = _op_summary(y_i, pi_t, y_on, y_off, np.mean(peo_t_f, axis=0), np.mean(pec_t_f, axis=0), idx_on, idx_off)
        temp_s["mean_T"] = float(np.mean(ts))

        # Nested Iowa-OOF Affine balanced-NLL Platt (a*z+b)
        pi_a = np.zeros_like(pi)
        peo_a_f, pec_a_f, a_list, b_list = [], [], [], []
        for fid in uniq_f:
            tr, va = folds != fid, folds == fid
            a, b = _fit_bal_nll_affine(zi[tr], y_i[tr])
            a_list.append(a); b_list.append(b)
            pi_a[va] = expit(a * zi[va] + b)
            peo_a_f.append(expit(a * zeo + b))
            pec_a_f.append(expit(a * zec + b))
        aff_s = _op_summary(y_i, pi_a, y_on, y_off, np.mean(peo_a_f, axis=0), np.mean(pec_a_f, axis=0), idx_on, idx_off)
        aff_s["mean_a"] = float(np.mean(a_list))
        aff_s["mean_b"] = float(np.mean(b_list))

        out["models"][mname] = {"raw": raw_s, "bal_temp_oof": temp_s, "bal_affine_oof": aff_s}
        print(f"  -> {mname:17s} | RAW I={raw_s['iowa_bal']*100:4.1f}% E={raw_s['ext_bal']*100:4.1f}% EC-OFF={raw_s['ec_off_bal']*100:4.1f}% "
              f"| AFF-BAL I={aff_s['iowa_bal']*100:4.1f}% E={aff_s['ext_bal']*100:4.1f}% (Sn {aff_s['ext_sn_min']*100:.0f}-{aff_s['ext_sn_max']*100:.0f}%, Sp {aff_s['ext_sp_min']*100:.0f}-{aff_s['ext_sp_max']*100:.0f}%) EC-OFF={aff_s['ec_off_bal']*100:4.1f}%", flush=True)
    return out


# ---------------------------------------------------------------------------
# Step 1D: All-3-arm per-split (N=50) sensitivity + RPA (JNE_NILSSON2026)
# ---------------------------------------------------------------------------
def _rpa_fit_transform_band(
    covs_src: List[np.ndarray],
    covs_tgt: List[np.ndarray],
    *,
    stretch: bool = True,
    eps: float = 1e-10,
) -> Tuple[np.ndarray, np.ndarray]:
    """Unsupervised Riemannian Procrustes Analysis (Log-Euclidean recentering + dispersion stretching)."""
    Ls = np.stack([spd_log(_ensure_spd(c, eps=eps), eps=eps) for c in covs_src], axis=0)
    Lt = np.stack([spd_log(_ensure_spd(c, eps=eps), eps=eps) for c in covs_tgt], axis=0)
    Ms = np.mean(Ls, axis=0)
    Mt = np.mean(Lt, axis=0)
    Ts = Ls - Ms[None, :, :]
    Tt = Lt - Mt[None, :, :]
    if stretch:
        ds = float(np.sqrt(np.mean(np.sum(Ts * Ts, axis=(1, 2)))))
        dt = float(np.sqrt(np.mean(np.sum(Tt * Tt, axis=(1, 2)))))
        ratio = np.clip(ds / max(dt, 1e-12), 0.25, 4.0)
        Tt = Tt * ratio
    iu = np.triu_indices(Ls.shape[1])
    w = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))
    return Ts[:, iu[0], iu[1]] * w[None, :], Tt[:, iu[0], iu[1]] * w[None, :]


def _run_rpa_baseline(
    ci: Dict[str, List[np.ndarray]],
    cuo: Dict[str, List[np.ndarray]],
    cuc: Dict[str, List[np.ndarray]],
    y_i: np.ndarray,
    folds: np.ndarray,
    idx_on: np.ndarray,
    y_on: np.ndarray,
    idx_off: np.ndarray,
    y_off: np.ndarray,
    *,
    pca_dim: int = 24,
) -> Dict[str, Any]:
    uniq_f = sorted(np.unique(folds).tolist())
    oof = np.zeros(len(y_i), dtype=np.float64)
    peo_f, pec_f = [], []
    for fid in uniq_f:
        tr, va = np.where(folds != fid)[0], np.where(folds == fid)[0]
        Xtr_b, Xva_b, Xeo_b, Xec_b = [], [], [], []
        for b in BANDS6:
            c_tr = [ci[b][i] for i in tr]
            c_va = [ci[b][i] for i in va]
            c_eo = cuo[b]
            c_ec = cuc[b]
            # For Iowa OOF (same domain), recenter strictly to source-fold mean (no leakage)
            Ls_tr = np.stack([spd_log(_ensure_spd(c), eps=1e-10) for c in c_tr], axis=0)
            Ls_va = np.stack([spd_log(_ensure_spd(c), eps=1e-10) for c in c_va], axis=0)
            Ms = np.mean(Ls_tr, axis=0)
            iu = np.triu_indices(Ls_tr.shape[1])
            w = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))
            T_tr = (Ls_tr - Ms[None])[:, iu[0], iu[1]] * w[None]
            T_va = (Ls_va - Ms[None])[:, iu[0], iu[1]] * w[None]
            _, T_eo = _rpa_fit_transform_band(c_tr, c_eo, stretch=True)
            _, T_ec = _rpa_fit_transform_band(c_tr, c_ec, stretch=True)
            Xtr_b.append(T_tr); Xva_b.append(T_va); Xeo_b.append(T_eo); Xec_b.append(T_ec)
        Xtr = np.concatenate(Xtr_b, axis=1)
        Xva = np.concatenate(Xva_b, axis=1)
        Xeo = np.concatenate(Xeo_b, axis=1)
        Xec = np.concatenate(Xec_b, axis=1)
        k_pca = min(pca_dim, Xtr.shape[0] - 2, Xtr.shape[1])
        pca = PCA(n_components=k_pca, random_state=42).fit(Xtr)
        sc = StandardScaler().fit(pca.transform(Xtr))
        clf = LogisticRegressionCV(
            Cs=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0],
            cv=5, scoring="roc_auc", class_weight="balanced", max_iter=2000, random_state=42,
        )
        clf.fit(sc.transform(pca.transform(Xtr)), y_i[tr])
        oof[va] = clf.predict_proba(sc.transform(pca.transform(Xva)))[:, 1]
        peo_f.append(clf.predict_proba(sc.transform(pca.transform(Xeo)))[:, 1])
        pec_f.append(clf.predict_proba(sc.transform(pca.transform(Xec)))[:, 1])
    peo = np.mean(peo_f, axis=0)
    pec = np.mean(pec_f, axis=0)
    res = {
        "iowa": float(roc_auc_score(y_i, oof)),
        "eo_on": float(roc_auc_score(y_on, peo[idx_on])),
        "eo_off": float(roc_auc_score(y_off, peo[idx_off])),
        "ec_on": float(roc_auc_score(y_on, pec[idx_on])),
        "ec_off": float(roc_auc_score(y_off, pec[idx_off])),
        "iowa_bal": float(balanced_accuracy_score(y_i, (oof >= 0.5).astype(int))),
        "ec_off_bal": float(balanced_accuracy_score(y_off, (pec[idx_off] >= 0.5).astype(int))),
    }
    res["mean_ext"] = float(np.mean([res["eo_on"], res["eo_off"], res["ec_on"], res["ec_off"]]))
    res["mean_ext_bal"] = float(np.mean([
        balanced_accuracy_score(y_on, (peo[idx_on] >= 0.5).astype(int)),
        balanced_accuracy_score(y_off, (peo[idx_off] >= 0.5).astype(int)),
        balanced_accuracy_score(y_on, (pec[idx_on] >= 0.5).astype(int)),
        balanced_accuracy_score(y_off, (pec[idx_off] >= 0.5).astype(int)),
    ]))
    return res


def step1d_per_split_all_arms_and_rpa(df_iowa: pd.DataFrame, df_unm: pd.DataFrame) -> Dict[str, Any]:
    print("[1D] Running P1-P3 per-split N=50 sensitivity (BW, AIRM, SpectroHelmert) + RPA baselines (JNE_NILSSON2026)...", flush=True)
    y_i = df_iowa["label"].to_numpy(dtype=int)
    folds = df_iowa["fold"].to_numpy(dtype=int)
    uniq_f = sorted(np.unique(folds).tolist())
    idx_on, y_on, idx_off, y_off = _extract_unm_indices(df_unm)
    sids_all = df_unm["bids_sub"].astype(str).to_numpy()

    sensitivity: Dict[str, Any] = {}
    rpa_results: Dict[str, Any] = {}

    for arm in ("P1", "P2", "P3"):
        fi = _load_pkl(f"v2_features_iowa_EO_{arm}.pkl")
        fuo = _load_pkl(f"v2_features_unm_EO_{arm}.pkl")
        fuc = _load_pkl(f"v2_features_unm_EC_{arm}.pkl")
        ci_hb, er_i = _collect_covs_and_er(fi, key="band_covs")
        cuo_hb, er_uo = _collect_covs_and_er(fuo, key="band_covs")
        cuc_hb, er_uc = _collect_covs_and_er(fuc, key="band_covs")
        ci_oas, _ = _collect_covs_and_er(fi, key="oas_bands")
        cuo_oas, _ = _collect_covs_and_er(fuo, key="oas_bands")
        cuc_oas, _ = _collect_covs_and_er(fuc, key="oas_bands")

        # RPA baselines (JNE_NILSSON2026)
        rpa_oas = _run_rpa_baseline(ci_oas, cuo_oas, cuc_oas, y_i, folds, idx_on, y_on, idx_off, y_off, pca_dim=24)
        rpa_ph = _run_rpa_baseline(ci_hb, cuo_hb, cuc_hb, y_i, folds, idx_on, y_on, idx_off, y_off, pca_dim=24)
        rpa_results[arm] = {"RPA_OAS": rpa_oas, "PostHelmert_RPA": rpa_ph}
        print(f"  -> {arm} RPA-OAS MeanExt={rpa_oas['mean_ext']:.4f} (Iowa={rpa_oas['iowa']:.4f}) | Post-Helmert RPA MeanExt={rpa_ph['mean_ext']:.4f} (Iowa={rpa_ph['iowa']:.4f})", flush=True)

        # Per-split N=50 vs pooled 75 for BW, AIRM, and SpectroHelmert (equal-z with Stream 1)
        pc = json.loads((CKPT_DIR / f"v2_nb04_pc_{arm}_fixed_agg.json").read_text(encoding="utf-8"))
        z_pc_i = np.asarray(pc["oof_logit"], dtype=np.float64)
        z_pc_eo = np.asarray(pc["unm_eo_logit"], dtype=np.float64)
        z_pc_ec = np.asarray(pc["unm_ec_logit"], dtype=np.float64)

        arm_sens: Dict[str, Any] = {}
        for metric, bmode, label in (("bw", "huber", "Helmert_BW"), ("airm", "trimmed", "Helmert_AIRM")):
            oof_z = np.zeros(len(y_i), dtype=np.float64)
            pool_eo, pool_ec = [], []
            ps_eo_on, ps_eo_off, ps_ec_on, ps_ec_off = [], [], [], []
            for fid in uniq_f:
                tr, va = np.where(folds != fid)[0], np.where(folds == fid)[0]
                m = HelmertBuresEEG(subspace_rank=20, transport_gamma=0.7, metric=metric, barycenter_mode=bmode, use_energy_ratios=True)
                m.fit(_subset_covs(ci_hb, tr), y_i[tr], energy_ratios=er_i[tr])
                p_va = m.predict_proba(_subset_covs(ci_hb, va), energy_ratios=er_i[va], adapt_zero_label=False)
                oof_z[va] = logit(np.clip(p_va, 1e-6, 1.0 - 1e-6))

                pool_eo.append(logit(np.clip(m.predict_proba(cuo_hb, energy_ratios=er_uo, adapt_zero_label=True, subject_ids=sids_all), 1e-6, 1.0 - 1e-6)))
                pool_ec.append(logit(np.clip(m.predict_proba(cuc_hb, energy_ratios=er_uc, adapt_zero_label=True, subject_ids=sids_all), 1e-6, 1.0 - 1e-6)))

                ps_eo_on.append(logit(np.clip(m.predict_proba(_subset_covs(cuo_hb, idx_on), energy_ratios=er_uo[idx_on], adapt_zero_label=True, subject_ids=sids_all[idx_on]), 1e-6, 1.0 - 1e-6)))
                ps_eo_off.append(logit(np.clip(m.predict_proba(_subset_covs(cuo_hb, idx_off), energy_ratios=er_uo[idx_off], adapt_zero_label=True, subject_ids=sids_all[idx_off]), 1e-6, 1.0 - 1e-6)))
                ps_ec_on.append(logit(np.clip(m.predict_proba(_subset_covs(cuc_hb, idx_on), energy_ratios=er_uc[idx_on], adapt_zero_label=True, subject_ids=sids_all[idx_on]), 1e-6, 1.0 - 1e-6)))
                ps_ec_off.append(logit(np.clip(m.predict_proba(_subset_covs(cuc_hb, idx_off), energy_ratios=er_uc[idx_off], adapt_zero_label=True, subject_ids=sids_all[idx_off]), 1e-6, 1.0 - 1e-6)))

            z_pool_eo = np.stack(pool_eo, axis=0)
            z_pool_ec = np.stack(pool_ec, axis=0)
            z_ps_eo_on = np.stack(ps_eo_on, axis=0)
            z_ps_eo_off = np.stack(ps_eo_off, axis=0)
            z_ps_ec_on = np.stack(ps_ec_on, axis=0)
            z_ps_ec_off = np.stack(ps_ec_off, axis=0)

            pooled = {
                "eo_on": float(roc_auc_score(y_on, expit(np.mean(z_pool_eo[:, idx_on], axis=0)))),
                "eo_off": float(roc_auc_score(y_off, expit(np.mean(z_pool_eo[:, idx_off], axis=0)))),
                "ec_on": float(roc_auc_score(y_on, expit(np.mean(z_pool_ec[:, idx_on], axis=0)))),
                "ec_off": float(roc_auc_score(y_off, expit(np.mean(z_pool_ec[:, idx_off], axis=0)))),
            }
            ps50 = {
                "eo_on": float(roc_auc_score(y_on, expit(np.mean(z_ps_eo_on, axis=0)))),
                "eo_off": float(roc_auc_score(y_off, expit(np.mean(z_ps_eo_off, axis=0)))),
                "ec_on": float(roc_auc_score(y_on, expit(np.mean(z_ps_ec_on, axis=0)))),
                "ec_off": float(roc_auc_score(y_off, expit(np.mean(z_ps_ec_off, axis=0)))),
            }
            delta = {k: round(ps50[k] - pooled[k], 4) for k in ("eo_on", "eo_off", "ec_on", "ec_off")}
            arm_sens[label] = {"pooled_75": pooled, "per_split_50": ps50, "delta": delta}
            print(f"  -> {arm} {label:14s} delta={delta}", flush=True)

            if metric == "bw":
                # Also compute SpectroHelmert equal-z sensitivity!
                fus_pool = SpectroHelmertFusion(per_stream_temp=True, fusion_mode="equal_z", reg_strength=0.0).fit_nested_oof(
                    {"partcoh": z_pc_i, "hb": oof_z}, y_i, folds,
                    logits_dict_targets={
                        "eo_on": np.stack([np.repeat(z_pc_eo[idx_on][None], 8, axis=0), z_pool_eo[:, idx_on]], axis=2),
                        "eo_off": np.stack([np.repeat(z_pc_eo[idx_off][None], 8, axis=0), z_pool_eo[:, idx_off]], axis=2),
                        "ec_on": np.stack([np.repeat(z_pc_ec[idx_on][None], 8, axis=0), z_pool_ec[:, idx_on]], axis=2),
                        "ec_off": np.stack([np.repeat(z_pc_ec[idx_off][None], 8, axis=0), z_pool_ec[:, idx_off]], axis=2),
                    },
                )
                fus_ps = SpectroHelmertFusion(per_stream_temp=True, fusion_mode="equal_z", reg_strength=0.0).fit_nested_oof(
                    {"partcoh": z_pc_i, "hb": oof_z}, y_i, folds,
                    logits_dict_targets={
                        "eo_on": np.stack([np.repeat(z_pc_eo[idx_on][None], 8, axis=0), z_ps_eo_on], axis=2),
                        "eo_off": np.stack([np.repeat(z_pc_eo[idx_off][None], 8, axis=0), z_ps_eo_off], axis=2),
                        "ec_on": np.stack([np.repeat(z_pc_ec[idx_on][None], 8, axis=0), z_ps_ec_on], axis=2),
                        "ec_off": np.stack([np.repeat(z_pc_ec[idx_off][None], 8, axis=0), z_ps_ec_off], axis=2),
                    },
                )
                sh_p = {k: float(roc_auc_score(y_on if "on" in k else y_off, fus_pool["target_mean_probs"][k])) for k in ("eo_on", "eo_off", "ec_on", "ec_off")}
                sh_s = {k: float(roc_auc_score(y_on if "on" in k else y_off, fus_ps["target_mean_probs"][k])) for k in ("eo_on", "eo_off", "ec_on", "ec_off")}
                sh_d = {k: round(sh_s[k] - sh_p[k], 4) for k in ("eo_on", "eo_off", "ec_on", "ec_off")}
                arm_sens["SpectroHelmert"] = {"pooled_75": sh_p, "per_split_50": sh_s, "delta": sh_d}
                print(f"  -> {arm} SpectroHelmert delta={sh_d}", flush=True)
        sensitivity[arm] = arm_sens
    return {"per_split_sensitivity_all_arms": sensitivity, "rpa_baselines": rpa_results}


# ---------------------------------------------------------------------------
# Step 1E: True per-fold (8, 75) Stream 1 export (CUDA fp32 TF32=False) + CV+
# ---------------------------------------------------------------------------
def step1e_true_perfold_stream1_cvplus(df_iowa: pd.DataFrame, df_unm: pd.DataFrame, common_61: List[str]) -> Dict[str, Any]:
    import torch
    from papers.paper3_pd_eeg.partcoh_logfooof import predict_partcoh_logfooof, train_partcoh_logfooof

    dev_str = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[1E] Exporting TRUE per-fold (8, 75) Stream 1 P1 logits on {dev_str} (fp32, TF32=False, 40ep x 10 seeds)...", flush=True)
    y_i = df_iowa["label"].to_numpy(dtype=np.float32)
    y_i_int = df_iowa["label"].to_numpy(dtype=int)
    folds = df_iowa["fold"].to_numpy(dtype=int)
    uniq_f = sorted(np.unique(folds).tolist())
    ag_i = df_iowa["age"].to_numpy(dtype=np.float32)
    ag_u = df_unm["age"].to_numpy(dtype=np.float32)
    idx_on, y_on, idx_off, y_off = _extract_unm_indices(df_unm)

    fi = _load_pkl("v2_features_iowa_EO_P1.pkl")
    fuo = _load_pkl("v2_features_unm_EO_P1.pkl")
    fuc = _load_pkl("v2_features_unm_EC_P1.pkl")
    freqs = np.asarray(fi[0]["freqs"], dtype=np.float32)
    Xi = np.stack([d["log_psd_61"] for d in fi]).astype(np.float32)
    Xuo = np.stack([d["log_psd_61"] for d in fuo]).astype(np.float32)
    Xuc = np.stack([d["log_psd_61"] for d in fuc]).astype(np.float32)
    Pi = np.stack([d["parcor"] for d in fi]).astype(np.float32)
    Puo = np.stack([d["parcor"] for d in fuo]).astype(np.float32)
    Puc = np.stack([d["parcor"] for d in fuc]).astype(np.float32)

    npz_path = CKPT_DIR / "v9_p1_stream1_perfold_logits.npz"
    seeds = tuple(range(42, 52))
    t0 = time.time()
    if npz_path.exists():
        print(f"  -> Loading cached per-fold logits from {npz_path}", flush=True)
        arr = np.load(npz_path)
        oof_l = arr["oof_logit"]
        uo_fold_l = arr["unm_eo_fold_logit"]
        uc_fold_l = arr["unm_ec_fold_logit"]
    else:
        oof_l_seeds = np.zeros((len(seeds), len(y_i)), dtype=np.float64)
        uo_fold_l = np.zeros((len(uniq_f), len(fuo)), dtype=np.float64)
        uc_fold_l = np.zeros((len(uniq_f), len(fuc)), dtype=np.float64)
        for k, fid in enumerate(uniq_f):
            tr = np.where(folds != fid)[0]
            va = np.where(folds == fid)[0]
            uo_s, uc_s = [], []
            for si, sd in enumerate(seeds):
                fit = train_partcoh_logfooof(
                    Xi[tr], y_i[tr], freqs, log_psd_val=Xi[va], y_val=y_i[va],
                    ages_train=ag_i[tr], ages_val=ag_i[va],
                    parcor_train=Pi[tr], parcor_val=Pi[va],
                    ch_names=common_61, use_knee=False, use_parcor=True,
                    use_ap_off_centered=True, use_age_resid=True, use_osc_peaks=True,
                    epochs=40, seed=sd + int(fid) * 100, device=dev_str,
                )
                oof_l_seeds[si, va] = np.asarray(fit["val_logits"], dtype=np.float64)
                p_uo = predict_partcoh_logfooof(fit["model"], Xuo, ages=ag_u, parcor=Puo, age_mean=fit["age_mean"])
                p_uc = predict_partcoh_logfooof(fit["model"], Xuc, ages=ag_u, parcor=Puc, age_mean=fit["age_mean"])
                uo_s.append(np.asarray(p_uo["logits"], dtype=np.float64))
                uc_s.append(np.asarray(p_uc["logits"], dtype=np.float64))
            uo_fold_l[k] = np.mean(uo_s, axis=0)
            uc_fold_l[k] = np.mean(uc_s, axis=0)
            print(f"  -> Fold {fid}/7 done ({time.time() - t0:.1f}s)", flush=True)
        oof_l = np.mean(oof_l_seeds, axis=0)
        np.savez(npz_path, oof_logit=oof_l, unm_eo_fold_logit=uo_fold_l, unm_ec_fold_logit=uc_fold_l)

    # Parity check vs cached v2_nb04_pc_P1_fixed_agg.json
    ref = json.loads((CKPT_DIR / "v2_nb04_pc_P1_fixed_agg.json").read_text(encoding="utf-8"))
    ref_oof = np.asarray(ref["oof_logit"], float)
    ref_eo = np.asarray(ref["unm_eo_logit"], float)
    ref_ec = np.asarray(ref["unm_ec_logit"], float)
    new_eo = np.mean(uo_fold_l, axis=0)
    new_ec = np.mean(uc_fold_l, axis=0)
    parity = {
        "device": dev_str,
        "torch_version": torch.__version__,
        "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32) if torch.cuda.is_available() else False,
        "tf32_cudnn": bool(torch.backends.cudnn.allow_tf32) if torch.cuda.is_available() else False,
        "oof_auroc_ref": float(roc_auc_score(y_i_int, ref_oof)),
        "oof_auroc_new": float(roc_auc_score(y_i_int, oof_l)),
        "oof_corr": float(np.corrcoef(ref_oof, oof_l)[0, 1]),
        "eo_on_auroc_ref": float(roc_auc_score(y_on, ref_eo[idx_on])),
        "eo_on_auroc_new": float(roc_auc_score(y_on, new_eo[idx_on])),
        "eo_off_auroc_ref": float(roc_auc_score(y_off, ref_eo[idx_off])),
        "eo_off_auroc_new": float(roc_auc_score(y_off, new_eo[idx_off])),
        "eo_corr": float(np.corrcoef(ref_eo, new_eo)[0, 1]),
        "ec_on_auroc_ref": float(roc_auc_score(y_on, ref_ec[idx_on])),
        "ec_on_auroc_new": float(roc_auc_score(y_on, new_ec[idx_on])),
        "ec_off_auroc_ref": float(roc_auc_score(y_off, ref_ec[idx_off])),
        "ec_off_auroc_new": float(roc_auc_score(y_off, new_ec[idx_off])),
        "ec_corr": float(np.corrcoef(ref_ec, new_ec)[0, 1]),
    }
    print(f"  -> Parity: Iowa {parity['oof_auroc_ref']:.4f} vs {parity['oof_auroc_new']:.4f} (r={parity['oof_corr']:.5f}) | "
          f"EO r={parity['eo_corr']:.5f} | EC r={parity['ec_corr']:.5f}", flush=True)

    # Load EXACT cached true per-fold (8, 75) Stream 2 P1 Huber-BW logits & d_BW (identical to v7/v8 Table 5!)
    hb_p1 = json.loads((REPO_ROOT / "results" / "paper3_pd_eeg" / "v7" / "v7_hb_ablations_huber.json").read_text(encoding="utf-8"))["arms"]["P1"]["HB_BW_Huber"]
    hb_oof_l = np.asarray(hb_p1["oof_logit"], dtype=np.float64)
    hb_uo_f = np.asarray(hb_p1["unm_eo_fold_logits"], dtype=np.float64)
    hb_uc_f = np.asarray(hb_p1["unm_ec_fold_logits"], dtype=np.float64)
    dbw_i = np.asarray(hb_p1["d_bw_iowa"], dtype=np.float64)
    dbw_uo = np.asarray(hb_p1["d_bw_unm_eo"], dtype=np.float64)
    dbw_uc = np.asarray(hb_p1["d_bw_unm_ec"], dtype=np.float64)
    d_thr = float(np.quantile(dbw_i, 0.95))
    om_uo = dbw_uo > d_thr
    om_uc = dbw_uc > d_thr
    om_i = np.zeros(len(y_i_int), dtype=bool)
    for fid in uniq_f:
        tr, va = folds != fid, folds == fid
        om_i[va] = dbw_i[va] > float(np.quantile(dbw_i[tr], 0.95))

    # Fuse TRUE per-fold Stream 1 (8, 75) + TRUE per-fold Stream 2 (8, 75)
    t_uo_3d = np.stack([uo_fold_l, hb_uo_f], axis=2)
    t_uc_3d = np.stack([uc_fold_l, hb_uc_f], axis=2)
    fus = SpectroHelmertFusion(per_stream_temp=True, fusion_mode="equal_z", reg_strength=0.0).fit_nested_oof(
        {"partcoh": oof_l, "hb": hb_oof_l},
        y_i_int, folds,
        logits_dict_targets={"unm_eo": t_uo_3d, "unm_ec": t_uc_3d},
    )
    p_i = fus["oof_probs"]
    p_uo = fus["target_mean_probs"]["unm_eo"]
    p_uc = fus["target_mean_probs"]["unm_ec"]
    fp_uo = fus["target_fold_probs"]["unm_eo"]
    fp_uc = fus["target_fold_probs"]["unm_ec"]

    f2i = {int(f): k for k, f in enumerate(uniq_f)}
    fmap = [f2i[int(f)] for f in folds]

    cvplus_out: Dict[str, Any] = {}
    wins, ties, losses = 0, 0, 0
    for alpha in (0.10, 0.15, 0.20):
        ak = f"a{int(round(alpha * 100))}"
        cvplus_out[ak] = {}
        for tag, pt, yt, fpt, omt, excl in (
            ("iowa_oof", p_i, y_i_int, None, om_i, True),
            ("eo_on", p_uo[idx_on], y_on, fp_uo[:, idx_on][fmap], om_uo[idx_on], False),
            ("eo_off", p_uo[idx_off], y_off, fp_uo[:, idx_off][fmap], om_uo[idx_off], False),
            ("ec_on", p_uc[idx_on], y_on, fp_uc[:, idx_on][fmap], om_uc[idx_on], False),
            ("ec_off", p_uc[idx_off], y_off, fp_uc[:, idx_off][fmap], om_uc[idx_off], False),
        ):
            pin = pt if excl else fpt
            gate = cv_plus_conformal_sets(
                p_i, y_i_int, pin, alpha=alpha, outlier_mask=omt, mondrian=True,
                exclude_self=excl, cal_fold_ids=folds if excl else None, method=f"FPCSW_v9_{tag}_{ak}",
            )
            md = evaluate_dual_metrics(yt, pt, conformal_result=gate)
            sd = _conformal_set_diagnostics(yt, gate)
            ng = naive_confidence_selective_sets(pt, target_coverage=max(0.05, float(md["conformal_coverage"])))
            mn = evaluate_dual_metrics(yt, pt, conformal_result=ng)

            ps_mat = np.asarray(gate.prediction_sets, dtype=bool)
            yp_t = (pt >= 0.5).astype(int)
            margin_t = np.abs(pt - 0.5)
            is_sing = (np.sum(ps_mat, axis=1) == 1) & (~np.asarray(omt, dtype=bool))
            n_hat0 = int(np.sum(is_sing & (yp_t == 0)))
            n_hat1 = int(np.sum(is_sing & (yp_t == 1)))
            idx0 = np.where(yp_t == 0)[0]
            idx1 = np.where(yp_t == 1)[0]
            sel0 = idx0[np.argsort(-margin_t[idx0])[:n_hat0]] if n_hat0 > 0 and len(idx0) > 0 else np.array([], dtype=int)
            sel1 = idx1[np.argsort(-margin_t[idx1])[:n_hat1]] if n_hat1 > 0 and len(idx1) > 0 else np.array([], dtype=int)
            sel_cc = np.concatenate([sel0, sel1])
            cc_acc = float(accuracy_score(yt[sel_cc], yp_t[sel_cc])) if len(sel_cc) > 0 else float("nan")
            sel_acc = float(md["selective_conformal_accuracy"])
            if sel_acc > cc_acc + 1e-12:
                wins += 1
            elif abs(sel_acc - cc_acc) <= 1e-12:
                ties += 1
            else:
                losses += 1
            cvplus_out[ak][tag] = {
                "overall_acc": float(accuracy_score(yt, yp_t)),
                "bal_acc": float(balanced_accuracy_score(yt, yp_t)),
                "selective_acc": sel_acc,
                "coverage": float(md["conformal_coverage"]),
                "n_accepted": int(md["n_accepted"]),
                "n_total": int(len(yt)),
                "naive_matched_acc": float(mn["selective_conformal_accuracy"]),
                "cc_naive_acc": cc_acc,
                "cc_naive_cov": float(len(sel_cc) / len(yt)),
                **sd,
            }
            print(f"  -> a={alpha:.2f} {tag:8s}: ret={md['conformal_coverage']*100:4.1f}% emp={sd['empirical_set_coverage']*100:4.1f}% [{sd['empirical_cov_ci_lo']*100:.0f}-{sd['empirical_cov_ci_hi']*100:.0f}] "
                  f"HC/PD={sd['hc_set_coverage']*100:.0f}/{sd['pd_set_coverage']*100:.0f}% FP={sel_acc*100:4.1f}% Naive={mn['selective_conformal_accuracy']*100:4.1f}% CC={cc_acc*100:4.1f}% empty={sd['empty_rate']:.3f}", flush=True)

    return {
        "parity": parity,
        "fused_auroc": {
            "iowa": float(roc_auc_score(y_i_int, p_i)),
            "eo_on": float(roc_auc_score(y_on, p_uo[idx_on])),
            "eo_off": float(roc_auc_score(y_off, p_uo[idx_off])),
            "ec_on": float(roc_auc_score(y_on, p_uc[idx_on])),
            "ec_off": float(roc_auc_score(y_off, p_uc[idx_off])),
        },
        "cc_naive_tally": {"wins": wins, "ties": ties, "losses": losses},
        "fpcsw_true_perfold": cvplus_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only-steps", type=str, default="1a,1b,1c,1d,1e")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    steps = {s.strip().lower() for s in args.only_steps.split(",") if s.strip()}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_iowa, df_unm, common_61 = _load_manifests()

    def _run(step_id: str, out_name: str, fn: Any) -> None:
        if step_id not in steps:
            return
        p = OUT_DIR / out_name
        if p.exists() and not args.force:
            print(f"[SKIP] {out_name} exists (pass --force to recompute).", flush=True)
            return
        t0 = time.time()
        res = fn()
        res["_elapsed_s"] = round(time.time() - t0, 2)
        _jdump(res, p)
        print(f"[SAVED] {p} ({res['_elapsed_s']}s)\n", flush=True)

    _run("1a", "v9_table4_rankfix_controls.json", lambda: step1a_table4_rankfix_controls(common_61))
    _run("1b", "v9_stream1_ablations_and_tremor_impact.json", lambda: step1b_stream1_ablations_and_tremor(df_iowa, df_unm))
    _run("1c", "v9_matched_calibration_table3.json", lambda: step1c_matched_calibration_table3(df_iowa, df_unm))
    _run("1d", "v9_per_split_sensitivity_all_arms_and_rpa.json", lambda: step1d_per_split_all_arms_and_rpa(df_iowa, df_unm))
    _run("1e", "v9_true_perfold_stream1_cvplus.json", lambda: step1e_true_perfold_stream1_cvplus(df_iowa, df_unm, common_61))


if __name__ == "__main__":
    main()
