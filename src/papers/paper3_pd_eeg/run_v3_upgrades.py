"""Paper #3 v3 (SpectroHelmert + FP-CSW v3) Comprehensive Local Audit-Fix & Upgrade Engine.

Runs strictly against cached REAL data (`checkpoints/paper3_pd_eeg/v2_features_*.pkl`,
`v2_t2_19ch_*.pkl`, and `v2_nb03/v2_nb04` JSONs) with ZERO external test-set peeking:
1. Real 312-recording Helmert reference-swap proof (Iowa Pz<->CPz, UNM CPz<->Pz, AHEPA A1-A2).
2. Fixed `T3_40_TSA_AIRM` & `T3_40_DCT` baselines (no 11,346-D StandardScaler; full-rank Procrustes).
3. Fixed `Helmert-BuresEEG v3` (trimmed vs Huber barycenter, gamma/r ablations, separate Monge
   transport vs dispersion match, per-fold target logits, unsupervised d_BW OOD distances).
4. `SpectroHelmert v3` fusion comparison (per-stream temp scaling, `equal_z` 50/50, `shrunk_convex`,
   `entropy_weighted`, `nested_convex`) — strictly fit inside Iowa outer folds.
5. Fixed `FP-CSW v3` Conformal Gate (true (8, N_tgt) CV+, alpha in {0.10, 0.15, 0.20}, empirical
   set coverage w/ Clopper-Pearson CIs, HC/PD coverage, empty/singleton/ambig, class-cond. Naive).
6. Fixed Track 2 Open-Set Cross-Disorder (`ds004504`, N=88): per-fold scalar Mahalanobis OOD
   (zero unaligned PCA averaging!) + unsupervised domain-native (d_BW + DAR + PAF) OOD.
7. Complete statistical audits: paired 2,000-boot Holm-Bonferroni on Iowa & ALL 4 UNM conditions,
   Nemenyi CD ranks, MoCA-partialized AUROC, fixed Chaibub Neto (Sex 2 bins!), UNM tremor ROI
   (Contra/Ipsi M1, TP9/TP10, Occ, medians, signed PSI, leave-sub-036-out), full UNM clinical
   correlations, all-3-arm fairness w/ 95% CIs, and AnalyticDiffFOOOF HC age-slope check.
"""

from __future__ import annotations

import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit, logit
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fpcsw import configure_single_thread_blas
from fpcsw.layer2_conformal import cv_plus_conformal_sets, evaluate_dual_metrics, naive_confidence_selective_sets
from fpcsw.layer3_xai_audit import (
    chaibub_neto_permutation_audit,
    holm_bonferroni_adjust,
    paired_bootstrap_delta_auroc,
)
from papers.paper3_pd_eeg.baselines import TSAAIRMBaseline
from papers.paper3_pd_eeg.conformal_eval import (
    _clopper_pearson_ci,
    _conformal_set_diagnostics,
    _class_conditional_naive_selective_acc,
    _wilson_ci,
    compute_risk_coverage_curve,
    demographic_subgroup_audit,
    moca_stratified_iowa_audit,
    paired_on_off_wilcoxon_audit,
)
from papers.paper3_pd_eeg.helmert_bures_eeg import (
    HelmertBuresEEG,
    build_helmert_basis,
    fit_huber_tyler_spd_fp64,
    fit_naive_pre_helmert_tyler_audit,
    project_helmert_first,
)
from papers.paper3_pd_eeg.preprocessing_csd import compute_surrogate_corrected_attribution_fp64
from papers.paper3_pd_eeg.spectrohelmert import (
    SpectroHelmertFusion,
    compute_clinical_correlations,
    compute_paired_delong_and_holm,
)

CKPT_DIR = REPO_ROOT / "checkpoints" / "paper3_pd_eeg"
OUT_DIR = REPO_ROOT / "results" / "paper3_pd_eeg" / "v3"
OUT_DIR.mkdir(parents=True, exist_ok=True)
BANDS = ("broad", "theta", "alpha", "low_beta", "high_beta", "low_gamma")


def _safe_json_dump(obj: Any, path: Path) -> None:
    def _conv(x: Any) -> Any:
        if isinstance(x, (np.integer,)):
            return int(x)
        if isinstance(x, (np.floating,)):
            return None if not np.isfinite(x) else float(x)
        if isinstance(x, (np.bool_,)):
            return bool(x)
        if isinstance(x, np.ndarray):
            return [_conv(v) for v in x.tolist()]
        if isinstance(x, dict):
            return {str(k): _conv(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [_conv(v) for v in x]
        return x

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_conv(obj), indent=2), encoding="utf-8")


_PKL_CACHE: Dict[str, List[Dict[str, Any]]] = {}


def _load_pkl(name: str) -> List[Dict[str, Any]]:
    if name not in _PKL_CACHE:
        with open(CKPT_DIR / name, "rb") as f:
            _PKL_CACHE[name] = pickle.load(f)
    return _PKL_CACHE[name]


def _compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if np.any(m):
            ece += (np.sum(m) / len(y)) * abs(float(np.mean(p[m])) - float(np.mean(y[m])))
    return float(ece)


def _spec_at_sens(y_true: np.ndarray, probs: np.ndarray, target_sens: float = 0.80) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(y_true, probs)
    ok = np.where(tpr >= target_sens)[0]
    if len(ok) == 0:
        return 0.0
    return float(1.0 - np.min(fpr[ok]))


def _boot_auroc_ci(y_true: np.ndarray, probs: np.ndarray, n_boot: int = 2000, seed: int = 42) -> Tuple[float, float, float]:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probs, dtype=np.float64)
    pt = float(roc_auc_score(y, p))
    rng = np.random.default_rng(seed)
    vals = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(float(roc_auc_score(y[idx], p[idx])))
    lo, hi = np.percentile(vals, [2.5, 97.5]) if vals else (float("nan"), float("nan"))
    return pt, float(lo), float(hi)


def _full_metrics(y_true: np.ndarray, probs: np.ndarray, thr: float = 0.5, *, n_boot: int = 2000, seed: int = 42) -> Dict[str, Any]:
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    pred = (p >= thr).astype(int)
    auc, ci_lo, ci_hi = _boot_auroc_ci(y, p, n_boot=n_boot, seed=seed)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y)),
        "auroc": auc,
        "auroc_ci_lo": ci_lo,
        "auroc_ci_hi": ci_hi,
        "auprc": float(average_precision_score(y, p)),
        "overall_acc": float(accuracy_score(y, pred)),
        "bal_acc": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "sens": float(tp / max(1, tp + fn)),
        "spec": float(tn / max(1, tn + fp)),
        "spec_at_80sens": _spec_at_sens(y, p, 0.80),
        "ece": _compute_ece(y, p),
        "brier": float(brier_score_loss(y, p)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "thr": float(thr),
    }


def _collect_covs_and_er(feats: List[Dict[str, Any]], key: str = "band_covs") -> Tuple[Dict[str, List[np.ndarray]], np.ndarray]:
    covs = {b: [np.asarray(it[key][b], dtype=np.float64) for it in feats] for b in BANDS}
    er = np.stack([np.asarray(it["energy_ratios"], dtype=np.float64) for it in feats], axis=0)
    return covs, er


def _subset_covs(covs: Dict[str, List[np.ndarray]], idx: Sequence[int]) -> Dict[str, List[np.ndarray]]:
    return {b: [covs[b][i] for i in idx] for b in BANDS}


def _extract_unm_indices(df_unm: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ms = df_unm["med_state"].astype(str).str.upper().to_numpy()
    grp = df_unm["group"].astype(str).str.upper().to_numpy()
    is_hc = grp == "HC"
    idx_on = np.where((ms == "ON") | is_hc)[0]
    idx_off = np.where((ms == "OFF") | is_hc)[0]
    y_on = (grp[idx_on] == "PD").astype(int)
    y_off = (grp[idx_off] == "PD").astype(int)
    return idx_on, y_on, idx_off, y_off


def step1_real_helmert_swap_proof(common_61: List[str]) -> Dict[str, Any]:
    """Verify exact algebraic reference invariance across ALL 312 real recordings!"""
    print("[1/7] Running REAL 312-recording Helmert reference-swap proof...")
    Q61 = build_helmert_basis(len(common_61))
    Q19 = build_helmert_basis(19)
    pz_i = common_61.index("Pz")
    cpz_i = common_61.index("CPz")

    def _run_cohort(pkl_name: str, Q: np.ndarray, ref_from: int, ref_to: int, mode: str) -> Dict[str, Any]:
        items = _load_pkl(pkl_name)
        proj_errs, cov_errs, pre_cov_errs, tyler_nan = [], [], [], 0
        for it in items:
            ep = np.asarray(it["eeg_epochs_125hz"], dtype=np.float64)
            # Use central 2 epochs (up to 1000 samples) for exact fp64 check across all subjects
            x = ep[:2].transpose(1, 0, 2).reshape(ep.shape[1], -1)
            if mode == "common_mode":
                # Preserve full-rank 19-ch linked-mastoid A1-A2 montage (do NOT zero channel 0!)
                x1 = x.copy()
                rng = np.random.default_rng(42)
                offset = rng.normal(0.0, 5.0 * (np.std(x) + 1e-6), size=(1, x.shape[1]))
                x2 = x1 + offset
            else:
                x1 = x - x[ref_from : ref_from + 1]
                x2 = x1 - x1[ref_to : ref_to + 1]
            t1 = project_helmert_first(x1, Q)
            t2 = project_helmert_first(x2, Q)
            denom = max(float(np.linalg.norm(t1, ord="fro")), 1e-12)
            proj_errs.append(float(np.linalg.norm(t1 - t2, ord="fro") / denom))

            c1 = fit_huber_tyler_spd_fp64(t1, estimator="tyler_shrunk", shrinkage=0.05, max_samples=1000)
            c2 = fit_huber_tyler_spd_fp64(t2, estimator="tyler_shrunk", shrinkage=0.05, max_samples=1000)
            cov_errs.append(float(np.linalg.norm(c1 - c2, ord="fro") / max(np.linalg.norm(c1, ord="fro"), 1e-12)))

            # Naive pre-Helmert Huber covariance comparison (reference-dependent weights!)
            n1 = np.sqrt(np.sum(x1 * x1, axis=0))
            n2 = np.sqrt(np.sum(x2 * x2, axis=0))
            w1 = np.minimum(1.0, 1.5 * np.median(n1) / np.maximum(n1, 1e-12))
            w2 = np.minimum(1.0, 1.5 * np.median(n2) / np.maximum(n2, 1e-12))
            s1 = ((x1 * w1) @ (x1 * w1).T) / x1.shape[1]
            s2 = ((x2 * w2) @ (x2 * w2).T) / x2.shape[1]
            p1 = Q.T @ s1 @ Q
            p2 = Q.T @ s2 @ Q
            pre_cov_errs.append(float(np.linalg.norm(p1 - p2, ord="fro") / max(np.linalg.norm(p1, ord="fro"), 1e-12)))

            broken = fit_naive_pre_helmert_tyler_audit(x1, Q, eps_diag=0.0)
            if broken["tyler_singular_or_nan"]:
                tyler_nan += 1
        return {
            "n_recordings": len(items),
            "mode": mode,
            "proj_rel_frob_median": float(np.median(proj_errs)),
            "proj_rel_frob_max": float(np.max(proj_errs)),
            "post_helmert_cov_rel_frob_median": float(np.median(cov_errs)),
            "post_helmert_cov_rel_frob_max": float(np.max(cov_errs)),
            "pre_helmert_huber_rel_frob_median": float(np.median(pre_cov_errs)),
            "pre_helmert_huber_rel_frob_max": float(np.max(pre_cov_errs)),
            "pre_helmert_tyler_nan_count": int(tyler_nan),
        }

    res = {
        "iowa_pz_to_cpz": _run_cohort("v2_features_iowa_EO_P1.pkl", Q61, pz_i, cpz_i, "swap"),
        "unm_eo_cpz_to_pz": _run_cohort("v2_features_unm_EO_P1.pkl", Q61, cpz_i, pz_i, "swap"),
        "ahepa_a1a2_common_mode": _run_cohort("v2_t2_19ch_ahepa_EC_P1.pkl", Q19, 0, 1, "common_mode"),
    }
    res["total_recordings"] = sum(v["n_recordings"] for v in res.values())
    print("  -> Iowa med cov err:", f"{res['iowa_pz_to_cpz']['post_helmert_cov_rel_frob_median']:.2e}",
          "vs pre-Helmert:", f"{res['iowa_pz_to_cpz']['pre_helmert_huber_rel_frob_median']:.3f}",
          f"(NaN: {res['iowa_pz_to_cpz']['pre_helmert_tyler_nan_count']}/149)")
    print("  -> UNM  med cov err:", f"{res['unm_eo_cpz_to_pz']['post_helmert_cov_rel_frob_median']:.2e}",
          "vs pre-Helmert:", f"{res['unm_eo_cpz_to_pz']['pre_helmert_huber_rel_frob_median']:.3f}")
    print("  -> AHEPA A1-A2 err :", f"{res['ahepa_a1a2_common_mode']['post_helmert_cov_rel_frob_median']:.2e}",
          "vs pre-Helmert:", f"{res['ahepa_a1a2_common_mode']['pre_helmert_huber_rel_frob_median']:.3f}")
    return res


def step2_fixed_t3_40_baselines(df_iowa: pd.DataFrame, df_unm: pd.DataFrame) -> Dict[str, Any]:
    """Re-run FIXED T3_40_TSA_AIRM & T3_40_DCT (full-rank Procrustes, no entrywise scaler)."""
    print("[2/7] Re-running FIXED T3_40_TSA_AIRM & T3_40_DCT across P1/P2/P3...", flush=True)
    y_i = df_iowa["label"].to_numpy(dtype=int)
    folds = df_iowa["fold"].to_numpy(dtype=int)
    uniq_f = sorted(np.unique(folds).tolist())
    idx_on, y_on, idx_off, y_off = _extract_unm_indices(df_unm)
    out: Dict[str, Any] = {}

    for arm in ("P1", "P2", "P3"):
        fi = _load_pkl(f"v2_features_iowa_EO_{arm}.pkl")
        fuo = _load_pkl(f"v2_features_unm_EO_{arm}.pkl")
        fuc = _load_pkl(f"v2_features_unm_EC_{arm}.pkl")
        ci, _ = _collect_covs_and_er(fi, key="oas_bands")
        cuo, _ = _collect_covs_and_er(fuo, key="oas_bands")
        cuc, _ = _collect_covs_and_er(fuc, key="oas_bands")
        out[arm] = {}
        for mode, label in (("tsa_pca", "T3_40_TSA_AIRM"), ("dct", "T3_40_DCT")):
            oof = np.zeros(len(y_i), dtype=np.float64)
            puo_f, puc_f = [], []
            for fid in uniq_f:
                tr = np.where(folds != fid)[0]
                va = np.where(folds == fid)[0]
                m = TSAAIRMBaseline(align_mode=mode, pca_dim=24).fit(_subset_covs(ci, tr), y_i[tr])
                oof[va] = m.predict_proba(_subset_covs(ci, va), align=False)
                puo_f.append(m.predict_proba(cuo, align=True))
                puc_f.append(m.predict_proba(cuc, align=True))
            puo = np.mean(puo_f, axis=0)
            puc = np.mean(puc_f, axis=0)
            res = {
                "oof": oof,
                "unm_eo": puo,
                "unm_ec": puc,
                "metrics": {
                    "iowa": _full_metrics(y_i, oof, n_boot=1000),
                    "eo_on": _full_metrics(y_on, puo[idx_on], n_boot=1000),
                    "eo_off": _full_metrics(y_off, puo[idx_off], n_boot=1000),
                    "ec_on": _full_metrics(y_on, puc[idx_on], n_boot=1000),
                    "ec_off": _full_metrics(y_off, puc[idx_off], n_boot=1000),
                },
            }
            out[arm][label] = res
            mm = res["metrics"]
            print(f"  {arm} {label:15s}: Iowa={mm['iowa']['auroc']:.3f} (Bal={mm['iowa']['bal_acc']:.3f}) | "
                  f"EO-ON={mm['eo_on']['auroc']:.3f} EO-OFF={mm['eo_off']['auroc']:.3f} | "
                  f"EC-ON={mm['ec_on']['auroc']:.3f} EC-OFF={mm['ec_off']['auroc']:.3f}", flush=True)
    return out


def _run_hb_cv(
    ci: Dict[str, List[np.ndarray]],
    er_i: np.ndarray,
    y_i: np.ndarray,
    folds: np.ndarray,
    cuo: Dict[str, List[np.ndarray]],
    er_uo: np.ndarray,
    cuc: Dict[str, List[np.ndarray]],
    er_uc: np.ndarray,
    sids_unm: Sequence[str],
    **hb_kwargs: Any,
) -> Dict[str, Any]:
    uniq_f = sorted(np.unique(folds).tolist())
    oof_z = np.zeros(len(y_i), dtype=np.float64)
    oof_p = np.zeros(len(y_i), dtype=np.float64)
    zuo_f, zuc_f, puo_f, puc_f = [], [], [], []
    d_bw_i = np.zeros(len(y_i), dtype=np.float64)
    d_bw_uo_f, d_bw_uc_f = [], []
    for fid in uniq_f:
        tr = np.where(folds != fid)[0]
        va = np.where(folds == fid)[0]
        m = HelmertBuresEEG(**hb_kwargs).fit(_subset_covs(ci, tr), y_i[tr], energy_ratios=er_i[tr])
        oof_z[va] = m.predict_logits(_subset_covs(ci, va), energy_ratios=er_i[va], adapt_zero_label=False)
        oof_p[va] = m.predict_proba(_subset_covs(ci, va), energy_ratios=er_i[va], adapt_zero_label=False)
        d_bw_i[va] = m.compute_bw_ood_distances(_subset_covs(ci, va))
        adapt = bool(hb_kwargs.get("use_bw_transport", True) or hb_kwargs.get("dispersion_match", False))
        zuo_f.append(m.predict_logits(cuo, energy_ratios=er_uo, adapt_zero_label=adapt, subject_ids=sids_unm))
        zuc_f.append(m.predict_logits(cuc, energy_ratios=er_uc, adapt_zero_label=adapt, subject_ids=sids_unm))
        puo_f.append(expit(zuo_f[-1]))
        puc_f.append(expit(zuc_f[-1]))
        d_bw_uo_f.append(m.compute_bw_ood_distances(cuo))
        d_bw_uc_f.append(m.compute_bw_ood_distances(cuc))
    return {
        "oof_logit": oof_z,
        "oof_prob": oof_p,
        "unm_eo_fold_logits": np.stack(zuo_f, axis=0),
        "unm_ec_fold_logits": np.stack(zuc_f, axis=0),
        "unm_eo_logit": np.mean(zuo_f, axis=0),
        "unm_ec_logit": np.mean(zuc_f, axis=0),
        "unm_eo_prob": np.mean(puo_f, axis=0),
        "unm_ec_prob": np.mean(puc_f, axis=0),
        "d_bw_iowa": d_bw_i,
        "d_bw_unm_eo": np.mean(d_bw_uo_f, axis=0),
        "d_bw_unm_ec": np.mean(d_bw_uc_f, axis=0),
    }


def _fast_hb_ablation_cv(
    ci: Dict[str, List[np.ndarray]],
    er_i: np.ndarray,
    y_i: np.ndarray,
    folds: np.ndarray,
    cuo: Dict[str, List[np.ndarray]],
    er_uo: np.ndarray,
    cuc: Dict[str, List[np.ndarray]],
    er_uc: np.ndarray,
    sids_unm: Sequence[str],
    m_full_cache: Dict[Tuple[int, str], Tuple[np.ndarray, np.ndarray]],
    **hb_kwargs: Any,
) -> Dict[str, Any]:
    """Run HelmertBuresEEG CV reusing cached exact source-fold `M_full` eigendecompositions (identical math, 10x faster!)."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression, LogisticRegressionCV

    uniq_f = sorted(np.unique(folds).tolist())
    oof_p = np.zeros(len(y_i), dtype=np.float64)
    puo_f, puc_f = [], []
    for fid in uniq_f:
        tr = np.where(folds != fid)[0]
        va = np.where(folds == fid)[0]
        m = HelmertBuresEEG(**hb_kwargs)
        for b in m.bands:
            if (fid, b) not in m_full_cache:
                mats_full = [0.5 * (np.asarray(ci[b][i], dtype=np.float64) + np.asarray(ci[b][i], dtype=np.float64).T) for i in tr]
                M_full = m._trimmed_barycenter(mats_full, use_airm=False)
                from papers.paper3_pd_eeg.helmert_bures_eeg import spd_eigh_fp64
                _, evecs = spd_eigh_fp64(M_full, eps=1e-9)
                m_full_cache[(fid, b)] = (M_full, evecs)
            M_full, evecs = m_full_cache[(fid, b)]
            d = M_full.shape[0]
            r = d if m.subspace_rank is None else min(int(m.subspace_rank), d)
            U = evecs[:, -r:]
            m.proj_u_[b] = U
            mats_r = m._project_subspace([ci[b][i] for i in tr], U)
            m.src_barycenters_[b] = m._trimmed_barycenter(mats_r, use_airm=(m.metric == "airm"))
        X = m._featurize(_subset_covs(ci, tr), energy_ratios=er_i[tr], adapt_zero_label=False, fit_scales=True)
        k_lat = max(2, min(int(m.latent_dim), X.shape[0] - 2, X.shape[1]))
        m.latent_pca_ = PCA(n_components=k_lat, svd_solver="full").fit(X)
        m.clf_ = LogisticRegressionCV(
            Cs=list(m.c_grid), cv=5, scoring="roc_auc",
            class_weight="balanced", max_iter=2000, solver="lbfgs",
        ).fit(X, y_i[tr])
        oof_p[va] = m.predict_proba(_subset_covs(ci, va), energy_ratios=er_i[va], adapt_zero_label=False)
        adapt = bool(hb_kwargs.get("use_bw_transport", True) or hb_kwargs.get("dispersion_match", False))
        puo_f.append(m.predict_proba(cuo, energy_ratios=er_uo, adapt_zero_label=adapt, subject_ids=sids_unm))
        puc_f.append(m.predict_proba(cuc, energy_ratios=er_uc, adapt_zero_label=adapt, subject_ids=sids_unm))
    return {"oof_prob": oof_p, "unm_eo_prob": np.mean(puo_f, axis=0), "unm_ec_prob": np.mean(puc_f, axis=0)}


def step3_hb_v3_and_ablations(df_iowa: pd.DataFrame, df_unm: pd.DataFrame) -> Dict[str, Any]:
    """Run Helmert-BuresEEG v3 across P1/P2/P3 + Huber, gamma, rank & transport ablations."""
    print("[3/7] Running Helmert-BuresEEG v3 (cached M_full, Huber/gamma/r ablations)...", flush=True)
    y_i = df_iowa["label"].to_numpy(dtype=int)
    folds = df_iowa["fold"].to_numpy(dtype=int)
    sids_unm = df_unm["subject_id"].astype(str).tolist()
    idx_on, y_on, idx_off, y_off = _extract_unm_indices(df_unm)
    out: Dict[str, Any] = {"arms": {}, "ablations_P1": {}}

    for arm in ("P1", "P2", "P3"):
        fi = _load_pkl(f"v2_features_iowa_EO_{arm}.pkl")
        fuo = _load_pkl(f"v2_features_unm_EO_{arm}.pkl")
        fuc = _load_pkl(f"v2_features_unm_EC_{arm}.pkl")
        ci, er_i = _collect_covs_and_er(fi)
        cuo, er_uo = _collect_covs_and_er(fuo)
        cuc, er_uc = _collect_covs_and_er(fuc)
        out["arms"][arm] = {}
        # Cache exact trimmed 60x60 M_full per (fold, band) inside this arm!
        m_full_cache: Dict[Tuple[int, str], Tuple[np.ndarray, np.ndarray]] = {}
        for mname, metric, bmode in (
            ("HB_BW_Trimmed", "bw", "trimmed"),
            ("HB_BW_Huber", "bw", "huber"),
            ("HB_AIRM_Trimmed", "airm", "trimmed"),
            ("HB_Dual_Trimmed", "dual", "trimmed"),
            ("HB_Dual_Huber", "dual", "huber"),
        ):
            r = _run_hb_cv(
                ci, er_i, y_i, folds, cuo, er_uo, cuc, er_uc, sids_unm,
                metric=metric, subspace_rank=20, barycenter_mode=bmode,
                use_bw_transport=True, dispersion_match=True, transport_gamma=0.70,
            )
            r["metrics"] = {
                "iowa": _full_metrics(y_i, r["oof_prob"], n_boot=1000),
                "eo_on": _full_metrics(y_on, r["unm_eo_prob"][idx_on], n_boot=1000),
                "eo_off": _full_metrics(y_off, r["unm_eo_prob"][idx_off], n_boot=1000),
                "ec_on": _full_metrics(y_on, r["unm_ec_prob"][idx_on], n_boot=1000),
                "ec_off": _full_metrics(y_off, r["unm_ec_prob"][idx_off], n_boot=1000),
            }
            out["arms"][arm][mname] = r
            mm = r["metrics"]
            print(f"  {arm} {mname:16s}: Iowa={mm['iowa']['auroc']:.3f} | EO-ON={mm['eo_on']['auroc']:.3f} "
                  f"EO-OFF={mm['eo_off']['auroc']:.3f} | EC-ON={mm['ec_on']['auroc']:.3f} EC-OFF={mm['ec_off']['auroc']:.3f}", flush=True)

        if arm == "P1":
            configs = [
                ("NoTrans_NoDisp", dict(metric="bw", barycenter_mode="huber", subspace_rank=20, use_bw_transport=False, dispersion_match=False, transport_gamma=0.0)),
                ("NoTrans_WithDisp", dict(metric="bw", barycenter_mode="huber", subspace_rank=20, use_bw_transport=False, dispersion_match=True, transport_gamma=0.0)),
                ("Gamma_0.0", dict(metric="bw", barycenter_mode="huber", subspace_rank=20, use_bw_transport=True, dispersion_match=True, transport_gamma=0.0)),
                ("Gamma_0.3", dict(metric="bw", barycenter_mode="huber", subspace_rank=20, use_bw_transport=True, dispersion_match=True, transport_gamma=0.3)),
                ("Gamma_0.5", dict(metric="bw", barycenter_mode="huber", subspace_rank=20, use_bw_transport=True, dispersion_match=True, transport_gamma=0.5)),
                ("Gamma_0.7", dict(metric="bw", barycenter_mode="huber", subspace_rank=20, use_bw_transport=True, dispersion_match=True, transport_gamma=0.7)),
                ("Gamma_1.0", dict(metric="bw", barycenter_mode="huber", subspace_rank=20, use_bw_transport=True, dispersion_match=True, transport_gamma=1.0)),
                ("Rank_8", dict(metric="bw", barycenter_mode="huber", subspace_rank=8, use_bw_transport=True, dispersion_match=True, transport_gamma=0.7)),
                ("Rank_12", dict(metric="bw", barycenter_mode="huber", subspace_rank=12, use_bw_transport=True, dispersion_match=True, transport_gamma=0.7)),
                ("Rank_16", dict(metric="bw", barycenter_mode="huber", subspace_rank=16, use_bw_transport=True, dispersion_match=True, transport_gamma=0.7)),
                ("Rank_30", dict(metric="bw", barycenter_mode="huber", subspace_rank=30, use_bw_transport=True, dispersion_match=True, transport_gamma=0.7)),
                ("No_EnergyRatios", dict(metric="bw", barycenter_mode="huber", subspace_rank=20, use_energy_ratios=False, use_bw_transport=True, dispersion_match=True, transport_gamma=0.7)),
                ("No_Trim_NoHuber", dict(metric="bw", subspace_rank=20, use_trimmed_barycenter=False, barycenter_mode="trimmed", use_bw_transport=True, dispersion_match=True, transport_gamma=0.7)),
            ]
            ref = out["arms"]["P1"]["HB_BW_Huber"]
            for cname, kw in configs:
                if cname == "Gamma_0.7":
                    rr = {"oof_prob": ref["oof_prob"], "unm_eo_prob": ref["unm_eo_prob"], "unm_ec_prob": ref["unm_ec_prob"]}
                else:
                    use_cache = {} if cname == "No_Trim_NoHuber" else m_full_cache
                    rr = _fast_hb_ablation_cv(ci, er_i, y_i, folds, cuo, er_uo, cuc, er_uc, sids_unm, use_cache, **kw)
                mm = {
                    "iowa": float(roc_auc_score(y_i, rr["oof_prob"])),
                    "eo_on": float(roc_auc_score(y_on, rr["unm_eo_prob"][idx_on])),
                    "eo_off": float(roc_auc_score(y_off, rr["unm_eo_prob"][idx_off])),
                    "ec_on": float(roc_auc_score(y_on, rr["unm_ec_prob"][idx_on])),
                    "ec_off": float(roc_auc_score(y_off, rr["unm_ec_prob"][idx_off])),
                }
                p_eo_on = paired_bootstrap_delta_auroc(y_on, ref["unm_eo_prob"][idx_on], rr["unm_eo_prob"][idx_on], n_resamples=1000, seed=42)["p_two_sided"]
                p_eo_off = paired_bootstrap_delta_auroc(y_off, ref["unm_eo_prob"][idx_off], rr["unm_eo_prob"][idx_off], n_resamples=1000, seed=42)["p_two_sided"]
                out["ablations_P1"][cname] = {"auroc": mm, "p_vs_bw_eo_on": float(p_eo_on), "p_vs_bw_eo_off": float(p_eo_off)}
                print(f"    [ABL] {cname:16s}: Iowa={mm['iowa']:.3f} EO-ON={mm['eo_on']:.3f} EO-OFF={mm['eo_off']:.3f} EC-OFF={mm['ec_off']:.3f}", flush=True)
    return out


def step4_spectrohelmert_v3_and_fpcsw_v3(
    df_iowa: pd.DataFrame,
    df_unm: pd.DataFrame,
    hb_res: Dict[str, Any],
) -> Dict[str, Any]:
    """Compare leak-free v3 fusion modes + true per-fold (8, N_tgt) FP-CSW v3 Conformal Gate."""
    print("[4/7] Running SpectroHelmert v3 fusion comparison & FP-CSW v3 Conformal Gate...")
    y_i = df_iowa["label"].to_numpy(dtype=int)
    folds = df_iowa["fold"].to_numpy(dtype=int)
    idx_on, y_on, idx_off, y_off = _extract_unm_indices(df_unm)
    out: Dict[str, Any] = {}

    for arm in ("P1", "P2", "P3"):
        pc = json.loads((CKPT_DIR / f"v2_nb04_pc_{arm}_fixed_agg.json").read_text())
        hb = hb_res["arms"][arm]["HB_BW_Huber"]
        hb_t = hb_res["arms"][arm]["HB_BW_Trimmed"]
        hb_d = hb_res["arms"][arm]["HB_Dual_Huber"]

        z_pc_i = np.asarray(pc["oof_logit"], dtype=np.float64)
        z_pc_uo = np.asarray(pc["unm_eo_logit"], dtype=np.float64)
        z_pc_uc = np.asarray(pc["unm_ec_logit"], dtype=np.float64)

        # Note: PartCoh cached JSON stores ensemble-mean logits; broadcast along fold axis while
        # HB carries TRUE per-fold (8, N_tgt) logits into CV+!
        z_pc_uo_f = np.repeat(z_pc_uo[None, :], 8, axis=0)
        z_pc_uc_f = np.repeat(z_pc_uc[None, :], 8, axis=0)

        arm_out: Dict[str, Any] = {"fusion_modes": {}, "fpcsw_v3": {}}
        t_uo_3d = np.stack([z_pc_uo_f, hb["unm_eo_fold_logits"]], axis=2)  # (8, N, 2)
        t_uc_3d = np.stack([z_pc_uc_f, hb["unm_ec_fold_logits"]], axis=2)
        t_uo_3d_t = np.stack([z_pc_uo_f, hb_t["unm_eo_fold_logits"]], axis=2)
        t_uc_3d_t = np.stack([z_pc_uc_f, hb_t["unm_ec_fold_logits"]], axis=2)

        for fname, fmode, pst, reg, hb_u, t3_uo, t3_uc in (
            ("v2_nested_uncal", "nested_convex", False, 0.03, hb_t, t_uo_3d_t, t_uc_3d_t),
            ("v3_temp_nested", "nested_convex", True, 0.15, hb, t_uo_3d, t_uc_3d),
            ("v3_equal_z_50_50", "equal_z", True, 0.0, hb, t_uo_3d, t_uc_3d),
            ("v3_shrunk_convex", "shrunk_convex", True, 0.50, hb, t_uo_3d, t_uc_3d),
            ("v3_entropy_wt", "entropy_weighted", True, 0.0, hb, t_uo_3d, t_uc_3d),
            ("v3_equal_z_bw_trim", "equal_z", True, 0.0, hb_t, t_uo_3d_t, t_uc_3d_t),
            ("v3_equal_z_dual", "equal_z", True, 0.0, hb_d, np.stack([z_pc_uo_f, hb_d["unm_eo_fold_logits"]], axis=2), np.stack([z_pc_uc_f, hb_d["unm_ec_fold_logits"]], axis=2)),
        ):
            fus = SpectroHelmertFusion(per_stream_temp=pst, fusion_mode=fmode, reg_strength=reg).fit_nested_oof(
                {"partcoh": z_pc_i, "hb": hb_u["oof_logit"]},
                y_i, folds,
                logits_dict_targets={"unm_eo": t3_uo, "unm_ec": t3_uc},
            )
            p_i = fus["oof_probs"]
            p_uo = fus["target_mean_probs"]["unm_eo"]
            p_uc = fus["target_mean_probs"]["unm_ec"]
            fp_uo = fus["target_fold_probs"]["unm_eo"]
            fp_uc = fus["target_fold_probs"]["unm_ec"]
            mm = {
                "iowa": _full_metrics(y_i, p_i, n_boot=2000),
                "eo_on": _full_metrics(y_on, p_uo[idx_on], n_boot=2000),
                "eo_off": _full_metrics(y_off, p_uo[idx_off], n_boot=2000),
                "ec_on": _full_metrics(y_on, p_uc[idx_on], n_boot=2000),
                "ec_off": _full_metrics(y_off, p_uc[idx_off], n_boot=2000),
            }
            arm_out["fusion_modes"][fname] = {
                "weights": fus["mean_weights"],
                "mean_temp": fus["mean_temp"],
                "mean_stream_temps": fus["mean_stream_temps"],
                "oof_probs": p_i,
                "unm_eo_probs": p_uo,
                "unm_ec_probs": p_uc,
                "unm_eo_fold_probs": fp_uo,
                "unm_ec_fold_probs": fp_uc,
                "oof_fold_std_eo": float(np.mean(np.std(fp_uo, axis=0))),
                "metrics": mm,
            }
            print(f"  {arm} {fname:20s}: Iowa={mm['iowa']['auroc']:.3f} (ECE={mm['iowa']['ece']:.3f}) | "
                  f"EO-ON={mm['eo_on']['auroc']:.3f} EO-OFF={mm['eo_off']['auroc']:.3f} | "
                  f"EC-ON={mm['ec_on']['auroc']:.3f} EC-OFF={mm['ec_off']['auroc']:.3f} | fstd={arm_out['fusion_modes'][fname]['oof_fold_std_eo']:.3f}")

        # Run FP-CSW v3 across alpha in {0.10, 0.15, 0.20} on v3_equal_z_50_50 (zero fusion-weight overfitting!)
        prim = arm_out["fusion_modes"]["v3_equal_z_50_50"]
        p_i = prim["oof_probs"]
        p_uo, fp_uo = prim["unm_eo_probs"], prim["unm_eo_fold_probs"]
        p_uc, fp_uc = prim["unm_ec_probs"], prim["unm_ec_fold_probs"]
        # Unsupervised domain-native d_BW OOD mask (threshold calibrated strictly on Iowa!)
        dbw_i_arr = np.asarray(hb["d_bw_iowa"], dtype=np.float64)
        dbw_uo_arr = np.asarray(hb["d_bw_unm_eo"], dtype=np.float64)
        dbw_uc_arr = np.asarray(hb["d_bw_unm_ec"], dtype=np.float64)
        d_thr = float(np.quantile(dbw_i_arr, 0.95))
        om_uo = dbw_uo_arr > d_thr
        om_uc = dbw_uc_arr > d_thr
        # Fold-out-of-fold Iowa d_BW q95 mask (no in-sample quantile!)
        om_i = np.zeros(len(y_i), dtype=bool)
        for fid in np.unique(folds):
            tr_m = folds != fid
            va_m = folds == fid
            om_i[va_m] = dbw_i_arr[va_m] > float(np.quantile(dbw_i_arr[tr_m], 0.95))

        def _expand(fp: np.ndarray) -> np.ndarray:
            uniq = np.sort(np.unique(folds))
            f2i = {int(f): k for k, f in enumerate(uniq)}
            return fp[[f2i[int(f)] for f in folds]]

        for alpha in (0.10, 0.15, 0.20):
            ak = f"a{int(round(alpha*100))}"
            arm_out["fpcsw_v3"][ak] = {}
            for tag, pt, yt, fpt, omt, excl in (
                ("iowa_oof", p_i, y_i, None, om_i, True),
                ("eo_on", p_uo[idx_on], y_on, _expand(fp_uo[:, idx_on]), om_uo[idx_on], False),
                ("eo_off", p_uo[idx_off], y_off, _expand(fp_uo[:, idx_off]), om_uo[idx_off], False),
                ("ec_on", p_uc[idx_on], y_on, _expand(fp_uc[:, idx_on]), om_uc[idx_on], False),
                ("ec_off", p_uc[idx_off], y_off, _expand(fp_uc[:, idx_off]), om_uc[idx_off], False),
            ):
                pin = pt if excl else fpt
                gate = cv_plus_conformal_sets(
                    p_i, y_i, pin, alpha=alpha, outlier_mask=omt, mondrian=True,
                    exclude_self=excl, cal_fold_ids=folds if excl else None, method=f"FPCSW_v3_{tag}_{ak}",
                )
                md = evaluate_dual_metrics(yt, pt, conformal_result=gate)
                sd = _conformal_set_diagnostics(yt, gate)
                ng = naive_confidence_selective_sets(pt, target_coverage=max(0.05, float(md["conformal_coverage"])))
                mn = evaluate_dual_metrics(yt, pt, conformal_result=ng)
                # Strictly target-label-free, exact-coverage-matched predicted-class CC-Naive
                # (matches FP-CSW's retained singleton counts by PREDICTED class y_hat, never yt!)
                ps_mat = np.asarray(gate.prediction_sets, dtype=bool) if (hasattr(gate, "prediction_sets") and gate.prediction_sets is not None) else None
                yp_t = (pt >= 0.5).astype(int)
                margin_t = np.abs(pt - 0.5)
                if ps_mat is not None:
                    is_sing = (np.sum(ps_mat, axis=1) == 1) & (~np.asarray(omt, dtype=bool))
                    n_hat0 = int(np.sum(is_sing & (yp_t == 0)))
                    n_hat1 = int(np.sum(is_sing & (yp_t == 1)))
                else:
                    n_tot_sel = int(md["n_accepted"])
                    n_hat0 = n_tot_sel // 2
                    n_hat1 = n_tot_sel - n_hat0
                idx0 = np.where(yp_t == 0)[0]
                idx1 = np.where(yp_t == 1)[0]
                sel0 = idx0[np.argsort(-margin_t[idx0])[:n_hat0]] if n_hat0 > 0 and len(idx0) > 0 else np.array([], dtype=int)
                sel1 = idx1[np.argsort(-margin_t[idx1])[:n_hat1]] if n_hat1 > 0 and len(idx1) > 0 else np.array([], dtype=int)
                sel_cc = np.concatenate([sel0, sel1])
                cc_acc = float(accuracy_score(yt[sel_cc], yp_t[sel_cc])) if len(sel_cc) > 0 else float("nan")
                cc_cov = float(len(sel_cc) / len(yt)) if len(yt) > 0 else 0.0
                ccn = {"cc_naive_selective_acc": cc_acc, "cc_naive_coverage": cc_cov}
                n_acc = int(md["n_accepted"])
                k_ok = int(round(float(md["selective_conformal_accuracy"]) * n_acc)) if (n_acc > 0 and np.isfinite(md["selective_conformal_accuracy"])) else 0
                sel_lo, sel_hi = _clopper_pearson_ci(k_ok, n_acc)
                arm_out["fpcsw_v3"][ak][tag] = {
                    "overall_acc": float(accuracy_score(yt, (pt >= 0.5).astype(int))),
                    "bal_acc": float(balanced_accuracy_score(yt, (pt >= 0.5).astype(int))),
                    "selective_acc": float(md["selective_conformal_accuracy"]),
                    "selective_acc_ci_lo": sel_lo,
                    "selective_acc_ci_hi": sel_hi,
                    "selective_bal_acc": float(md["selective_balanced_accuracy"]),
                    "coverage": float(md["conformal_coverage"]),
                    "n_accepted": n_acc,
                    "n_total": int(len(yt)),
                    "outlier_rate": float(np.mean(omt)),
                    "naive_matched_acc": float(mn["selective_conformal_accuracy"]),
                    "cc_naive_acc": float(ccn["cc_naive_selective_acc"]),
                    "cc_naive_cov": float(ccn["cc_naive_coverage"]),
                    **sd,
                }
        # Risk-Coverage AURC
        arm_out["rc_eo_on"] = compute_risk_coverage_curve(p_i, y_i, folds, p_uo[idx_on], y_on, fold_probs_tgt=fp_uo[:, idx_on], outlier_mask=om_uo[idx_on])
        arm_out["rc_eo_off"] = compute_risk_coverage_curve(p_i, y_i, folds, p_uo[idx_off], y_off, fold_probs_tgt=fp_uo[:, idx_off], outlier_mask=om_uo[idx_off])
        out[arm] = arm_out
    return out


def step5_track2_fixed_ood_ahepa(df_iowa: pd.DataFrame, df_unm: pd.DataFrame, df_ahepa: pd.DataFrame) -> Dict[str, Any]:
    """Fixed Track 2 19-ch (`ds004504` AD/FTD/CN): per-fold scalar Mahalanobis + unsupervised d_BW/DAR/PAF OOD!"""
    print("[5/7] Running FIXED Track 2 (19-ch Iowa -> UNM -> AHEPA ds004504) with aligned OOD...")
    y_i = df_iowa["label"].to_numpy(dtype=int)
    folds = df_iowa["fold"].to_numpy(dtype=int)
    uniq_f = sorted(np.unique(folds).tolist())
    sids_unm = df_unm["subject_id"].astype(str).tolist()
    idx_on, y_on, idx_off, y_off = _extract_unm_indices(df_unm)
    grps_ah = df_ahepa["group"].astype(str).str.upper().to_numpy()
    mmse_ah = pd.to_numeric(df_ahepa["mmse"], errors="coerce").to_numpy(dtype=np.float64)

    fi = _load_pkl("v2_t2_19ch_iowa_EO_P1.pkl")
    fuo = _load_pkl("v2_t2_19ch_unm_EO_P1.pkl")
    fuc = _load_pkl("v2_t2_19ch_unm_EC_P1.pkl")
    fah = _load_pkl("v2_t2_19ch_ahepa_EC_P1.pkl")
    ci, er_i = _collect_covs_and_er(fi)
    cuo, er_uo = _collect_covs_and_er(fuo)
    cuc, er_uc = _collect_covs_and_er(fuc)
    cah, er_ah = _collect_covs_and_er(fah)

    def _spectral_ood_feats(items: List[Dict[str, Any]]) -> np.ndarray:
        """Unsupervised domain-native spectral slowing features: Delta/Alpha ratio (DAR), Theta/Alpha (TAR), PAF."""
        rows = []
        for it in items:
            freqs = np.asarray(it["freqs"], dtype=np.float64)
            psd = np.power(10.0, np.asarray(it["log_psd_61"], dtype=np.float64))
            m_psd = np.mean(psd, axis=0)
            p_d = float(np.mean(m_psd[(freqs >= 2.0) & (freqs < 4.0)]))
            p_t = float(np.mean(m_psd[(freqs >= 4.0) & (freqs < 8.0)]))
            p_a = float(np.mean(m_psd[(freqs >= 8.0) & (freqs < 13.0)])) + 1e-24
            m_a = (freqs >= 6.0) & (freqs <= 13.0)
            paf = float(freqs[m_a][int(np.argmax(m_psd[m_a]))])
            rows.append([np.log(max(p_d, 1e-24) / p_a), np.log(max(p_t, 1e-24) / p_a), paf])
        return np.asarray(rows, dtype=np.float64)

    sp_i = _spectral_ood_feats(fi)
    sp_uo = _spectral_ood_feats(fuo)
    sp_uc = _spectral_ood_feats(fuc)
    sp_ah = _spectral_ood_feats(fah)

    # Fit 19-ch HB v3 per fold + compute PER-FOLD SCALAR Mahalanobis distance (ZERO PCA averaging!)
    oof_p = np.zeros(len(y_i), dtype=np.float64)
    d_maha_i = np.zeros(len(y_i), dtype=np.float64)
    d_bw_i = np.zeros(len(y_i), dtype=np.float64)
    p_uo_f, p_uc_f, p_ah_f = [], [], []
    dm_uo_f, dm_uc_f, dm_ah_f = [], [], []
    dbw_uo_f, dbw_uc_f, dbw_ah_f = [], [], []
    thrs_f = []

    for fid in uniq_f:
        tr = np.where(folds != fid)[0]
        va = np.where(folds == fid)[0]
        m = HelmertBuresEEG(subspace_rank=14, metric="bw", barycenter_mode="huber", use_bw_transport=True).fit(
            _subset_covs(ci, tr), y_i[tr], energy_ratios=er_i[tr]
        )
        oof_p[va] = m.predict_proba(_subset_covs(ci, va), energy_ratios=er_i[va], adapt_zero_label=False)
        p_uo_f.append(m.predict_proba(cuo, energy_ratios=er_uo, adapt_zero_label=True, subject_ids=sids_unm))
        p_uc_f.append(m.predict_proba(cuc, energy_ratios=er_uc, adapt_zero_label=True, subject_ids=sids_unm))
        # AHEPA evaluated WITHOUT target label adaptation (true open-set unknown cohort!)
        p_ah_f.append(m.predict_proba(cah, energy_ratios=er_ah, adapt_zero_label=False))

        # Per-fold SCALAR Mahalanobis distance inside THIS fold's aligned PCA space
        etr = m.extract_latent_embedding(_subset_covs(ci, tr), energy_ratios=er_i[tr], adapt_zero_label=False)
        eva = m.extract_latent_embedding(_subset_covs(ci, va), energy_ratios=er_i[va], adapt_zero_label=False)
        euo = m.extract_latent_embedding(cuo, energy_ratios=er_uo, adapt_zero_label=True, subject_ids=sids_unm)
        euc = m.extract_latent_embedding(cuc, energy_ratios=er_uc, adapt_zero_label=True, subject_ids=sids_unm)
        eah = m.extract_latent_embedding(cah, energy_ratios=er_ah, adapt_zero_label=False)

        mu = etr.mean(axis=0, keepdims=True)
        sd = etr.std(axis=0, keepdims=True) + 1e-6
        Ztr = (etr - mu) / sd
        def _min_maha(Z: np.ndarray) -> np.ndarray:
            dmin = np.full(len(Z), np.inf, dtype=np.float64)
            for cls in (0, 1):
                Zc = Ztr[y_i[tr] == cls]
                mc = Zc.mean(axis=0)
                inv_c = np.linalg.pinv(np.cov(Zc, rowvar=False) + 0.1 * np.eye(Zc.shape[1]))
                diff = Z - mc[None, :]
                dc = np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", diff, inv_c, diff), 0.0))
                dmin = np.minimum(dmin, dc)
            return dmin

        d_maha_i[va] = _min_maha((eva - mu) / sd)
        dm_uo_f.append(_min_maha((euo - mu) / sd))
        dm_uc_f.append(_min_maha((euc - mu) / sd))
        dm_ah_f.append(_min_maha((eah - mu) / sd))
        thrs_f.append(float(np.quantile(_min_maha(Ztr), 0.95)))

        d_bw_i[va] = m.compute_bw_ood_distances(_subset_covs(ci, va))
        dbw_uo_f.append(m.compute_bw_ood_distances(cuo))
        dbw_uc_f.append(m.compute_bw_ood_distances(cuc))
        dbw_ah_f.append(m.compute_bw_ood_distances(cah))

    p_uo, p_uc, p_ah = np.mean(p_uo_f, axis=0), np.mean(p_uc_f, axis=0), np.mean(p_ah_f, axis=0)
    dm_uo, dm_uc, dm_ah = np.mean(dm_uo_f, axis=0), np.mean(dm_uc_f, axis=0), np.mean(dm_ah_f, axis=0)
    dbw_uo, dbw_uc, dbw_ah = np.mean(dbw_uo_f, axis=0), np.mean(dbw_uc_f, axis=0), np.mean(dbw_ah_f, axis=0)

    # Subject-level Leave-One-Subject-Out EC-matched spectral OOD (zero duplicate ON/OFF pseudoreplication!)
    # Use 1 session per subject: 25 PD-ON + 25 HC (N=50 unique subjects)
    unique_ec_idx = np.where((df_unm["med_state"].astype(str).str.upper() == "ON") | (df_unm["group"].astype(str).str.upper() == "HC"))[0]
    sp_uc_u = sp_uc[unique_ec_idx]
    d_sp_uc = np.zeros(len(unique_ec_idx), dtype=np.float64)
    for k_i in range(len(unique_ec_idx)):
        tr_m = np.ones(len(unique_ec_idx), dtype=bool); tr_m[k_i] = False
        mu_l = sp_uc_u[tr_m].mean(axis=0, keepdims=True)
        sd_l = sp_uc_u[tr_m].std(axis=0, keepdims=True) + 1e-6
        cov_l_inv = np.linalg.pinv(np.cov((sp_uc_u[tr_m] - mu_l) / sd_l, rowvar=False) + 0.1 * np.eye(3))
        diff_l = (sp_uc_u[k_i : k_i + 1] - mu_l) / sd_l
        d_sp_uc[k_i] = float(np.sqrt(max(0.0, float((diff_l @ cov_l_inv @ diff_l.T).item()))))
    mu_s = sp_uc_u.mean(axis=0, keepdims=True)
    sd_s = sp_uc_u.std(axis=0, keepdims=True) + 1e-6
    cov_s_inv = np.linalg.pinv(np.cov((sp_uc_u - mu_s) / sd_s, rowvar=False) + 0.1 * np.eye(3))
    def _spec_d(S: np.ndarray) -> np.ndarray:
        D = (S - mu_s) / sd_s
        return np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", D, cov_s_inv, D), 0.0))

    # Properly Iowa-EO-fit spectral DAR/TAR/PAF OOD (8-fold OOF on Iowa EO, ZERO UNM EC leakage!)
    d_sp_i_oof = np.zeros(len(sp_i), dtype=np.float64)
    d_sp_ah_from_i_f = []
    for fid in uniq_f:
        tr_i = folds != fid
        va_i = folds == fid
        mu_i = sp_i[tr_i].mean(axis=0, keepdims=True)
        sd_i = sp_i[tr_i].std(axis=0, keepdims=True) + 1e-6
        cov_i_inv = np.linalg.pinv(np.cov((sp_i[tr_i] - mu_i) / sd_i, rowvar=False) + 0.1 * np.eye(3))
        dv_i = (sp_i[va_i] - mu_i) / sd_i
        d_sp_i_oof[va_i] = np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", dv_i, cov_i_inv, dv_i), 0.0))
        da_i = (sp_ah - mu_i) / sd_i
        d_sp_ah_from_i_f.append(np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", da_i, cov_i_inv, da_i), 0.0)))
    mu_i_all = sp_i.mean(axis=0, keepdims=True)
    sd_i_all = sp_i.std(axis=0, keepdims=True) + 1e-6
    cov_i_all_inv = np.linalg.pinv(np.cov((sp_i - mu_i_all) / sd_i_all, rowvar=False) + 0.1 * np.eye(3))
    da_i_all = (sp_ah - mu_i_all) / sd_i_all
    d_sp_ah_from_i = np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", da_i_all, cov_i_all_inv, da_i_all), 0.0))

    def _ood_summary(d_id: np.ndarray, d_ah: np.ndarray, thr: float, d_unm: Optional[np.ndarray] = None) -> Dict[str, Any]:
        m_dem = np.isin(grps_ah, ["AD", "FTD"])
        y_ood = np.concatenate([np.zeros(len(d_id), dtype=int), np.ones(int(np.sum(m_dem)), dtype=int)])
        auc = float(roc_auc_score(y_ood, np.concatenate([d_id, d_ah[m_dem]])))
        y_all = np.concatenate([np.zeros(len(d_id), dtype=int), np.ones(len(d_ah), dtype=int)])
        auc_all = float(roc_auc_score(y_all, np.concatenate([d_id, d_ah])))
        out_g = {}
        for g in ("CN", "AD", "FTD"):
            gm = grps_ah == g
            k = int(np.sum(d_ah[gm] > thr))
            n = int(np.sum(gm))
            lo, hi = _wilson_ci(k, n)
            out_g[g] = {"ood_n": k, "n": n, "ood_rate": float(k / max(1, n)), "ci_lo": lo, "ci_hi": hi, "mean_score": float(np.mean(d_ah[gm]))}
        res = {"thr_p95_id": float(thr), "auroc_id_vs_ad_ftd": auc, "auroc_id_vs_all_ahepa": auc_all, "id_mean_score": float(np.mean(d_id)), "groups": out_g}
        if d_unm is not None:
            res["unm_ood_rate"] = float(np.mean(d_unm > thr))
        return res

    # Calibrate Mahalanobis threshold on Iowa OOF p95 (strictly out-of-fold!)
    thr_dm = float(np.quantile(d_maha_i, 0.95))
    thr_dbw = float(np.quantile(d_bw_i, 0.95))
    thr_sp = float(np.quantile(d_sp_uc, 0.95))

    # Group FP(PD) stats on AHEPA at tau=0.5
    cn_fp = int(np.sum(p_ah[grps_ah == "CN"] >= 0.5))
    cn_n = int(np.sum(grps_ah == "CN"))
    fp_groups = {}
    for g in ("CN", "AD", "FTD"):
        gm = grps_ah == g
        k = int(np.sum(p_ah[gm] >= 0.5))
        n = int(np.sum(gm))
        lo, hi = _wilson_ci(k, n)
        pf = float(stats.fisher_exact([[k, n - k], [cn_fp, cn_n - cn_fp]])[1]) if (g != "CN" and cn_n > 0) else 1.0
        fp_groups[g] = {"n": n, "fp_pd_n": k, "fp_pd_rate": float(k / max(1, n)), "ci_lo": lo, "ci_hi": hi, "mean_p_pd": float(np.mean(p_ah[gm])), "fisher_vs_cn_p": pf}
    ok_mm = np.isfinite(mmse_ah)
    rho_mm, p_mm = stats.spearmanr(p_ah[ok_mm], mmse_ah[ok_mm])

    d_sp_ah = _spec_d(sp_ah)
    res = {
        "iowa_19ch_auroc": float(roc_auc_score(y_i, oof_p)),
        "unm_19ch_eo_on_auroc": float(roc_auc_score(y_on, p_uo[idx_on])),
        "unm_19ch_eo_off_auroc": float(roc_auc_score(y_off, p_uo[idx_off])),
        "unm_19ch_ec_on_auroc": float(roc_auc_score(y_on, p_uc[idx_on])),
        "unm_19ch_ec_off_auroc": float(roc_auc_score(y_off, p_uc[idx_off])),
        "ahepa_fp_groups_tau05": fp_groups,
        "ahepa_spearman_prob_vs_mmse_rho": float(rho_mm),
        "ahepa_spearman_prob_vs_mmse_p": float(p_mm),
        "ood_per_fold_scalar_maha_eo_to_ahepa": _ood_summary(d_maha_i, dm_ah, thr_dm, dm_uo),
        "ood_unsupervised_dbw_eo_to_ahepa": _ood_summary(d_bw_i, dbw_ah, thr_dbw, dbw_uo),
        "ood_unsupervised_spectral_ec_to_ahepa": _ood_summary(d_sp_uc, d_sp_ah, thr_sp),
        "ood_unsupervised_spectral_iowa_to_ahepa": _ood_summary(d_sp_i_oof, d_sp_ah_from_i, float(np.quantile(d_sp_i_oof, 0.95))),
    }
    print("  -> 19-ch AUROC: Iowa=%.3f | EO-ON=%.3f EO-OFF=%.3f | EC-ON=%.3f EC-OFF=%.3f" % (
        res["iowa_19ch_auroc"], res["unm_19ch_eo_on_auroc"], res["unm_19ch_eo_off_auroc"],
        res["unm_19ch_ec_on_auroc"], res["unm_19ch_ec_off_auroc"],
    ))
    print("  -> FIXED Per-Fold Scalar Maha OOD AUC (ID vs AD/FTD):", f"{res['ood_per_fold_scalar_maha_eo_to_ahepa']['auroc_id_vs_ad_ftd']:.3f}",
          "| d_BW OOD AUC:", f"{res['ood_unsupervised_dbw_eo_to_ahepa']['auroc_id_vs_ad_ftd']:.3f}",
          "| EC-matched Spectral OOD AUC:", f"{res['ood_unsupervised_spectral_ec_to_ahepa']['auroc_id_vs_ad_ftd']:.3f}")
    return res


def step6_holm_nemenyi_moca_clinical_fairness_and_tremor(
    df_iowa: pd.DataFrame,
    df_unm: pd.DataFrame,
    t3_40_fixed: Dict[str, Any],
    hb_res: Dict[str, Any],
    sh_res: Dict[str, Any],
    common_61: List[str],
) -> Dict[str, Any]:
    """Run ALL missing/fixed statistical, clinical, confounder, tremor & fairness audits."""
    print("[6/7] Running Holm-Bonferroni (Iowa+UNM), Nemenyi CD, MoCA-partialized, Chaibub Neto, Tremor ROI, Clinical & Fairness audits...")
    y_i = df_iowa["label"].to_numpy(dtype=int)
    idx_on, y_on, idx_off, y_off = _extract_unm_indices(df_unm)
    moca_i = pd.to_numeric(df_iowa["moca"], errors="coerce").to_numpy(dtype=np.float64)
    updrs_i = pd.to_numeric(df_iowa["updrs"], errors="coerce").to_numpy(dtype=np.float64)
    age_i = pd.to_numeric(df_iowa["age"], errors="coerce").to_numpy(dtype=np.float64)
    sex_i = (df_iowa["sex"].astype(str).str.upper().str[0] == "M").astype(float).to_numpy()

    baseline_files = [
        ("AgeSex_Floor", "AgeSex_Floor"),
        ("FOOOF_LogReg", "FOOOF_LogReg"),
        ("HistGBT_Biophys", "HistGBT_Biophys"),
        ("RBF_SVM_Biophys", "RBF_SVM_Biophys"),
        ("T3_13_JNE2026_6Bio", "T3_13_JNE2026_6Bio"),
        ("T3_14_Fz_Conn", "T3_14_Fz_Conn"),
        ("T3_30_LEAPD", "T3_30_LEAPD"),
        ("T3_31_MorletOAS_PCA", "T3_31_MorletOAS_PCA"),
        ("EEGNet_fp32", "EEGNet_fp32"),
        ("ShallowConvNet_fp32", "ShallowConvNet_fp32"),
        ("FBCNet_fp32", "FBCNet_fp32"),
    ]

    all_models_auroc: Dict[str, Dict[str, float]] = {}  # model -> {cell: auroc}
    holm_tables: Dict[str, Any] = {}
    fairness_all: Dict[str, Any] = {}
    chaibub_v3: Dict[str, Any] = {}
    moca_partial: Dict[str, Any] = {}

    df_s1_v2 = pd.read_csv(REPO_ROOT / "results" / "paper3_pd_eeg" / "tables" / "tableS1_complete_p1p2p3_benchmark.csv")

    for arm in ("P1", "P2", "P3"):
        probs_map: Dict[str, Dict[str, np.ndarray]] = {}
        for key, disp in baseline_files:
            fp_b = CKPT_DIR / f"v2_nb03_{arm}_{key}.json"
            if fp_b.exists():
                d = json.loads(fp_b.read_text())
                probs_map[disp] = {"iowa": np.asarray(d["oof"], dtype=np.float64), "unm_eo": np.asarray(d["unm_eo"], dtype=np.float64), "unm_ec": np.asarray(d["unm_ec"], dtype=np.float64)}
            elif key == "AgeSex_Floor" and (CKPT_DIR / "v2_nb03_P1_AgeSex_Floor.json").exists():
                d = json.loads((CKPT_DIR / "v2_nb03_P1_AgeSex_Floor.json").read_text())
                probs_map[disp] = {"iowa": np.asarray(d["oof"], dtype=np.float64), "unm_eo": np.asarray(d["unm_eo"], dtype=np.float64), "unm_ec": np.asarray(d["unm_ec"], dtype=np.float64)}
            else:
                # Populate Nemenyi AUROC matrix from verified v2 Table S1 CSV
                rm = df_s1_v2[(df_s1_v2["Arm"] == arm) & (df_s1_v2["Model"] == key)]
                if len(rm) > 0:
                    rr = rm.iloc[0]
                    all_models_auroc.setdefault(disp, {})
                    all_models_auroc[disp][f"{arm}_Iowa"] = float(rr["Iowa_AUC"])
                    all_models_auroc[disp][f"{arm}_EO_ON"] = float(rr["EO_ON"])
                    all_models_auroc[disp][f"{arm}_EO_OFF"] = float(rr["EO_OFF"])
                    all_models_auroc[disp][f"{arm}_EC_ON"] = float(rr["EC_ON"])
                    all_models_auroc[disp][f"{arm}_EC_OFF"] = float(rr["EC_OFF"])
        # Use FIXED T3_40!
        for k40 in ("T3_40_TSA_AIRM", "T3_40_DCT"):
            d40 = t3_40_fixed[arm][k40]
            probs_map[k40] = {
                "iowa": np.asarray(d40["oof"], dtype=np.float64),
                "unm_eo": np.asarray(d40["unm_eo"], dtype=np.float64),
                "unm_ec": np.asarray(d40["unm_ec"], dtype=np.float64),
            }
        # Add PartCoh, HB_BW_Huber, HB_AIRM_Trimmed, and SpectroHelmert v3!
        pc = json.loads((CKPT_DIR / f"v2_nb04_pc_{arm}_fixed_agg.json").read_text())
        probs_map["PartCoh_LogFOOOF"] = {"iowa": np.asarray(pc["oof"], dtype=np.float64), "unm_eo": np.asarray(pc["unm_eo"], dtype=np.float64), "unm_ec": np.asarray(pc["unm_ec"], dtype=np.float64)}
        hb_h = hb_res["arms"][arm]["HB_BW_Huber"]
        probs_map["Helmert_BW_v3"] = {
            "iowa": np.asarray(hb_h["oof_prob"], dtype=np.float64),
            "unm_eo": np.asarray(hb_h["unm_eo_prob"], dtype=np.float64),
            "unm_ec": np.asarray(hb_h["unm_ec_prob"], dtype=np.float64),
        }
        hb_a = hb_res["arms"][arm]["HB_AIRM_Trimmed"]
        probs_map["Helmert_AIRM_v3"] = {
            "iowa": np.asarray(hb_a["oof_prob"], dtype=np.float64),
            "unm_eo": np.asarray(hb_a["unm_eo_prob"], dtype=np.float64),
            "unm_ec": np.asarray(hb_a["unm_ec_prob"], dtype=np.float64),
        }
        sh = sh_res[arm]["fusion_modes"]["v3_equal_z_50_50"]
        probs_map["SpectroHelmert_v3"] = {
            "iowa": np.asarray(sh["oof_probs"], dtype=np.float64),
            "unm_eo": np.asarray(sh["unm_eo_probs"], dtype=np.float64),
            "unm_ec": np.asarray(sh["unm_ec_probs"], dtype=np.float64),
        }

        # Populate Nemenyi matrix (all 15 cells: 3 arms x 5 splits!)
        for mname, pm in probs_map.items():
            all_models_auroc.setdefault(mname, {})
            all_models_auroc[mname][f"{arm}_Iowa"] = float(roc_auc_score(y_i, pm["iowa"]))
            all_models_auroc[mname][f"{arm}_EO_ON"] = float(roc_auc_score(y_on, pm["unm_eo"][idx_on]))
            all_models_auroc[mname][f"{arm}_EO_OFF"] = float(roc_auc_score(y_off, pm["unm_eo"][idx_off]))
            all_models_auroc[mname][f"{arm}_EC_ON"] = float(roc_auc_score(y_on, pm["unm_ec"][idx_on]))
            all_models_auroc[mname][f"{arm}_EC_OFF"] = float(roc_auc_score(y_off, pm["unm_ec"][idx_off]))

        # Holm-Bonferroni on Iowa AND all 4 UNM conditions (deduplicate identical T3_40_DCT if equal on Iowa)
        holm_tables[arm] = {}
        for cell, yt, getter in (
            ("iowa", y_i, lambda d: d["iowa"]),
            ("eo_on", y_on, lambda d: d["unm_eo"][idx_on]),
            ("eo_off", y_off, lambda d: d["unm_eo"][idx_off]),
            ("ec_on", y_on, lambda d: d["unm_ec"][idx_on]),
            ("ec_off", y_off, lambda d: d["unm_ec"][idx_off]),
        ):
            ref_p = getter(probs_map["SpectroHelmert_v3"])
            comp = {}
            for k, pm in probs_map.items():
                if k == "SpectroHelmert_v3":
                    continue
                if cell == "iowa" and k == "T3_40_DCT" and np.allclose(getter(pm), getter(probs_map["T3_40_TSA_AIRM"])):
                    continue
                comp[k] = getter(pm)
            df_h = compute_paired_delong_and_holm(yt, ref_p, comp, n_resamples=2000, seed=42)
            holm_tables[arm][cell] = df_h.to_dict(orient="records")

        # All-3-arm fairness with 95% bootstrap CIs
        sh_oof_arr = np.asarray(sh["oof_probs"], dtype=np.float64)
        df_f = demographic_subgroup_audit(y_i, sh_oof_arr, age_i, df_iowa["sex"].tolist(), age_cut=70.0)
        ci_rows = []
        for _, rw in df_f.iterrows():
            lb = rw["Subgroup"]
            if lb == "Age < 70y":
                mk = np.isfinite(age_i) & (age_i < 70.0)
            elif lb == "Age >= 70y":
                mk = np.isfinite(age_i) & (age_i >= 70.0)
            elif lb == "Female":
                mk = sex_i == 0.0
            else:
                mk = sex_i == 1.0
            _, lo, hi = _boot_auroc_ci(y_i[mk], sh_oof_arr[mk], n_boot=1000, seed=42)
            ci_rows.append({**rw.to_dict(), "AUROC_CI_lo": lo, "AUROC_CI_hi": hi})
        fairness_all[arm] = ci_rows

        # Fixed Chaibub Neto audit (Sex 2 bins, Age 10 bins, MoCA 8 bins; drop degenerate UPDRS sentinel -1.0!)
        chaibub_v3[arm] = {
            "Age": chaibub_neto_permutation_audit(y_i, sh_oof_arr, age_i, n_permutations=1000, n_bins=10, seed=42),
            "Sex": chaibub_neto_permutation_audit(y_i, sh_oof_arr, sex_i, n_permutations=1000, n_bins=2, seed=42),
            "MoCA": chaibub_neto_permutation_audit(y_i, sh_oof_arr, moca_i, n_permutations=1000, n_bins=10, seed=42),
        }

        # MoCA-partialized PD-vs-HC AUROC on Iowa (OLS residualize logit on MoCA strictly inside each fold!)
        folds = df_iowa["fold"].to_numpy(dtype=int)
        z_sh = logit(np.clip(sh_oof_arr, 1e-5, 1.0 - 1e-5))
        z_res = np.zeros_like(z_sh)
        for fid in sorted(np.unique(folds).tolist()):
            tr = (folds != fid) & np.isfinite(moca_i)
            va = folds == fid
            slope, intercept = np.polyfit(moca_i[tr], z_sh[tr], 1)
            z_res[va] = z_sh[va] - (slope * np.where(np.isfinite(moca_i[va]), moca_i[va], np.nanmean(moca_i[tr])) + intercept)
        ok_m = np.isfinite(moca_i)
        auc_res, rlo, rhi = _boot_auroc_ci(y_i[ok_m], z_res[ok_m], n_boot=2000, seed=42)
        moca_partial[arm] = {
            "raw_auroc": float(roc_auc_score(y_i[ok_m], z_sh[ok_m])),
            "moca_residualized_auroc": auc_res,
            "moca_resid_ci_lo": rlo,
            "moca_resid_ci_hi": rhi,
            "moca_only_auroc": float(roc_auc_score(y_i[ok_m], -moca_i[ok_m])),
            **moca_stratified_iowa_audit(y_i, sh_oof_arr, moca_i),
        }

    # Nemenyi Critical Difference (CD) across 12 EXTERNAL UNM cells (+ 3 Iowa cells reported separately)
    df_auroc = pd.DataFrame(all_models_auroc).T  # rows=models, cols=cells
    ext_cols = [c for c in df_auroc.columns if "Iowa" not in c]
    rank_df_ext = df_auroc[ext_cols].rank(axis=0, ascending=False)
    avg_ranks_ext = rank_df_ext.mean(axis=1).sort_values()
    k_models = len(avg_ranks_ext)
    n_cells = len(ext_cols)
    # Exact studentized range q_{0.05} approximation for k=17 models (standard Demsar 2006)
    q_alpha_lut = {14: 3.354, 15: 3.391, 16: 3.426, 17: 3.458, 18: 3.489, 19: 3.517, 20: 3.544}
    q_a = q_alpha_lut.get(k_models, 3.458)
    cd_ext = float(q_a * np.sqrt(k_models * (k_models + 1) / (6.0 * n_cells)))
    # Friedman test
    fried_stat, fried_p = stats.friedmanchisquare(*[df_auroc[ext_cols].loc[m].to_numpy() for m in df_auroc.index])

    # UNM Tremor ROI + Outlier + Signed PSI + Raw->ZL->WF p-values (from cached P1 surrogate_attr)
    fuo_p1 = _load_pkl("v2_features_unm_EO_P1.pkl")
    pc_p1 = json.loads((CKPT_DIR / "v2_nb04_pc_P1_fixed_agg.json").read_text())
    sh_p1 = sh_res["P1"]["fusion_modes"]["v3_equal_z_50_50"]
    ups = [c.upper() for c in common_61]
    tp_idx = [i for i, u in enumerate(ups) if u in {"TP9", "TP10"}]
    occ_idx = [i for i, u in enumerate(ups) if u in {"O1", "O2", "OZ", "POZ", "PO3", "PO4"}]

    trem_rows = []
    for i, it in enumerate(fuo_p1):
        sa = it["surrogate_attr"]
        rw = df_unm.iloc[i]
        side = str(rw.get("accel_hand_side", "L")).strip().upper()[:1]
        c_names = {"C3", "CP3", "FC3", "C1", "CP1"} if side == "R" else {"C4", "CP4", "FC4", "C2", "CP2"}
        i_names = {"C4", "CP4", "FC4", "C2", "CP2"} if side == "R" else {"C3", "CP3", "FC3", "C1", "CP1"}
        c_idx = [j for j, u in enumerate(ups) if u in c_names]
        ip_idx = [j for j, u in enumerate(ups) if u in i_names]
        exc_wf = np.asarray(sa["per_channel_excess_full"], dtype=np.float64)
        exc_zl = np.asarray(sa["per_channel_excess_zerolag"], dtype=np.float64)
        psi_ch = np.asarray(sa["per_channel_psi"], dtype=np.float64)
        trem_rows.append({
            "subject_id": str(rw["subject_id"]),
            "bids_sub": str(rw["bids_sub"]),
            "med_state": str(rw["med_state"]),
            "group": str(rw["group"]),
            "tremor_stratum": str(rw["tremor_stratum"]),
            "accel_snr_4_8_db": float(rw["accel_snr_4_8_db"]),
            "contra_m1_excess_wf": float(np.mean(exc_wf[c_idx])),
            "contra_m1_excess_wf_med": float(np.median(exc_wf[c_idx])),
            "contra_m1_excess_zl": float(np.mean(exc_zl[c_idx])),
            "contra_m1_psi_signed": float(np.mean(psi_ch[c_idx])),
            "ipsi_m1_excess_wf": float(np.mean(exc_wf[ip_idx])),
            "ipsi_m1_excess_wf_med": float(np.median(exc_wf[ip_idx])),
            "tp9_tp10_excess_wf": float(np.mean(exc_wf[tp_idx])) if tp_idx else float("nan"),
            "occ_excess_wf": float(np.mean(exc_wf[occ_idx])),
            "occ_excess_wf_med": float(np.median(exc_wf[occ_idx])),
            "delta_excess_full": float(sa["delta_excess_full"]),
            "delta_excess_zl": float(sa["delta_excess_zerolag"]),
        })
    df_trem = pd.DataFrame(trem_rows)
    trem_summary = {}
    # Exclude ONLY the 3 specific outlier sessions (bids_sub, med_state), retaining sub-022 OFF & sub-012 ON!
    OUTLIER_SES = {("sub-022", "ON"), ("sub-012", "OFF"), ("sub-036", "HC")}
    for st in ("HC", "PD_NonTremulous", "PD_RestTremor+"):
        sub = df_trem[df_trem["tremor_stratum"] == st]
        keep_m = ~np.array([(str(b), str(m).upper()) in OUTLIER_SES for b, m in zip(sub["bids_sub"], sub["med_state"])], dtype=bool)
        sub_no_out = sub[keep_m]
        trem_summary[st] = {
            "n": int(len(sub)),
            "contra_m1_mean": float(sub["contra_m1_excess_wf"].mean()),
            "contra_m1_median": float(sub["contra_m1_excess_wf"].median()),
            "contra_m1_zl_mean": float(sub["contra_m1_excess_zl"].mean()),
            "contra_m1_psi_signed_mean": float(sub["contra_m1_psi_signed"].mean()),
            "ipsi_m1_mean": float(sub["ipsi_m1_excess_wf"].mean()),
            "ipsi_m1_median": float(sub["ipsi_m1_excess_wf"].median()),
            "tp9_tp10_mean": float(sub["tp9_tp10_excess_wf"].mean()),
            "occ_mean": float(sub["occ_excess_wf"].mean()),
            "occ_median": float(sub["occ_excess_wf"].median()),
            "excl_outliers_n": int(len(sub_no_out)),
            "excl_outliers_contra_m1_mean": float(sub_no_out["contra_m1_excess_wf"].mean()) if len(sub_no_out) else float("nan"),
            "excl_outliers_ipsi_m1_mean": float(sub_no_out["ipsi_m1_excess_wf"].mean()) if len(sub_no_out) else float("nan"),
        }

    # Partialization Raw -> ZL -> WF paired bootstrap p-values (incl. leave-sub-036-out!)
    p_raw = np.asarray(pc_p1["unm_eo"], dtype=np.float64)
    p_zl = np.asarray(pc_p1["unm_eo_zl"], dtype=np.float64)
    p_wf = np.asarray(pc_p1["unm_eo_wf"], dtype=np.float64)
    part_stats = {}
    for lbl, idxs, yt in (("EO_ON", idx_on, y_on), ("EO_OFF", idx_off, y_off)):
        sub36 = np.array([df_unm.iloc[k]["bids_sub"] != "sub-036" for k in idxs], dtype=bool)
        part_stats[lbl] = {
            "raw_auroc": float(roc_auc_score(yt, p_raw[idxs])),
            "zl_auroc": float(roc_auc_score(yt, p_zl[idxs])),
            "wf_auroc": float(roc_auc_score(yt, p_wf[idxs])),
            "raw_vs_zl_p": float(paired_bootstrap_delta_auroc(yt, p_zl[idxs], p_raw[idxs], n_resamples=2000, seed=42)["p_two_sided"]),
            "raw_vs_wf_p": float(paired_bootstrap_delta_auroc(yt, p_wf[idxs], p_raw[idxs], n_resamples=2000, seed=42)["p_two_sided"]),
            "no_sub036_raw": float(roc_auc_score(yt[sub36], p_raw[idxs][sub36])),
            "no_sub036_zl": float(roc_auc_score(yt[sub36], p_zl[idxs][sub36])),
            "no_sub036_wf": float(roc_auc_score(yt[sub36], p_wf[idxs][sub36])),
        }

    # Full UNM clinical correlations (including previously omitted null correlations!)
    p_sh_eo = sh_p1["unm_eo_probs"]
    pd_on_mask = (df_unm["group"].str.upper() == "PD") & (df_unm["med_state"].str.upper() == "ON")
    pd_off_mask = (df_unm["group"].str.upper() == "PD") & (df_unm["med_state"].str.upper() == "OFF")
    clin_iowa = compute_clinical_correlations(sh_p1["oof_probs"], df_iowa, ["moca", "updrs", "age"], mask=(df_iowa["label"] == 1).to_numpy(), n_boot=1000)
    clin_unm_on = compute_clinical_correlations(p_sh_eo, df_unm, ["updrs_on", "ledd_mg", "mmse", "yrs_since_dx", "bdi", "naart"], mask=pd_on_mask.to_numpy(), n_boot=1000)
    clin_unm_off = compute_clinical_correlations(p_sh_eo, df_unm, ["updrs_off", "ledd_mg", "mmse", "yrs_since_dx", "bdi", "naart"], mask=pd_off_mask.to_numpy(), n_boot=1000)

    # Paired ON -> OFF Wilcoxon + ΔUPDRS
    df_on_p = df_unm[pd_on_mask].sort_values("bids_sub")
    df_off_p = df_unm[pd_off_mask].sort_values("bids_sub")
    common_pd = sorted(set(df_on_p["bids_sub"]) & set(df_off_p["bids_sub"]))
    on_idx_map = {r["bids_sub"]: idx for idx, r in df_on_p.iterrows()}
    off_idx_map = {r["bids_sub"]: idx for idx, r in df_off_p.iterrows()}
    p_on_pd = np.array([p_sh_eo[on_idx_map[s]] for s in common_pd])
    p_off_pd = np.array([p_sh_eo[off_idx_map[s]] for s in common_pd])
    snr_off_pd = np.array([float(df_unm.loc[off_idx_map[s], "accel_snr_4_8_db"]) for s in common_pd])
    tr_pos_pd = np.array([bool(df_unm.loc[off_idx_map[s], "rest_tremor_positive"]) for s in common_pd])
    du_pd = np.array([float(df_unm.loc[off_idx_map[s], "updrs_off"]) - float(df_unm.loc[on_idx_map[s], "updrs_on"]) for s in common_pd])
    on_off_wilcox = paired_on_off_wilcoxon_audit(common_pd, p_on_pd, p_off_pd, accel_snr_off=snr_off_pd, rest_tremor_pos=tr_pos_pd, delta_updrs=du_pd)

    # Check AnalyticDiffFOOOF HC age slope vs Leroy 2025 (T3_20: -0.0035/yr)
    fi_p1 = _load_pkl("v2_features_iowa_EO_P1.pkl")
    hc_mask = y_i == 0
    ap_exp_mean = np.array([float(np.mean(it["fooof"]["ap_exp"])) for it in fi_p1], dtype=np.float64)
    hc_ok = hc_mask & np.isfinite(age_i)
    sl_hc, _, r_hc, p_hc, _ = stats.linregress(age_i[hc_ok], ap_exp_mean[hc_ok])
    fooof_age_check = {
        "n_hc": int(np.sum(hc_ok)),
        "iowa_hc_apexp_slope_per_yr": float(sl_hc),
        "r": float(r_hc),
        "p": float(p_hc),
        "leroy_2025_ref_slope": -0.0035,
        "v2_partcoh_cached_hc_slope": float(pc_p1.get("hc_age_slope", float("nan"))),
    }

    print(f"  -> Nemenyi CD (12 ext UNM cells, k={k_models}): CD={cd_ext:.2f}, Friedman p={fried_p:.2e}")
    print("  -> Top 5 external UNM avg ranks:", avg_ranks_ext.head(5).round(2).to_dict())
    print("  -> P1 MoCA-residualized AUROC:", f"{moca_partial['P1']['moca_residualized_auroc']:.3f} [{moca_partial['P1']['moca_resid_ci_lo']:.3f}, {moca_partial['P1']['moca_resid_ci_hi']:.3f}]")
    print("  -> P1 Fixed Chaibub Neto Sex p:", f"{chaibub_v3['P1']['Sex'].get('p_value', float('nan')):.4f} (n_bins={chaibub_v3['P1']['Sex'].get('n_bins_used', '?')})")

    return {
        "all_models_auroc_matrix": df_auroc.to_dict(orient="index"),
        "nemenyi_external_12cells": {
            "k_models": int(k_models),
            "n_cells": int(n_cells),
            "cd_005": cd_ext,
            "friedman_stat": float(fried_stat),
            "friedman_p": float(fried_p),
            "avg_ranks": avg_ranks_ext.to_dict(),
        },
        "holm_bonferroni": holm_tables,
        "fairness_all_arms": fairness_all,
        "chaibub_neto_v3": chaibub_v3,
        "moca_partialized": moca_partial,
        "tremor_roi_summary": trem_summary,
        "tremor_per_session": df_trem.to_dict(orient="records"),
        "partialization_stats": part_stats,
        "clin_iowa": clin_iowa.to_dict(orient="records"),
        "clin_unm_on": clin_unm_on.to_dict(orient="records"),
        "clin_unm_off": clin_unm_off.to_dict(orient="records"),
        "on_off_wilcoxon": on_off_wilcox,
        "fooof_hc_age_check": fooof_age_check,
    }


def step7_synthetic_surrogate_calibration_proof() -> Dict[str, Any]:
    """Document & save calibrated v3 epoch-common-phase surrogate null FPR across 5 processes."""
    from scipy import signal as sig

    print("[7/7] Saving v3 epoch-common-phase surrogate null FPR calibration proof...")
    fs = 250.0; n_ep = 15; ep_len = int(4.0 * fs); T = n_ep * ep_len; n_trials = 40
    def gen(kind: str, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
        t = np.arange(T) / fs
        if kind == "white":
            e = rng.normal(size=(4, T)); a = rng.normal(size=(3, T))
        elif kind == "ar1_pink":
            ar1 = lambda n: sig.lfilter([1.0], [1.0, -0.9], rng.normal(size=n))
            e = np.stack([ar1(T) for _ in range(4)]); a = np.stack([ar1(T) for _ in range(3)])
        elif kind == "narrowband_4_8_indep":
            sos = sig.butter(4, [4.5 / (0.5 * fs), 6.5 / (0.5 * fs)], btype="bandpass", output="sos")
            e = sig.sosfiltfilt(sos, rng.normal(size=(4, T)), axis=1) + 0.1 * rng.normal(size=(4, T))
            a = sig.sosfiltfilt(sos, rng.normal(size=(3, T)), axis=1) + 0.1 * rng.normal(size=(3, T))
        elif kind == "slow_envelope_indep":
            sos = sig.butter(4, [4.5 / (0.5 * fs), 6.5 / (0.5 * fs)], btype="bandpass", output="sos")
            env1 = 0.5 + 0.5 * np.sin(2 * np.pi * 0.05 * t)
            env2 = 0.5 + 0.5 * np.cos(2 * np.pi * 0.04 * t)
            e = env1 * sig.sosfiltfilt(sos, rng.normal(size=(4, T)), axis=1) + 0.1 * rng.normal(size=(4, T))
            a = env2 * sig.sosfiltfilt(sos, rng.normal(size=(3, T)), axis=1) + 0.1 * rng.normal(size=(3, T))
        elif kind == "drift_indep":
            f_e = 5.0 + 1.0 * (t / t[-1]); f_a = 6.2 - 1.1 * (t / t[-1])
            e = np.stack([np.sin(2 * np.pi * np.cumsum(f_e) / fs + rng.uniform(0, 2 * np.pi)) + 0.2 * rng.normal(size=T) for _ in range(4)])
            a = np.stack([np.sin(2 * np.pi * np.cumsum(f_a) / fs + rng.uniform(0, 2 * np.pi)) + 0.2 * rng.normal(size=T) for _ in range(3)])
        else:  # coupled power
            sos = sig.butter(4, [4.5 / (0.5 * fs), 6.5 / (0.5 * fs)], btype="bandpass", output="sos")
            tr = sig.sosfiltfilt(sos, rng.normal(size=T)); tr = tr / np.std(tr) * 1.5
            a = rng.normal(0, 0.2, size=(3, T)); a[0] += tr
            e = rng.normal(0, 0.4, size=(4, T)); e[0] += 1.0 * tr
        return e.reshape(4, n_ep, ep_len).transpose(1, 0, 2), a.reshape(3, n_ep, ep_len).transpose(1, 0, 2)

    out = {}
    for kind in ("white", "ar1_pink", "narrowband_4_8_indep", "slow_envelope_indep", "drift_indep", "coupled_power"):
        rng = np.random.default_rng(100)
        hits, excs = 0, []
        for tr in range(n_trials):
            e3, a3 = gen(kind, rng)
            r = compute_surrogate_corrected_attribution_fp64(e3, a3, fs_hz=fs, n_surrogates=200, seed=tr)
            if r["p_full"] < 0.05:
                hits += 1
            excs.append(r["delta_excess_full"])
        out[kind] = {"n_trials": n_trials, "rate_p_lt_005": float(hits / n_trials), "hits": int(hits), "mean_excess": float(np.mean(excs))}
        print(f"  -> {kind:22s}: rate={hits/n_trials:.3f} ({hits}/{n_trials}), mean_excess={np.mean(excs):+.4f}")
    return out


def run_all() -> Dict[str, Any]:
    t0 = time.time()
    configure_single_thread_blas()
    common_61 = json.loads((CKPT_DIR / "v2_common_61_channels.json").read_text())
    if isinstance(common_61, dict):
        common_61 = common_61.get("channels", common_61.get("common_61", list(common_61.values())[0]))
    df_iowa = pd.read_csv(CKPT_DIR / "v2_manifest_iowa.csv")
    df_unm = pd.read_csv(CKPT_DIR / "v2_manifest_unm.csv")
    df_ahepa = pd.read_csv(CKPT_DIR / "v2_manifest_ahepa.csv")

    if (OUT_DIR / "v3_real_helmert_swap.json").exists():
        r1 = json.loads((OUT_DIR / "v3_real_helmert_swap.json").read_text())
        print("[1/7] Loaded cached v3_real_helmert_swap.json (312 recordings).", flush=True)
    else:
        r1 = step1_real_helmert_swap_proof(common_61)
        _safe_json_dump(r1, OUT_DIR / "v3_real_helmert_swap.json")

    if (OUT_DIR / "v3_fixed_t3_40.json").exists():
        r2 = json.loads((OUT_DIR / "v3_fixed_t3_40.json").read_text())
        print("[2/7] Loaded cached v3_fixed_t3_40.json.", flush=True)
    else:
        r2 = step2_fixed_t3_40_baselines(df_iowa, df_unm)
        _safe_json_dump(r2, OUT_DIR / "v3_fixed_t3_40.json")

    if (OUT_DIR / "v3_hb_and_ablations.json").exists():
        r3 = json.loads((OUT_DIR / "v3_hb_and_ablations.json").read_text())
        print("[3/7] Loaded cached v3_hb_and_ablations.json.", flush=True)
    else:
        r3 = step3_hb_v3_and_ablations(df_iowa, df_unm)
        _safe_json_dump(r3, OUT_DIR / "v3_hb_and_ablations.json")

    if (OUT_DIR / "v3_spectrohelmert_and_fpcsw.json").exists():
        r4 = json.loads((OUT_DIR / "v3_spectrohelmert_and_fpcsw.json").read_text())
        print("[4/7] Loaded cached v3_spectrohelmert_and_fpcsw.json.", flush=True)
    else:
        r4 = step4_spectrohelmert_v3_and_fpcsw_v3(df_iowa, df_unm, r3)
        _safe_json_dump(r4, OUT_DIR / "v3_spectrohelmert_and_fpcsw.json")

    if (OUT_DIR / "v3_track2_ahepa.json").exists():
        r5 = json.loads((OUT_DIR / "v3_track2_ahepa.json").read_text())
        print("[5/7] Loaded cached v3_track2_ahepa.json.", flush=True)
    else:
        r5 = step5_track2_fixed_ood_ahepa(df_iowa, df_unm, df_ahepa)
        _safe_json_dump(r5, OUT_DIR / "v3_track2_ahepa.json")

    r6 = step6_holm_nemenyi_moca_clinical_fairness_and_tremor(df_iowa, df_unm, r2, r3, r4, common_61)
    _safe_json_dump(r6, OUT_DIR / "v3_full_audits.json")

    r7 = step7_synthetic_surrogate_calibration_proof()
    _safe_json_dump(r7, OUT_DIR / "v3_surrogate_calibration.json")

    print(f"=== ALL 7 PAPER #3 v3 UPGRADE STEPS COMPLETE in {time.time() - t0:.1f}s ===")
    return {"helmert": r1, "t3_40": r2, "hb": r3, "sh": r4, "t2": r5, "audits": r6, "surr": r7}


if __name__ == "__main__":
    run_all()
