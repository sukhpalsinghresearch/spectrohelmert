"""FP-CSW v2 Bidirectional ON/OFF Conformal Gate, Risk-Coverage AURC & Track 2 Cross-Disorder OOD.

Fixes EVERY Reviewer 2 & 3 Conformal Defect from v1:
1. Uses **model-native 16-D joint latent embeddings** (NOT 12-D `jne6`!) for OOF class-conditional
   Mahalanobis OOD (passing `fold_ids_src` cleanly!) and standardized `T3_23` cosine audit.
2. Uses full `(n_folds, N_tgt)` per-fold calibrated probability matrix for **true CV+**.
3. Actually applies & compares **Saerens MLLS prior-shift adjustment** (`mlls_probs`) vs unshifted.
4. Evaluates **Risk-Coverage Curves & AURC** across `alpha in [0.05..0.30]` against `Naive_Margin`
   matched-coverage comparator across P1, P2, P3 and EO-ON, EO-OFF, EC-ON, EC-OFF!
5. Adds **`evaluate_open_set_cross_disorder`** for Track 2 (`ds004504` AD/FTD/CN) with Wilson 95% CIs,
   Fisher exact p, Layer-2a OOD rejection AUROC, and MMSE cognitive-slowing correlation!
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr, wilcoxon
from sklearn.decomposition import PCA
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, roc_auc_score

from fpcsw.layer2_conformal import (
    compute_kmm_weights,
    compute_mlls_prior_shift,
    cv_plus_conformal_sets,
    evaluate_dual_metrics,
    naive_confidence_selective_sets,
    open_set_mahalanobis_outlier_scores,
)


def _clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    """Exact Clopper-Pearson binomial 95% confidence interval."""
    from scipy.stats import beta as sp_beta

    if n <= 0:
        return float("nan"), float("nan")
    lo = 0.0 if k <= 0 else float(sp_beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k >= n else float(sp_beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


def _conformal_set_diagnostics(y_true: np.ndarray, gate: Any) -> Dict[str, Any]:
    """Empirical prediction-set coverage P(y in C(x)), class-stratified coverage & set-size rates."""
    y = np.asarray(y_true, dtype=int)
    n = len(y)
    # Extract boolean set matrix (N, 2) or fallback from gate attributes
    if hasattr(gate, "prediction_sets") and gate.prediction_sets is not None:
        ps = np.asarray(gate.prediction_sets, dtype=bool)
    elif hasattr(gate, "in_set_0") and hasattr(gate, "in_set_1"):
        ps = np.stack([np.asarray(gate.in_set_0, dtype=bool), np.asarray(gate.in_set_1, dtype=bool)], axis=1)
    else:
        return {}
    sizes = np.sum(ps, axis=1)
    in_set = ps[np.arange(n), y]
    cov_k = int(np.sum(in_set))
    lo, hi = _clopper_pearson_ci(cov_k, n)
    hc_m = y == 0
    pd_m = y == 1
    hc_cov = float(np.mean(in_set[hc_m])) if np.any(hc_m) else float("nan")
    pd_cov = float(np.mean(in_set[pd_m])) if np.any(pd_m) else float("nan")
    hc_ci = _clopper_pearson_ci(int(np.sum(in_set[hc_m])), int(np.sum(hc_m))) if np.any(hc_m) else (float("nan"), float("nan"))
    pd_ci = _clopper_pearson_ci(int(np.sum(in_set[pd_m])), int(np.sum(pd_m))) if np.any(pd_m) else (float("nan"), float("nan"))
    return {
        "empirical_set_coverage": float(cov_k / max(1, n)),
        "empirical_cov_ci_lo": lo,
        "empirical_cov_ci_hi": hi,
        "hc_set_coverage": hc_cov,
        "hc_cov_ci_lo": hc_ci[0],
        "hc_cov_ci_hi": hc_ci[1],
        "pd_set_coverage": pd_cov,
        "pd_cov_ci_lo": pd_ci[0],
        "pd_cov_ci_hi": pd_ci[1],
        "empty_rate": float(np.mean(sizes == 0)),
        "singleton_rate": float(np.mean(sizes == 1)),
        "ambiguous_rate": float(np.mean(sizes == 2)),
    }


def _class_conditional_naive_selective_acc(
    y_src: np.ndarray,
    oof_probs_src: np.ndarray,
    y_tgt: np.ndarray,
    probs_tgt: np.ndarray,
    target_cov_hc: float,
    target_cov_pd: float,
) -> Dict[str, float]:
    """Class-conditional Naive margin baseline matching source-calibrated HC/PD acceptance thresholds."""
    p_t = np.asarray(probs_tgt, dtype=np.float64)
    y_t = np.asarray(y_tgt, dtype=int)
    p_s = np.asarray(oof_probs_src, dtype=np.float64)
    y_s = np.asarray(y_src, dtype=int)
    # Use class-conditional margin quantile on source OOF (no target label peeking!)
    m_hc_s = np.abs(p_s[y_s == 0] - 0.5)
    m_pd_s = np.abs(p_s[y_s == 1] - 0.5)
    q_hc = float(np.quantile(m_hc_s, max(0.0, 1.0 - np.clip(target_cov_hc, 0.05, 1.0)))) if len(m_hc_s) else 0.0
    q_pd = float(np.quantile(m_pd_s, max(0.0, 1.0 - np.clip(target_cov_pd, 0.05, 1.0)))) if len(m_pd_s) else 0.0
    pred_t = (p_t >= 0.5).astype(int)
    margin_t = np.abs(p_t - 0.5)
    accept = np.where(pred_t == 0, margin_t >= q_hc, margin_t >= q_pd)
    if not np.any(accept):
        return {"cc_naive_coverage": 0.0, "cc_naive_selective_acc": float("nan"), "cc_naive_n_accepted": 0}
    return {
        "cc_naive_coverage": float(np.mean(accept)),
        "cc_naive_selective_acc": float(np.mean(pred_t[accept] == y_t[accept])),
        "cc_naive_n_accepted": int(np.sum(accept)),
    }


def _wilson_ci(k: int, n: int, z: float = 1.95996) -> Tuple[float, float]:
    if n <= 0:
        return float("nan"), float("nan")
    p = k / float(n)
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return float(max(0.0, center - half)), float(min(1.0, center + half))


def _oof_mahalanobis_src(
    X_emb_src: np.ndarray,
    y_src: np.ndarray,
    fold_ids_src: np.ndarray,
    alpha_outlier: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Strictly leak-free OOF Mahalanobis OOD scoring on source cohort (uses real `fold_ids_src`!)."""
    X = np.asarray(X_emb_src, dtype=np.float64)
    y = np.asarray(y_src, dtype=int)
    fids = np.asarray(fold_ids_src, dtype=int)
    scores = np.zeros(len(y), dtype=np.float64)
    thrs = []
    for fid in np.unique(fids):
        tr = fids != fid
        va = fids == fid
        mu = X[tr].mean(axis=0, keepdims=True)
        sd = X[tr].std(axis=0, keepdims=True) + 1e-6
        Xtr = (X[tr] - mu) / sd
        Xva = (X[va] - mu) / sd
        k = max(2, min(8, Xtr.shape[1], Xtr.shape[0] // 8))
        pca = PCA(n_components=k, svd_solver="full").fit(Xtr)
        Ztr, Zva = pca.transform(Xtr), pca.transform(Xva)
        d_va = np.full(int(np.sum(va)), np.inf, dtype=np.float64)
        for cls in (0, 1):
            Zc = Ztr[y[tr] == cls]
            if len(Zc) < k + 2:
                continue
            mc = Zc.mean(axis=0)
            cov = np.cov(Zc, rowvar=False) + 0.1 * np.eye(k)
            inv_c = np.linalg.pinv(cov)
            diff = Zva - mc[None, :]
            dc = np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", diff, inv_c, diff), 0.0))
            d_va = np.minimum(d_va, dc)
        scores[va] = d_va
        # Calibrate OOD threshold from training residuals inside fold
        d_tr_self = np.full(int(np.sum(tr)), np.inf, dtype=np.float64)
        for cls in (0, 1):
            Zc = Ztr[y[tr] == cls]
            if len(Zc) < k + 2:
                continue
            mc = Zc.mean(axis=0)
            cov = np.cov(Zc, rowvar=False) + 0.1 * np.eye(k)
            inv_c = np.linalg.pinv(cov)
            diff = Ztr - mc[None, :]
            dc = np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", diff, inv_c, diff), 0.0))
            d_tr_self = np.minimum(d_tr_self, dc)
        thrs.append(float(np.quantile(d_tr_self, 1.0 - alpha_outlier)))
    thr = float(np.median(thrs))
    mask = scores > thr
    return scores, mask, thr


def _expand_fold_probs(
    fp: Optional[np.ndarray],
    fold_ids_src: np.ndarray,
    fallback_probs: np.ndarray,
) -> np.ndarray:
    """Map `(K, N_tgt)` per-fold probabilities to `(N_src, N_tgt)` via `fold_ids_src` for exact CV+."""
    if fp is None:
        return np.asarray(fallback_probs, dtype=np.float64)
    arr = np.asarray(fp, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[0] != len(fold_ids_src):
        uniq = np.sort(np.unique(np.asarray(fold_ids_src, dtype=int)))
        if arr.shape[0] == len(uniq):
            f_to_idx = {int(f): k for k, f in enumerate(uniq)}
            idx = np.asarray([f_to_idx[int(f)] for f in fold_ids_src], dtype=int)
            return arr[idx]
    return arr


def compute_risk_coverage_curve(
    oof_probs_src: np.ndarray,
    y_src: np.ndarray,
    fold_ids_src: np.ndarray,
    probs_tgt: np.ndarray,
    y_tgt: np.ndarray,
    *,
    fold_probs_tgt: Optional[np.ndarray] = None,
    outlier_mask: Optional[np.ndarray] = None,
    alphas: Sequence[float] = (0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30),
    sample_weights: Optional[np.ndarray] = None,
    exclude_self: bool = False,
) -> Dict[str, Any]:
    """Sweep significance levels `alpha` computing Risk-Coverage, AURC & Naive_Margin comparator."""
    om = np.zeros(len(y_tgt), dtype=bool) if outlier_mask is None else np.asarray(outlier_mask, dtype=bool)
    p_in = _expand_fold_probs(fold_probs_tgt, fold_ids_src, probs_tgt)
    rows: List[Dict[str, Any]] = []
    for a in alphas:
        g = cv_plus_conformal_sets(
            oof_probs_src, y_src, p_in,
            alpha=float(a),
            sample_weights=sample_weights,
            outlier_mask=om,
            mondrian=True,
            exclude_self=exclude_self,
            cal_fold_ids=fold_ids_src if exclude_self else None,
            method=f"FPCSW_a{a:.2f}",
        )
        m = evaluate_dual_metrics(y_tgt, probs_tgt, conformal_result=g)
        cov = float(m["conformal_coverage"])
        ng = naive_confidence_selective_sets(probs_tgt, target_coverage=max(0.05, cov))
        mn = evaluate_dual_metrics(y_tgt, probs_tgt, conformal_result=ng)
        rows.append({
            "alpha": float(a),
            "coverage": cov,
            "outlier_rate": float(m["conformal_outlier_rate"]),
            "ambig_rate": float(m["conformal_ambig_rate"]),
            "selective_acc": float(m["selective_conformal_accuracy"]),
            "selective_bal_acc": float(m["selective_balanced_accuracy"]),
            "selective_risk": float(1.0 - m["selective_conformal_accuracy"]) if np.isfinite(m["selective_conformal_accuracy"]) else float("nan"),
            "naive_matched_acc": float(mn["selective_conformal_accuracy"]),
            "naive_matched_bal_acc": float(mn["selective_balanced_accuracy"]),
            "n_accepted": int(m["n_accepted"]),
        })
    df_rc = pd.DataFrame(rows).sort_values("coverage")
    valid = df_rc["selective_risk"].notna() & df_rc["coverage"].notna()
    aurc = float(np.trapezoid(df_rc.loc[valid, "selective_risk"], df_rc.loc[valid, "coverage"])) if hasattr(np, "trapezoid") else float(np.trapz(df_rc.loc[valid, "selective_risk"], df_rc.loc[valid, "coverage"]))
    return {"curve": rows, "aurc": aurc}


def evaluate_bidirectional_on_off_conformal(
    oof_probs_src: np.ndarray,
    y_src: np.ndarray,
    fold_ids_src: np.ndarray,
    X_emb_src: np.ndarray,
    probs_on: np.ndarray,
    y_on: np.ndarray,
    X_emb_on: np.ndarray,
    probs_off: np.ndarray,
    y_off: np.ndarray,
    X_emb_off: np.ndarray,
    *,
    fold_probs_on: Optional[np.ndarray] = None,
    fold_probs_off: Optional[np.ndarray] = None,
    alpha: float = 0.10,
    alpha_outlier: float = 0.05,
    use_kmm: bool = False,
    apply_mlls: bool = True,
) -> Dict[str, Any]:
    """Run FP-CSW v2 Bidirectional Conformal Gate with real OOF source OOD, CV+ & MLLS."""
    sc_src_ood, mask_src_ood, thr_src_ood = _oof_mahalanobis_src(X_emb_src, y_src, fold_ids_src, alpha_outlier=alpha_outlier)
    gate_src = cv_plus_conformal_sets(
        oof_probs_src, y_src, oof_probs_src,
        alpha=alpha,
        outlier_mask=mask_src_ood,
        outlier_scores=sc_src_ood,
        outlier_threshold=thr_src_ood,
        mondrian=True,
        exclude_self=True,
        cal_fold_ids=fold_ids_src,
        method="FPCSW_v2_Source_CV+",
    )
    metrics_src = evaluate_dual_metrics(y_src, oof_probs_src, conformal_result=gate_src)
    rc_src = compute_risk_coverage_curve(oof_probs_src, y_src, fold_ids_src, oof_probs_src, y_src, outlier_mask=mask_src_ood, exclude_self=True)

    def _eval_target(
        p_tgt: np.ndarray,
        y_tgt: np.ndarray,
        X_tgt: np.ndarray,
        fp_tgt: Optional[np.ndarray],
        tag: str,
    ) -> Dict[str, Any]:
        w_kmm = compute_kmm_weights(X_emb_src, X_tgt, B=2.5, min_ess_frac=0.50) if use_kmm else np.ones(len(y_src))
        prior_est, p_mlls = compute_mlls_prior_shift(y_src, p_tgt)
        p_eval = p_mlls if apply_mlls else p_tgt
        sc_ood, m_ood, thr_ood = open_set_mahalanobis_outlier_scores(X_emb_src, X_tgt, y_train=y_src, alpha_outlier=alpha_outlier)
        # Shift fold-level probabilities consistently when MLLS is active, then expand (K, N_tgt) -> (N_src, N_tgt)
        if apply_mlls and fp_tgt is not None:
            ratio = np.clip(p_mlls, 1e-5, 1.0 - 1e-5) / np.clip(p_tgt, 1e-5, 1.0 - 1e-5)
            fp_eval_raw = np.clip(fp_tgt * ratio[None, :], 1e-5, 1.0 - 1e-5)
        else:
            fp_eval_raw = fp_tgt
        fp_eval = _expand_fold_probs(fp_eval_raw, fold_ids_src, p_eval)
        gate = cv_plus_conformal_sets(
            oof_probs_src, y_src, fp_eval,
            alpha=alpha,
            sample_weights=w_kmm,
            outlier_mask=m_ood,
            outlier_scores=sc_ood,
            outlier_threshold=thr_ood,
            mondrian=True,
            exclude_self=False,
            method=f"FPCSW_v2_{tag}",
        )
        m_dual = evaluate_dual_metrics(y_tgt, p_eval, conformal_result=gate)
        set_diag = _conformal_set_diagnostics(y_tgt, gate)
        naive_gate = naive_confidence_selective_sets(p_eval, target_coverage=max(0.1, gate.coverage_rate()))
        m_naive = evaluate_dual_metrics(y_tgt, p_eval, conformal_result=naive_gate)
        cc_naive = _class_conditional_naive_selective_acc(
            y_src, oof_probs_src, y_tgt, p_eval,
            target_cov_hc=float(set_diag.get("hc_set_coverage", gate.coverage_rate())),
            target_cov_pd=float(set_diag.get("pd_set_coverage", gate.coverage_rate())),
        )
        rc = compute_risk_coverage_curve(
            oof_probs_src, y_src, fold_ids_src, p_eval, y_tgt,
            fold_probs_tgt=fp_eval_raw if fp_tgt is not None else None,
            outlier_mask=m_ood,
            sample_weights=w_kmm,
        )
        return {
            "metrics": m_dual,
            "set_diagnostics": set_diag,
            "naive_matched_cov_metrics": m_naive,
            "cc_naive_metrics": cc_naive,
            "risk_coverage": rc,
            "mlls_prior_est": float(np.asarray(prior_est, dtype=np.float64).ravel()[-1]),
            "mlls_probs": p_mlls,
            "raw_metrics": evaluate_dual_metrics(y_tgt, p_tgt),
            "gate": gate,
            "kmm_ess": float((np.sum(w_kmm) ** 2) / max(np.sum(w_kmm ** 2), 1e-12)),
        }

    return {
        "source_oof": {"metrics": metrics_src, "gate": gate_src, "risk_coverage": rc_src},
        "target_on": _eval_target(probs_on, y_on, X_emb_on, fold_probs_on, "EO_PD_ON"),
        "target_off": _eval_target(probs_off, y_off, X_emb_off, fold_probs_off, "EO_PD_OFF"),
    }


def evaluate_open_set_cross_disorder(
    probs_id: np.ndarray,
    y_id: np.ndarray,
    emb_id: np.ndarray,
    probs_ahepa: np.ndarray,
    groups_ahepa: Sequence[str],
    emb_ahepa: np.ndarray,
    *,
    mmse_ahepa: Optional[np.ndarray] = None,
    tau_pd: float = 0.5,
    alpha_outlier: float = 0.05,
) -> Dict[str, Any]:
    """Track 2 Open-Set Cross-Disorder Specificity Audit on `ds004504` (AD / FTD / CN)."""
    grps = np.asarray([str(g).upper() for g in groups_ahepa])
    p_ah = np.clip(np.asarray(probs_ahepa, dtype=np.float64), 0.0, 1.0)
    sc_ood, m_ood, thr_ood = open_set_mahalanobis_outlier_scores(emb_id, emb_ahepa, y_train=y_id, alpha_outlier=alpha_outlier)
    sc_id, _, _ = open_set_mahalanobis_outlier_scores(emb_id, emb_id, y_train=y_id, alpha_outlier=alpha_outlier)

    # Layer-2a Open-Set OOD AUROC: ID={PD, HC} vs OOD={AD, FTD}
    m_nonpd_dem = np.isin(grps, ["AD", "FTD"])
    ood_y = np.concatenate([np.zeros(len(sc_id), dtype=int), np.ones(int(np.sum(m_nonpd_dem)), dtype=int)])
    ood_s = np.concatenate([sc_id, sc_ood[m_nonpd_dem]])
    ood_auroc = float(roc_auc_score(ood_y, ood_s)) if len(np.unique(ood_y)) >= 2 else float("nan")

    group_stats: Dict[str, Dict[str, Any]] = {}
    cn_fp = int(np.sum(p_ah[grps == "CN"] >= tau_pd))
    cn_n = int(np.sum(grps == "CN"))
    for g in ("CN", "AD", "FTD"):
        gm = grps == g
        n = int(np.sum(gm))
        if n == 0:
            continue
        k_fp = int(np.sum(p_ah[gm] >= tau_pd))
        k_ood = int(np.sum(m_ood[gm]))
        lo, hi = _wilson_ci(k_fp, n)
        ood_lo, ood_hi = _wilson_ci(k_ood, n)
        p_fisher = float(fisher_exact([[k_fp, n - k_fp], [cn_fp, cn_n - cn_fp]])[1]) if (g != "CN" and cn_n > 0) else 1.0
        group_stats[g] = {
            "n": n,
            "mean_prob_pd": float(np.mean(p_ah[gm])),
            "fp_pd_count": k_fp,
            "fp_pd_rate": float(k_fp / n),
            "fp_ci_lo": lo,
            "fp_ci_hi": hi,
            "fisher_vs_cn_p": p_fisher,
            "ood_rejected_count": k_ood,
            "ood_rejected_rate": float(k_ood / n),
            "ood_ci_lo": ood_lo,
            "ood_ci_hi": ood_hi,
        }
    out: Dict[str, Any] = {
        "tau_pd": float(tau_pd),
        "ood_threshold": float(thr_ood),
        "ood_auroc_id_vs_ad_ftd": ood_auroc,
        "groups": group_stats,
    }
    if mmse_ahepa is not None:
        mm = np.asarray(mmse_ahepa, dtype=np.float64)
        ok = np.isfinite(mm) & np.isfinite(p_ah)
        if np.sum(ok) >= 8:
            rho, pv = spearmanr(p_ah[ok], mm[ok])
            out["spearman_prob_pd_vs_mmse_rho"] = float(rho)
            out["spearman_prob_pd_vs_mmse_p"] = float(pv)
    return out


def paired_on_off_wilcoxon_audit(
    subject_ids: Sequence[str],
    probs_on: np.ndarray,
    probs_off: np.ndarray,
    *,
    accel_snr_off: Optional[np.ndarray] = None,
    rest_tremor_pos: Optional[np.ndarray] = None,
    delta_updrs: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Paired Wilcoxon signed-rank test on PD ON -> OFF + tremor & Delta-UPDRS shift drivers."""
    p_on = np.asarray(probs_on, dtype=np.float64)
    p_off = np.asarray(probs_off, dtype=np.float64)
    delta = p_off - p_on
    if len(delta) < 3 or np.allclose(delta, 0.0):
        stat, p_val = 0.0, 1.0
    else:
        w = wilcoxon(p_off, p_on, zero_method="wilcox", alternative="two-sided")
        stat, p_val = float(w.statistic), float(w.pvalue)

    out: Dict[str, Any] = {
        "n_paired_pd": int(len(delta)),
        "mean_prob_on": float(np.mean(p_on)),
        "mean_prob_off": float(np.mean(p_off)),
        "mean_delta_off_minus_on": float(np.mean(delta)),
        "median_delta_off_minus_on": float(np.median(delta)),
        "cohens_dz": float(np.mean(delta) / (np.std(delta, ddof=1) + 1e-12)) if len(delta) > 1 else 0.0,
        "frac_higher_in_off": float(np.mean(delta > 0.0)),
        "wilcoxon_stat": stat,
        "wilcoxon_p": p_val,
    }
    if accel_snr_off is not None:
        snr = np.asarray(accel_snr_off, dtype=np.float64)
        ok = np.isfinite(snr) & np.isfinite(delta)
        if np.sum(ok) >= 5:
            rho, pr = spearmanr(snr[ok], delta[ok])
            out["spearman_delta_vs_accel_snr_rho"] = float(rho)
            out["spearman_delta_vs_accel_snr_p"] = float(pr)
    if delta_updrs is not None:
        du = np.asarray(delta_updrs, dtype=np.float64)
        ok = np.isfinite(du) & np.isfinite(delta)
        if np.sum(ok) >= 5:
            rho, pr = spearmanr(du[ok], delta[ok])
            out["spearman_delta_vs_delta_updrs_rho"] = float(rho)
            out["spearman_delta_vs_delta_updrs_p"] = float(pr)
    if rest_tremor_pos is not None:
        tm = np.asarray(rest_tremor_pos, dtype=bool)
        if np.any(tm):
            out["tremor_pos_n"] = int(np.sum(tm))
            out["tremor_pos_mean_delta"] = float(np.mean(delta[tm]))
        if np.any(~tm):
            out["non_tremulous_n"] = int(np.sum(~tm))
            out["non_tremulous_mean_delta"] = float(np.mean(delta[~tm]))
        if np.any(tm) and np.any(~tm):
            mw = mannwhitneyu(delta[tm], delta[~tm], alternative="two-sided")
            out["tremor_vs_nontrem_mw_p"] = float(mw.pvalue)
    return out


def train_test_cosine_similarity_audit(
    E_train: np.ndarray,
    E_test: np.ndarray,
) -> Dict[str, float]:
    """Standardized cosine-similarity leakage audit (`T3_23`) comparing within-train vs cross-site NN."""
    A = np.asarray(E_train, dtype=np.float64)
    B = np.asarray(E_test, dtype=np.float64)
    mu = np.mean(A, axis=0, keepdims=True)
    sd = np.std(A, axis=0, keepdims=True) + 1e-8
    As = (A - mu) / sd
    Bs = (B - mu) / sd
    An = As / np.maximum(np.linalg.norm(As, axis=1, keepdims=True), 1e-12)
    Bn = Bs / np.maximum(np.linalg.norm(Bs, axis=1, keepdims=True), 1e-12)
    sim = Bn @ An.T
    max_sim = np.max(sim, axis=1)
    sim_tr = An @ An.T
    np.fill_diagonal(sim_tr, -1.0)
    return {
        "embedding_dim": int(A.shape[1]),
        "mean_abs_cosine": float(np.mean(np.abs(sim))),
        "median_max_nn_cosine": float(np.median(max_sim)),
        "p95_max_nn_cosine": float(np.percentile(max_sim, 95)),
        "within_train_median_max_nn_cosine": float(np.median(np.max(sim_tr, axis=1))),
    }


def demographic_subgroup_audit(
    y_true: np.ndarray,
    probs: np.ndarray,
    ages: np.ndarray,
    sexes: Sequence[str],
    *,
    age_cut: float = 70.0,
) -> pd.DataFrame:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probs, dtype=np.float64)
    a = np.asarray(ages, dtype=np.float64)
    s = np.asarray([str(x).upper()[:1] for x in sexes])
    rows = []
    for label, mask in (
        ("Age < 70y", np.isfinite(a) & (a < age_cut)),
        ("Age >= 70y", np.isfinite(a) & (a >= age_cut)),
        ("Female", s == "F"),
        ("Male", s == "M"),
    ):
        n = int(np.sum(mask))
        if n == 0:
            continue
        ym, pm = y[mask], p[mask]
        both = len(np.unique(ym)) >= 2
        rows.append({
            "Subgroup": label,
            "N": n,
            "PD_N": int(np.sum(ym == 1)),
            "Balanced_Acc": float(balanced_accuracy_score(ym, (pm >= 0.5).astype(int))) if both else float("nan"),
            "AUROC": float(roc_auc_score(ym, pm)) if both else float("nan"),
            "Brier": float(brier_score_loss(ym, np.clip(pm, 0.0, 1.0))),
        })
    return pd.DataFrame(rows)


def moca_stratified_iowa_audit(
    y_true: np.ndarray,
    probs: np.ndarray,
    moca: np.ndarray,
) -> Dict[str, Any]:
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    z = np.log(p / (1.0 - p))
    m = np.asarray(moca, dtype=np.float64)
    out: Dict[str, Any] = {}
    for key, mask in (("moca_ge26", np.isfinite(m) & (m >= 26)), ("moca_lt26", np.isfinite(m) & (m < 26))):
        if np.sum(mask) > 0 and len(np.unique(y[mask])) >= 2:
            out[key] = {
                "n": int(np.sum(mask)),
                "n_pd": int(np.sum(y[mask] == 1)),
                "auroc": float(roc_auc_score(y[mask], p[mask])),
                "bal_acc": float(balanced_accuracy_score(y[mask], (p[mask] >= 0.5).astype(int))),
            }
        else:
            out[key] = {"n": int(np.sum(mask)), "auroc": float("nan"), "bal_acc": float("nan")}
    ok = np.isfinite(m) & np.isfinite(z)
    if np.sum(ok) >= 5:
        rho, pv = spearmanr(z[ok], m[ok])
        out["spearman_logit_vs_moca_rho"] = float(rho)
        out["spearman_logit_vs_moca_p"] = float(pv)
    return out
