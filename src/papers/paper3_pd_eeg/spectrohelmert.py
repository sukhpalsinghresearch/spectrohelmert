"""SpectroHelmert Unified Fusion, Split-Half ICC, Clinical Correlations, Holm-Bonferroni & Chaibub Neto."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import optimize
from scipy.special import expit, logit
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, roc_curve

from fpcsw.layer3_xai_audit import (
    chaibub_neto_permutation_audit,
    holm_bonferroni_adjust,
    paired_bootstrap_delta_auroc,
)


def _safe_logit(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(np.asarray(p, dtype=np.float64), 1e-5, 1.0 - 1e-5))


def _fit_temperature_and_bias(z: np.ndarray, y: np.ndarray, *, min_temp: float = 1.0) -> Tuple[float, float]:
    """Fit scalar temperature `T >= min_temp` (default 1.0, prevents over-sharpening!) and bias `b0`."""
    zv = np.asarray(z, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    n1 = max(1.0, float(np.sum(yv == 1.0)))
    n0 = max(1.0, float(np.sum(yv == 0.0)))
    sw = np.where(yv == 1.0, 0.5 / n1, 0.5 / n0)
    log_min = float(np.log(max(min_temp, 0.05)))

    def nll(params: np.ndarray) -> float:
        log_t, b = float(params[0]), float(params[1])
        T = float(np.exp(np.clip(log_t, log_min, 2.5)))
        pr = np.clip(expit(zv / T + b), 1e-7, 1.0 - 1e-7)
        return float(-np.sum(sw * (yv * np.log(pr) + (1.0 - yv) * np.log(1.0 - pr))))

    sol = optimize.minimize(nll, x0=[max(0.0, log_min), 0.0], method="L-BFGS-B", bounds=[(log_min, 2.5), (-4.0, 4.0)])
    T_opt = float(np.exp(np.clip(sol.x[0], log_min, 2.5)))
    b_opt = float(np.clip(sol.x[1], -4.0, 4.0))
    return T_opt, b_opt


def _youden_threshold(y: np.ndarray, p: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return 0.5
    fpr, tpr, thr = roc_curve(y, p)
    idx = int(np.argmax(tpr - fpr))
    t = float(thr[idx])
    return float(np.clip(t, 0.05, 0.95)) if np.isfinite(t) else 0.5


@dataclass
class SpectroHelmertFusion:
    """Strictly nested-OOF multi-stream fusion with per-stream temperature calibration (v3).

    Supports:
    - `fusion_mode="nested_convex"`: regularized convex combination + post-fusion calibration.
    - `fusion_mode="equal_z"`: equal-weight (50/50) average of z-scored, temp-calibrated streams
      (zero fusion-weight degrees of freedom, preventing Iowa overfitting!).
    - `fusion_mode="shrunk_convex"`: strongly regularized convex fusion shrinking toward equal weights.
    - `fusion_mode="entropy_weighted"`: inverse-entropy dynamic weighting per sample.
    """

    l2_grid: Tuple[float, ...] = (0.0, 0.1)
    per_stream_temp: bool = True
    fusion_mode: str = "nested_convex"
    reg_strength: float = 0.03

    def __post_init__(self) -> None:
        self.weights_: Optional[np.ndarray] = None
        self.temp_: float = 1.0
        self.bias_: float = 0.0
        self.tau_: float = 0.5

    def fit_nested_oof(
        self,
        logits_dict_oof: Dict[str, np.ndarray],
        y_true: np.ndarray,
        fold_ids: np.ndarray,
        *,
        logits_dict_targets: Optional[Dict[str, np.ndarray]] = None,
    ) -> Dict[str, Any]:
        """Fit strictly leak-free per-fold fusion weights, temperature, and Youden threshold!

        For each outer fold `f`: learns `(T_stream, w, T, b0, tau_f)` ONLY on `fold_ids != f`,
        evaluates on `fold_ids == f` for `oof_probs` and on every target dict entry for
        `(n_folds, N_tgt)` per-fold matrix `target_fold_probs`.
        """
        names = list(logits_dict_oof.keys())
        Z_all = np.stack([np.asarray(logits_dict_oof[k], dtype=np.float64) for k in names], axis=1)  # (N, M)
        yv = np.asarray(y_true, dtype=int)
        fids = np.asarray(fold_ids, dtype=int)
        uniq_f = sorted(np.unique(fids).tolist())
        m = len(names)

        oof_p = np.zeros(len(yv), dtype=np.float64)
        oof_z = np.zeros(len(yv), dtype=np.float64)
        oof_tau = np.full(len(yv), 0.5, dtype=np.float64)
        w_folds, t_folds, b_folds = [], [], []
        stream_temps: List[List[float]] = []
        tgt_folds: Dict[str, List[np.ndarray]] = {tk: [] for tk in (logits_dict_targets or {})}

        for fid in uniq_f:
            tr = fids != fid
            va = fids == fid
            Z_tr_raw = Z_all[tr]
            Z_va_raw = Z_all[va]
            y_tr = yv[tr].astype(np.float64)
            n1, n0 = max(1.0, float(np.sum(y_tr == 1))), max(1.0, float(np.sum(y_tr == 0)))
            sw = np.where(y_tr == 1, 0.5 / n1, 0.5 / n0)

            # Optional per-stream temperature calibration strictly inside training fold
            ts_f = np.ones(m, dtype=np.float64)
            bs_f = np.zeros(m, dtype=np.float64)
            if self.per_stream_temp:
                for j in range(m):
                    tj, bj = _fit_temperature_and_bias(Z_tr_raw[:, j], y_tr)
                    ts_f[j] = tj
                    bs_f[j] = bj
            stream_temps.append(ts_f.tolist())
            Z_tr = Z_tr_raw / ts_f[None, :] + bs_f[None, :]
            Z_va = Z_va_raw / ts_f[None, :] + bs_f[None, :]

            # Standardize inside training fold (mean + std for equal_z / shrunk stability)
            mu = np.mean(Z_tr, axis=0, keepdims=True)
            sd = np.std(Z_tr, axis=0, keepdims=True) + 1e-6
            Z_tr_s = (Z_tr - mu) / sd
            Z_va_s = (Z_va - mu) / sd

            if self.fusion_mode == "equal_z":
                wf = np.full(m, 1.0 / m, dtype=np.float64)
                Tf, bf = _fit_temperature_and_bias(Z_tr_s @ wf, y_tr)
                z_tr_comb = (Z_tr_s @ wf) / Tf + bf
                z_va = (Z_va_s @ wf) / Tf + bf
            elif self.fusion_mode == "entropy_weighted":
                wf = np.full(m, 1.0 / m, dtype=np.float64)

                def _ent_comb(Z_mat: np.ndarray) -> np.ndarray:
                    p_m = np.clip(expit(Z_mat), 1e-6, 1.0 - 1e-6)
                    H = -(p_m * np.log(p_m) + (1.0 - p_m) * np.log(1.0 - p_m))
                    wt = np.maximum(np.log(2.0) - H, 1e-3)
                    wt = wt / np.sum(wt, axis=1, keepdims=True)
                    return np.sum(wt * Z_mat, axis=1)

                z_tr_raw_c = _ent_comb(Z_tr)
                Tf, bf = _fit_temperature_and_bias(z_tr_raw_c, y_tr)
                z_tr_comb = z_tr_raw_c / Tf + bf
                z_va = _ent_comb(Z_va) / Tf + bf
            else:
                reg_c = 0.50 if self.fusion_mode == "shrunk_convex" else float(self.reg_strength)

                def obj(params: np.ndarray) -> float:
                    raw_w = params[:m]
                    ew = np.exp(raw_w - np.max(raw_w))
                    w = ew / np.sum(ew)
                    log_t, b = float(params[m]), float(params[m + 1])
                    T = float(np.exp(np.clip(log_t, -1.5, 2.5)))
                    pr = np.clip(expit((Z_tr_s @ w) / T + b), 1e-7, 1.0 - 1e-7)
                    nll = -np.sum(sw * (y_tr * np.log(pr) + (1.0 - y_tr) * np.log(1.0 - pr)))
                    # Regularize weights toward uniform AND keep T >= 1 (prevents T=0.55 over-sharpening!)
                    reg = reg_c * np.sum((w - 1.0 / m) ** 2) + 0.05 * (log_t ** 2)
                    return float(nll + reg)

                sol = optimize.minimize(obj, x0=np.zeros(m + 2), method="L-BFGS-B",
                                        bounds=[(-5.0, 5.0)] * m + [(0.0, 2.5), (-4.0, 4.0)])
                ew = np.exp(sol.x[:m] - np.max(sol.x[:m]))
                wf = ew / np.sum(ew)
                Tf = float(np.exp(np.clip(sol.x[m], 0.0, 2.5)))
                bf = float(np.clip(sol.x[m + 1], -4.0, 4.0))
                z_tr_comb = (Z_tr_s @ wf) / Tf + bf
                z_va = (Z_va_s @ wf) / Tf + bf

            p_tr = expit(z_tr_comb)
            tau_f = _youden_threshold(yv[tr], p_tr)

            oof_z[va] = z_va
            oof_p[va] = expit(z_va)
            oof_tau[va] = tau_f
            w_folds.append(wf)
            t_folds.append(Tf)
            b_folds.append(bf)

            if logits_dict_targets is not None:
                for tk, t_mat in logits_dict_targets.items():
                    t_arr = np.asarray(t_mat, dtype=np.float64)
                    # Support BOTH (N_tgt, M) and true per-fold (K, N_tgt, M) target logits!
                    if t_arr.ndim == 3:
                        t_use = t_arr[uniq_f.index(fid)]
                    else:
                        t_use = t_arr
                    Zt_cal = t_use / ts_f[None, :] + bs_f[None, :]
                    if self.fusion_mode == "entropy_weighted":
                        p_m = np.clip(expit(Zt_cal), 1e-6, 1.0 - 1e-6)
                        H = -(p_m * np.log(p_m) + (1.0 - p_m) * np.log(1.0 - p_m))
                        wt = np.maximum(np.log(2.0) - H, 1e-3)
                        wt = wt / np.sum(wt, axis=1, keepdims=True)
                        z_t = np.sum(wt * Zt_cal, axis=1) / Tf + bf
                    else:
                        Zt_s = (Zt_cal - mu) / sd
                        z_t = (Zt_s @ wf) / Tf + bf
                    tgt_folds[tk].append(expit(z_t))

        self.weights_ = np.mean(w_folds, axis=0)
        self.temp_ = float(np.mean(t_folds))
        self.bias_ = float(np.mean(b_folds))
        self.tau_ = float(np.mean(oof_tau))

        out: Dict[str, Any] = {
            "stream_names": names,
            "fusion_mode": self.fusion_mode,
            "per_stream_temp": self.per_stream_temp,
            "mean_stream_temps": {k: float(v) for k, v in zip(names, np.mean(stream_temps, axis=0))},
            "mean_weights": {k: float(w) for k, w in zip(names, self.weights_)},
            "mean_temp": self.temp_,
            "mean_bias": self.bias_,
            "oof_probs": oof_p,
            "oof_logits": oof_z,
            "oof_thresholds": oof_tau,
            "target_fold_probs": {tk: np.stack(arr, axis=0) for tk, arr in tgt_folds.items()},
            "target_mean_probs": {tk: np.mean(arr, axis=0) for tk, arr in tgt_folds.items()},
        }
        return out


def compute_split_half_icc(
    half1: np.ndarray,
    half2: np.ndarray,
    *,
    n_boot: int = 500,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute Shrout-Fleiss ICC(2,1) (two-way random, single-measure absolute agreement) + 95% CI."""
    x1 = np.asarray(half1, dtype=np.float64)
    x2 = np.asarray(half2, dtype=np.float64)
    ok = np.isfinite(x1) & np.isfinite(x2)
    x1, x2 = x1[ok], x2[ok]
    n = len(x1)
    if n < 5:
        return {"icc": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "n": int(n)}

    def _icc21(a: np.ndarray, b: np.ndarray) -> float:
        Y = np.stack([a, b], axis=1)
        m_n, k = Y.shape
        grand = float(np.mean(Y))
        row_m = np.mean(Y, axis=1)
        col_m = np.mean(Y, axis=0)
        ssr = k * float(np.sum((row_m - grand) ** 2))
        ssc = m_n * float(np.sum((col_m - grand) ** 2))
        sse = float(np.sum((Y - row_m[:, None] - col_m[None, :] + grand) ** 2))
        msr = ssr / max(1, m_n - 1)
        msc = ssc / max(1, k - 1)
        mse = sse / max(1, (m_n - 1) * (k - 1))
        denom = msr + (k - 1) * mse + k * (msc - mse) / float(m_n)
        return float((msr - mse) / max(denom, 1e-12))

    pt = _icc21(x1, x2)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots.append(_icc21(x1[idx], x2[idx]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"icc": pt, "ci_lo": float(lo), "ci_hi": float(hi), "n": int(n)}


def compute_cohens_d_sign_consistency(
    vals_src: np.ndarray,
    y_src: np.ndarray,
    vals_tgt: np.ndarray,
    y_tgt: np.ndarray,
) -> Dict[str, float]:
    """Cross-site Cohen's d & sign consistency (mirrors T3_13 JNE Nov 2026)."""
    def _d(v: np.ndarray, y: np.ndarray) -> float:
        v1 = v[y == 1]; v0 = v[y == 0]
        v1, v0 = v1[np.isfinite(v1)], v0[np.isfinite(v0)]
        if len(v1) < 2 or len(v0) < 2:
            return float("nan")
        sp = np.sqrt(0.5 * (np.var(v1, ddof=1) + np.var(v0, ddof=1))) + 1e-12
        return float((np.mean(v1) - np.mean(v0)) / sp)

    ds = _d(np.asarray(vals_src, dtype=np.float64), np.asarray(y_src, dtype=int))
    dt = _d(np.asarray(vals_tgt, dtype=np.float64), np.asarray(y_tgt, dtype=int))
    return {"d_src": ds, "d_tgt": dt, "same_sign": bool(np.isfinite(ds) and np.isfinite(dt) and ds * dt > 0.0)}


def compute_clinical_correlations(
    scores: np.ndarray,
    df_manifest: pd.DataFrame,
    cols: Sequence[str],
    *,
    mask: Optional[np.ndarray] = None,
    n_boot: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """Spearman rho + 1,000-boot 95% CI + Holm-Bonferroni adjusted p across clinical variables."""
    sc = np.asarray(scores, dtype=np.float64)
    rows: List[Dict[str, Any]] = []
    raw_ps: List[float] = []
    rng = np.random.default_rng(seed)

    for col in cols:
        if col not in df_manifest.columns:
            continue
        v = pd.to_numeric(df_manifest[col], errors="coerce").to_numpy(dtype=np.float64)
        ok = np.isfinite(sc) & np.isfinite(v)
        if mask is not None:
            ok = ok & np.asarray(mask, dtype=bool)
        n = int(np.sum(ok))
        if n < 6 or np.std(v[ok]) < 1e-12:
            continue
        rho, pv = spearmanr(sc[ok], v[ok])
        boots = []
        s_ok, v_ok = sc[ok], v[ok]
        for _ in range(n_boot):
            idx = rng.integers(0, n, size=n)
            if np.std(v_ok[idx]) > 1e-12 and np.std(s_ok[idx]) > 1e-12:
                r_b, _ = spearmanr(s_ok[idx], v_ok[idx])
                if np.isfinite(r_b):
                    boots.append(float(r_b))
        lo, hi = np.percentile(boots, [2.5, 97.5]) if len(boots) >= 20 else (float("nan"), float("nan"))
        rows.append({"Variable": col, "N": n, "Spearman_rho": float(rho), "CI_lo": float(lo), "CI_hi": float(hi), "p_raw": float(pv)})
        raw_ps.append(float(pv))

    if rows:
        adj = holm_bonferroni_adjust(raw_ps)
        for r, pa in zip(rows, adj):
            r["p_holm"] = pa
    return pd.DataFrame(rows)


def compute_paired_delong_and_holm(
    y_true: np.ndarray,
    probs_ref: np.ndarray,
    probs_dict: Dict[str, np.ndarray],
    *,
    n_resamples: int = 2000,
    seed: int = 42,
) -> pd.DataFrame:
    """Paired 2,000-bootstrap Delta-AUROC (Ref - Baseline) + Holm-Bonferroni correction."""
    rows, raw_ps = [], []
    y = np.asarray(y_true, dtype=int)
    p_ref = np.asarray(probs_ref, dtype=np.float64)
    for name, pb in probs_dict.items():
        res = paired_bootstrap_delta_auroc(y, p_ref, np.asarray(pb, dtype=np.float64), n_resamples=n_resamples, seed=seed)
        rows.append({
            "Comparator": name,
            "Ref_AUROC": float(roc_auc_score(y, p_ref)),
            "Comp_AUROC": float(roc_auc_score(y, pb)),
            "Delta_AUROC": res["delta"],
            "CI_lo": res["ci_lo"],
            "CI_hi": res["ci_hi"],
            "p_raw": res["p_two_sided"],
        })
        raw_ps.append(res["p_two_sided"])
    if rows:
        adj = holm_bonferroni_adjust(raw_ps)
        for r, pa in zip(rows, adj):
            r["p_holm"] = pa
    return pd.DataFrame(rows)


def run_chaibub_neto_battery(
    y_true: np.ndarray,
    probs: np.ndarray,
    confounders: Dict[str, np.ndarray],
    *,
    n_bins: int = 10,
    n_permutations: int = 1000,
    seed: int = 42,
) -> Dict[str, Dict[str, Any]]:
    """Run 10-bin Chaibub Neto restricted permutation test across multiple confounders."""
    out: Dict[str, Dict[str, Any]] = {}
    for k, arr in confounders.items():
        out[k] = chaibub_neto_permutation_audit(
            y_true, probs, np.asarray(arr, dtype=np.float64),
            n_permutations=n_permutations, n_bins=n_bins, seed=seed,
        )
    return out
