"""CGSW Layer 3 (v6): Mechanistic Gait XAI, Bellanca 20-Harmonic HR, Chaibub Neto Audit & 2,000x Bootstrap."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import signal
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore


def compute_zijlstra_hof_harmonic_ratio(
    acc_v_ap_ml: np.ndarray,
    stride_freq_hz: float,
    fs_hz: float = 100.0,
    n_harmonics: int = 10,
) -> Dict[str, float]:
    """Bellanca et al. (2013) / Zijlstra & Hof (2003) 20-harmonic (n_harmonics=10 pairs) HR.

    Uses integer-stride cropping (when >= 2 strides available) + Hann windowing so
    harmonic frequencies `k * f0` align cleanly with DFT bins without spectral leakage
    or artificial `k=2` global-peak inflation.
    """
    sig = np.asarray(acc_v_ap_ml, dtype=np.float64)
    if sig.ndim != 2 or sig.shape[1] != 3:
        raise ValueError(f"Expected (T, 3) V/AP/ML array, got {sig.shape}")
    T = len(sig)
    f0 = float(np.clip(stride_freq_hz, 0.35, 1.8))
    stride_samples = max(10, int(round(fs_hz / f0)))

    # Crop to an exact integer number of strides (Bellanca 2013 stride-normalized DFT)
    n_strides = max(1, T // stride_samples)
    if n_strides >= 2:
        T_use = n_strides * stride_samples
        start = (T - T_use) // 2
        sig_use = sig[start : start + T_use]
    else:
        sig_use = sig
        T_use = T

    win = np.hanning(T_use)
    freqs = np.fft.rfftfreq(T_use, d=1.0 / fs_hz)

    hrs: Dict[str, float] = {}
    for axis_idx, name in enumerate(("V", "AP", "ML")):
        x = (sig_use[:, axis_idx] - np.mean(sig_use[:, axis_idx])) * win
        amp = np.abs(np.fft.rfft(x))
        even_sum, odd_sum = 0.0, 0.0
        for k in range(1, 2 * n_harmonics + 1):
            target_f = k * f0
            if target_f >= fs_hz / 2.0 - 0.2:
                break
            # Local narrowband peak (+/- 0.15*f0) to avoid single-bin scalloping
            band = np.abs(freqs - target_f) <= max(0.15 * f0, freqs[1] - freqs[0] if len(freqs) > 1 else 0.1)
            val = float(np.max(amp[band])) if np.any(band) else float(amp[int(np.argmin(np.abs(freqs - target_f)))])
            if k % 2 == 0:
                even_sum += val
            else:
                odd_sum += val
        if name in ("V", "AP"):
            hrs[f"HR_{name}"] = float(even_sum / (odd_sum + 1e-12))
        else:
            hrs[f"HR_{name}"] = float(odd_sum / (even_sum + 1e-12))
    return hrs


def compute_mas_las_asymmetry(left_vals: np.ndarray, right_vals: np.ndarray) -> Dict[str, float]:
    """Compute More-Affected Side (MAS) vs Less-Affected Side (LAS) asymmetry index (SI%).

    NOTE: Pass step, swing, or stance durations (NOT mean bilateral stride times, which are
    mathematically nearly equal in straight walking even under severe hemiparesis!).
    """
    l = np.asarray(left_vals, dtype=np.float64)
    r = np.asarray(right_vals, dtype=np.float64)
    l = l[np.isfinite(l)]
    r = r[np.isfinite(r)]
    if l.size == 0 or r.size == 0:
        return {"mas_mean": float("nan"), "las_mean": float("nan"), "symmetry_index_pct": 0.0}
    ml, mr = float(np.mean(l)), float(np.mean(r))
    mas = max(ml, mr)
    las = min(ml, mr)
    si = 100.0 * abs(ml - mr) / (0.5 * (abs(ml) + abs(mr)) + 1e-12)
    return {"mas_mean": mas, "las_mean": las, "symmetry_index_pct": float(si)}


def compute_imu_step_asymmetry(acc_v: np.ndarray, fs_hz: float = 100.0, f_step_hz: float = 1.8) -> float:
    """IMU-derived alternating-step asymmetry (SI%) available identically on ALL Track A cohorts."""
    v = np.asarray(acc_v, dtype=np.float64)
    v = v - np.mean(v)
    if len(v) < int(2.0 * fs_hz):
        return 0.0
    # Smooth vertical acceleration (0.5-5 Hz) to detect consecutive step impacts (heel strikes)
    sos = signal.butter(2, [0.5 / (0.5 * fs_hz), min(5.0, 0.45 * fs_hz) / (0.5 * fs_hz)], btype="bandpass", output="sos")
    try:
        vf = signal.sosfiltfilt(sos, v)
    except Exception:
        vf = v
    min_dist = max(15, int(round(0.60 * fs_hz / max(0.75, f_step_hz))))
    peaks, _ = signal.find_peaks(vf, distance=min_dist, prominence=max(0.15 * np.std(vf), 1e-4))
    if len(peaks) < 5:
        return 0.0
    step_times = np.diff(peaks) / fs_hz
    # Reject physiological outliers
    med_s = float(np.median(step_times))
    ok = (step_times > 0.55 * med_s) & (step_times < 1.55 * med_s)
    step_times = step_times[ok]
    if len(step_times) < 4:
        return 0.0
    even_steps = step_times[0::2]
    odd_steps = step_times[1::2]
    return float(compute_mas_las_asymmetry(even_steps, odd_steps)["symmetry_index_pct"])


def chaibub_neto_permutation_audit(
    y_true: np.ndarray,
    probs: np.ndarray,
    confounder: np.ndarray,
    *,
    n_permutations: int = 1000,
    n_bins: int = 10,
    seed: int = 42,
) -> Dict[str, object]:
    """Chaibub Neto et al. (npj Digital Medicine 2019, T1_47) restricted permutation test.

    v6 Upgrade: Uses finer 10-decile strata (reducing residual within-bin confounding)
    and logs exact `n_valid`, per-bin PD counts, and null distribution summary.
    """
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probs, dtype=np.float64)
    c = np.asarray(confounder, dtype=np.float64)

    valid = np.isfinite(p) & np.isfinite(c)
    y, p, c = y[valid], p[valid], c[valid]
    if len(np.unique(y)) < 2:
        return {"observed_auroc": float("nan"), "null_mean_auroc": float("nan"), "p_value": float("nan"), "n_valid": int(len(y))}

    obs_auc = float(roc_auc_score(y, p))
    uniq_vals = np.unique(c)
    if len(uniq_vals) <= n_bins:
        strata = np.unique(c, return_inverse=True)[1]
    else:
        quantiles = np.unique(np.quantile(c, np.linspace(0.0, 1.0, n_bins + 1)))
        strata = np.digitize(c, quantiles[1:-1], right=True)

    rng = np.random.default_rng(seed)
    null_aucs = np.empty(n_permutations, dtype=np.float64)
    for b in range(n_permutations):
        y_perm = y.copy()
        for s in np.unique(strata):
            idx = np.where(strata == s)[0]
            if idx.size > 1:
                y_perm[idx] = rng.permutation(y_perm[idx])
        null_aucs[b] = roc_auc_score(y_perm, p) if len(np.unique(y_perm)) >= 2 else 0.5

    p_val = float((1.0 + np.sum(null_aucs >= obs_auc)) / (n_permutations + 1.0))
    pd_per_bin = {int(s): int(np.sum(y[strata == s] == 1)) for s in np.unique(strata)}
    return {
        "observed_auroc": obs_auc,
        "null_mean_auroc": float(np.mean(null_aucs)),
        "null_std_auroc": float(np.std(null_aucs)),
        "p_value": p_val,
        "p_floor": float(1.0 / (n_permutations + 1.0)),
        "n_valid": int(len(y)),
        "n_bins": int(len(np.unique(strata))),
        "pd_per_bin": pd_per_bin,
        "null_samples": null_aucs.tolist(),
    }


def holm_bonferroni_adjust(p_values: List[float]) -> List[float]:
    """Step-down Holm-Bonferroni family-wise error correction."""
    m = len(p_values)
    if m == 0:
        return []
    p_arr = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(np.where(np.isfinite(p_arr), p_arr, 1.0))
    adj = np.full(m, np.nan, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        if not np.isfinite(p_arr[idx]):
            continue
        val = min(1.0, p_arr[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [float(x) for x in adj]


def paired_bootstrap_delta_auroc(
    y_true: np.ndarray,
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    *,
    n_resamples: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired 2,000-resample subject-level bootstrap for Delta-AUROC = AUROC(A) - AUROC(B)."""
    y = np.asarray(y_true, dtype=int)
    pa = np.asarray(probs_a, dtype=np.float64)
    pb = np.asarray(probs_b, dtype=np.float64)
    n = len(y)
    if len(np.unique(y)) < 2:
        return {"delta": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "p_two_sided": float("nan")}
    pt = float(roc_auc_score(y, pa) - roc_auc_score(y, pb))
    rng = np.random.default_rng(seed)
    idx_mat = rng.integers(0, n, size=(n_resamples, n))
    deltas = []
    for b in range(n_resamples):
        yb = y[idx_mat[b]]
        if len(np.unique(yb)) >= 2:
            deltas.append(float(roc_auc_score(yb, pa[idx_mat[b]]) - roc_auc_score(yb, pb[idx_mat[b]])))
    arr = np.asarray(deltas, dtype=np.float64)
    lo, hi = np.percentile(arr, [2.5, 97.5])
    # Standard Phipson-Smyth two-sided bootstrap p-value (floor = 2 / (B + 1))
    count_le = int(np.sum(arr <= 0.0))
    count_ge = int(np.sum(arr >= 0.0))
    p_two = float(2.0 * (min(count_le, count_ge) + 1.0) / (len(arr) + 1.0))
    return {"delta": pt, "ci_lo": float(lo), "ci_hi": float(hi), "p_two_sided": min(1.0, p_two)}


def gpu_subject_cluster_bootstrap(
    subject_ids: np.ndarray,
    y_true: np.ndarray,
    probs: np.ndarray,
    *,
    n_resamples: int = 2000,
    seed: int = 42,
    threshold: float = 0.5,
    subject_thresholds: Optional[np.ndarray] = None,
) -> Dict[str, Tuple[float, float, float]]:
    """Vectorized 2,000-resample subject-cluster bootstrap 95% CIs (AUROC, AUPRC, BalAcc, Acc, Spec@80).

    Supports fold-specific nested thresholds `subject_thresholds` (zero OOF threshold leakage).
    """
    sids = np.asarray(subject_ids)
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probs, dtype=np.float64)

    uniq_sids, inv = np.unique(sids, return_inverse=True)
    n_subj = len(uniq_sids)
    subj_y = np.array([int(round(np.mean(y[inv == i]))) for i in range(n_subj)], dtype=int)
    subj_p = np.array([float(np.mean(p[inv == i])) for i in range(n_subj)], dtype=np.float64)
    if subject_thresholds is not None:
        st_raw = np.asarray(subject_thresholds, dtype=np.float64)
        subj_tau = (
            st_raw
            if len(st_raw) == n_subj
            else np.array([float(np.mean(st_raw[inv == i])) for i in range(n_subj)], dtype=np.float64)
        )
    else:
        subj_tau = np.full(n_subj, float(threshold), dtype=np.float64)

    rng = np.random.default_rng(seed)
    idx_mat = rng.integers(0, n_subj, size=(n_resamples, n_subj))

    if torch is not None and torch.cuda.is_available():
        device = torch.device("cuda")
        y_t = torch.tensor(subj_y, dtype=torch.float64, device=device)[idx_mat]
        p_t = torch.tensor(subj_p, dtype=torch.float64, device=device)[idx_mat]
        tau_t = torch.tensor(subj_tau, dtype=torch.float64, device=device)[idx_mat]
        pred_t = (p_t >= tau_t).to(torch.float64)
        acc_b = (pred_t == y_t).to(torch.float64).mean(dim=1).cpu().numpy()
        pos_mask = y_t == 1.0
        neg_mask = y_t == 0.0
        tpr_b = ((pred_t == 1.0) & pos_mask).to(torch.float64).sum(dim=1) / torch.clamp(pos_mask.to(torch.float64).sum(dim=1), min=1.0)
        tnr_b = ((pred_t == 0.0) & neg_mask).to(torch.float64).sum(dim=1) / torch.clamp(neg_mask.to(torch.float64).sum(dim=1), min=1.0)
        bal_b = (0.5 * (tpr_b + tnr_b)).cpu().numpy()
    else:
        y_m = subj_y[idx_mat]
        p_m = subj_p[idx_mat]
        tau_m = subj_tau[idx_mat]
        pred_m = (p_m >= tau_m).astype(int)
        acc_b = np.mean(pred_m == y_m, axis=1)
        pos_m = y_m == 1
        neg_m = y_m == 0
        tpr_b = np.sum((pred_m == 1) & pos_m, axis=1) / np.maximum(1, np.sum(pos_m, axis=1))
        tnr_b = np.sum((pred_m == 0) & neg_m, axis=1) / np.maximum(1, np.sum(neg_m, axis=1))
        bal_b = 0.5 * (tpr_b + tnr_b)

    auroc_b = np.empty(n_resamples, dtype=np.float64)
    auprc_b = np.empty(n_resamples, dtype=np.float64)
    spec80_b = np.empty(n_resamples, dtype=np.float64)
    for b in range(n_resamples):
        yb = subj_y[idx_mat[b]]
        pb = subj_p[idx_mat[b]]
        if len(np.unique(yb)) >= 2:
            auroc_b[b] = roc_auc_score(yb, pb)
            auprc_b[b] = average_precision_score(yb, pb)
            fpr, tpr, _ = roc_curve(yb, pb)
            valid_idx = np.where(tpr >= 0.80)[0]
            spec80_b[b] = float(1.0 - fpr[valid_idx[0]]) if valid_idx.size > 0 else 0.0
        else:
            auroc_b[b] = np.nan
            auprc_b[b] = np.nan
            spec80_b[b] = np.nan

    def summarize(pt: float, arr: np.ndarray) -> Tuple[float, float, float]:
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            return (pt, float("nan"), float("nan"))
        lo, hi = np.percentile(finite, [2.5, 97.5])
        return (float(pt), float(lo), float(hi))

    pt_auc = float(roc_auc_score(subj_y, subj_p)) if len(np.unique(subj_y)) >= 2 else float("nan")
    pt_auprc = float(average_precision_score(subj_y, subj_p)) if len(np.unique(subj_y)) >= 2 else float("nan")
    pt_pred = (subj_p >= subj_tau).astype(int)
    pt_acc = float(np.mean(pt_pred == subj_y))
    pt_bal = float(
        0.5 * (np.mean(pt_pred[subj_y == 1] == 1) + np.mean(pt_pred[subj_y == 0] == 0))
    ) if len(np.unique(subj_y)) >= 2 else float("nan")
    if len(np.unique(subj_y)) >= 2:
        fpr, tpr, _ = roc_curve(subj_y, subj_p)
        v_i = np.where(tpr >= 0.80)[0]
        pt_s80 = float(1.0 - fpr[v_i[0]]) if v_i.size > 0 else 0.0
    else:
        pt_s80 = float("nan")

    return {
        "auroc": summarize(pt_auc, auroc_b),
        "auprc": summarize(pt_auprc, auprc_b),
        "overall_accuracy": summarize(pt_acc, acc_b),
        "balanced_accuracy": summarize(pt_bal, bal_b),
        "spec_at_80_sens": summarize(pt_s80, spec80_b),
    }


def rubin_delta_shift_sensitivity(
    cif_probs: np.ndarray,
    missing_mask: np.ndarray,
    deltas: Tuple[float, ...] = (-1.0, -0.5, 0.0, 0.5, 1.0),
) -> Dict[str, np.ndarray]:
    """Rubin pattern-mixture delta-shift MNAR sensitivity on predicted CIF probabilities.

    Shifts log-odds of dementia CIF for subjects with missing modality pattern (`missing_mask=True`)
    by `delta`, leaving fully observed subjects unchanged (`delta=0` recovers original CIF).
    """
    p = np.clip(np.asarray(cif_probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    m = np.asarray(missing_mask, dtype=bool)
    logit = np.log(p / (1.0 - p))
    out: Dict[str, np.ndarray] = {}
    for d in deltas:
        shifted = logit.copy()
        shifted[m] = shifted[m] + float(d)
        key = "delta_0.00" if abs(float(d)) < 1e-12 else f"delta_{float(d):+.2f}"
        out[key] = 1.0 / (1.0 + np.exp(-shifted))
    return out


def competing_risk_bootstrap_ci(
    subject_ids: np.ndarray,
    times: np.ndarray,
    events: np.ndarray,
    cif_pred: np.ndarray,
    metric_fn: object,
    *,
    n_resamples: int = 1000,
    seed: int = 42,
) -> Dict[str, Tuple[float, float, float]]:
    """Subject-cluster 1,000-resample bootstrap 95% CIs for Paper #2 survival metrics."""
    sids = np.asarray(subject_ids)
    t = np.asarray(times, dtype=np.float64)
    d = np.asarray(events, dtype=np.int64)
    p = np.asarray(cif_pred, dtype=np.float64)
    uniq, inv = np.unique(sids, return_inverse=True)
    n_subj = len(uniq)
    if n_subj == 0:
        return {}

    # Map each subject to its row indices (fast cluster resampling even with repeat rows)
    buckets = [np.where(inv == i)[0] for i in range(n_subj)]
    point: Dict[str, float] = metric_fn(t, d, p)  # type: ignore[operator]
    samples: Dict[str, List[float]] = {k: [] for k in point}

    rng = np.random.default_rng(seed)
    for _ in range(n_resamples):
        chosen = rng.integers(0, n_subj, size=n_subj)
        idx = np.concatenate([buckets[c] for c in chosen])
        res = metric_fn(t[idx], d[idx], p[idx])  # type: ignore[operator]
        for k, v in res.items():
            if k in samples and np.isfinite(v):
                samples[k].append(float(v))

    out: Dict[str, Tuple[float, float, float]] = {}
    for k, pt in point.items():
        arr = np.asarray(samples[k], dtype=np.float64)
        if arr.size == 0:
            out[k] = (float(pt), float("nan"), float("nan"))
        else:
            lo, hi = np.percentile(arr, [2.5, 97.5])
            out[k] = (float(pt), float(lo), float(hi))
    return out
