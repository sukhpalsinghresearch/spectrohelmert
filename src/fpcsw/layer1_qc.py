"""FP-CSW Layer 1: Physics & Signal Quality Control Sentinels for Wearable Gait."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict

import numpy as np


@dataclass(frozen=True)
class GaitQCResult:
    """Layer-1 gait signal QC decision."""

    passed: bool
    gravity_norm_mps2: float
    gravity_ok: bool
    n_clean_strides: int
    strides_ok: bool
    nan_fraction: float
    nan_ok: bool
    akinesia_flag: bool
    voluntary_stop_flag: bool
    reason: str

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def run_gait_qc_sentinel(
    acc_mps2: np.ndarray,
    gyro_rads: np.ndarray,
    n_clean_strides: int,
    *,
    fs_hz: float = 100.0,
    nan_fraction: float = 0.0,
    gravity_bounds: tuple[float, float] = (9.0, 10.6),
    min_clean_strides: int = 5,
    max_nan_fraction: float = 0.15,
) -> GaitQCResult:
    """Enforce Paper #1 Layer-1 QC sentinel:

    - Gravity norm within [9.0, 10.6] m/s^2 (catches uncalibrated Dynaport g vs m/s^2 errors!)
    - >= 5 clean straight strides
    - Akinesia-vs-voluntary-stopping sentinel (T1_29): distinguishes high-frequency
      3-8 Hz trembling-in-place / akinetic freeze from quiet voluntary standing.
    """
    acc = np.asarray(acc_mps2, dtype=np.float64)
    gyro = np.asarray(gyro_rads, dtype=np.float64)
    if acc.ndim != 2 or acc.shape[1] != 3:
        raise ValueError(f"Expected acc shape (T, 3), got {acc.shape}")

    norms = np.linalg.norm(acc, axis=1)
    finite_norms = norms[np.isfinite(norms)]
    g_med = float(np.median(finite_norms)) if finite_norms.size > 0 else float("nan")
    gravity_ok = bool(np.isfinite(g_med) and gravity_bounds[0] <= g_med <= gravity_bounds[1])
    strides_ok = int(n_clean_strides) >= int(min_clean_strides)
    nan_ok = float(nan_fraction) <= float(max_nan_fraction)

    # Akinesia vs voluntary stopping sentinel (T1_29):
    # Low locomotion-band (0.5-3 Hz) power + elevated freeze-band (3-8 Hz) micro-tremor -> akinesia
    # Low power across both 0.5-3 Hz and 3-8 Hz + near-zero gyro -> voluntary stop
    vertical = acc[:, 0] - np.nanmean(acc[:, 0])
    vertical = np.nan_to_num(vertical, nan=0.0)
    freqs = np.fft.rfftfreq(len(vertical), d=1.0 / fs_hz)
    psd = (np.abs(np.fft.rfft(vertical)) ** 2) / max(1, len(vertical))
    loco_p = float(np.sum(psd[(freqs >= 0.5) & (freqs < 3.0)]))
    freeze_p = float(np.sum(psd[(freqs >= 3.0) & (freqs <= 8.0)]))
    gyro_rms = float(np.sqrt(np.nanmean(np.sum(np.nan_to_num(gyro) ** 2, axis=1))))

    freeze_index = freeze_p / (loco_p + 1e-12)
    low_motion = loco_p < 0.05 and gyro_rms < 0.08
    akinesia_flag = bool(low_motion and freeze_index > 2.5 and freeze_p > 1e-3)
    voluntary_stop_flag = bool(low_motion and not akinesia_flag)

    reasons = []
    if not gravity_ok:
        reasons.append(f"gravity_norm={g_med:.2f} outside {gravity_bounds}")
    if not strides_ok:
        reasons.append(f"clean_strides={n_clean_strides} < {min_clean_strides}")
    if not nan_ok:
        reasons.append(f"nan_fraction={nan_fraction:.3f} > {max_nan_fraction}")
    if voluntary_stop_flag:
        reasons.append("voluntary_stopping_bout")

    passed = gravity_ok and strides_ok and nan_ok and not voluntary_stop_flag
    return GaitQCResult(
        passed=passed,
        gravity_norm_mps2=g_med,
        gravity_ok=gravity_ok,
        n_clean_strides=int(n_clean_strides),
        strides_ok=strides_ok,
        nan_fraction=float(nan_fraction),
        nan_ok=nan_ok,
        akinesia_flag=akinesia_flag,
        voluntary_stop_flag=voluntary_stop_flag,
        reason="; ".join(reasons) if reasons else "OK",
    )


@dataclass(frozen=True)
class SurvivalCohortQCResult:
    """Layer-1 longitudinal dementia survival cohort QC decision (Paper #2)."""

    passed: bool
    n_subjects: int
    overlap_count: int
    times_valid: bool
    events_valid: bool
    mmse_range_ok: bool
    cdr_sb_range_ok: bool
    egfr_range_ok: bool
    structural_missing_sites: tuple[str, ...]
    missing_fraction_by_col: Dict[str, float]
    reason: str

    def to_dict(self) -> Dict[str, object]:
        out = asdict(self)
        out["structural_missing_sites"] = list(self.structural_missing_sites)
        return out


def run_survival_qc_sentinel(
    times: np.ndarray,
    events: np.ndarray,
    *,
    subject_splits: Dict[str, np.ndarray | list[str]] | None = None,
    mmse: np.ndarray | None = None,
    cdr_sb: np.ndarray | None = None,
    egfr: np.ndarray | None = None,
    site_columns: Dict[str, np.ndarray] | None = None,
) -> SurvivalCohortQCResult:
    """Layer-1 QC sentinel for Paper #2 competing-risk longitudinal cohorts.

    Allows structural modality missingness (e.g., absent eGFR in OASIS-3 or absent
    item-level FAQ in AIBL) because BornSurv-MPS analytically traces out missing sites,
    while strictly rejecting participant overlap, invalid event codes, negative times,
    or physiologically impossible biomarker ranges.
    """
    t = np.asarray(times, dtype=np.float64)
    d = np.asarray(events, dtype=np.int64)
    n = int(len(t))
    times_ok = bool(n > 0 and len(d) == n and np.all(np.isfinite(t)) and np.all(t >= 0.0))
    events_ok = bool(n > 0 and len(d) == n and np.all(np.isin(d, [0, 1, 2])))

    overlap = 0
    if subject_splits is not None:
        names = list(subject_splits.keys())
        sets = {k: set(map(str, subject_splits[k])) for k in names}
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                overlap += len(sets[names[i]] & sets[names[j]])

    def _range_ok(arr: np.ndarray | None, lo: float, hi: float) -> bool:
        if arr is None:
            return True
        a = np.asarray(arr, dtype=np.float64)
        fin = a[np.isfinite(a)]
        return bool(fin.size == 0 or (np.all(fin >= lo) and np.all(fin <= hi)))

    mmse_ok = _range_ok(mmse, 0.0, 30.0)
    cdr_ok = _range_ok(cdr_sb, 0.0, 18.0)
    egfr_ok = _range_ok(egfr, 1.0, 200.0)

    miss_fracs: Dict[str, float] = {}
    structural_missing: list[str] = []
    if site_columns is not None:
        for sname, sarr in site_columns.items():
            a = np.asarray(sarr, dtype=np.float64)
            if a.ndim == 1:
                row_miss = ~np.isfinite(a)
            else:
                row_miss = ~np.all(np.isfinite(a), axis=tuple(range(1, a.ndim)))
            frac = float(np.mean(row_miss)) if len(row_miss) > 0 else 1.0
            miss_fracs[sname] = frac
            if frac >= 0.999:
                structural_missing.append(sname)

    reasons = []
    if overlap > 0:
        reasons.append(f"subject_overlap={overlap}")
    if not times_ok:
        reasons.append("invalid_survival_times")
    if not events_ok:
        reasons.append("invalid_event_codes_expected_0_1_2")
    if not mmse_ok:
        reasons.append("mmse_outside_0_30")
    if not cdr_ok:
        reasons.append("cdr_sb_outside_0_18")
    if not egfr_ok:
        reasons.append("egfr_outside_1_200")

    passed = (overlap == 0) and times_ok and events_ok and mmse_ok and cdr_ok and egfr_ok
    return SurvivalCohortQCResult(
        passed=passed,
        n_subjects=n,
        overlap_count=int(overlap),
        times_valid=times_ok,
        events_valid=events_ok,
        mmse_range_ok=mmse_ok,
        cdr_sb_range_ok=cdr_ok,
        egfr_range_ok=egfr_ok,
        structural_missing_sites=tuple(sorted(structural_missing)),
        missing_fraction_by_col=miss_fracs,
        reason="; ".join(reasons) if reasons else "OK",
    )


@dataclass(frozen=True)
class EEGQCResult:
    """Layer-1 resting-EEG QC sentinel (Paper #3: Von Neumann entropy & channel integrity)."""

    passed: bool
    n_channels: int
    n_samples: int
    fs_hz: float
    nan_fraction: float
    flat_channels: tuple[str, ...]
    von_neumann_entropy: float
    von_neumann_norm: float
    entropy_ok: bool
    min_eigenvalue: float
    spd_ok: bool
    reason: str

    def to_dict(self) -> Dict[str, object]:
        out = asdict(self)
        out["flat_channels"] = list(self.flat_channels)
        return out


def compute_von_neumann_entropy_fp64(cov: np.ndarray, eps: float = 1e-12) -> tuple[float, float, float]:
    """Compute Von Neumann entropy S_vN(rho) = -sum lambda_k log(lambda_k) in fp64 CPU LAPACK.

    Normalizes cov -> density matrix rho = cov / tr(cov). Returns `(S_vN, S_vN / log(d), min_eig)`.
    """
    c = np.asarray(cov, dtype=np.float64)
    c = 0.5 * (c + c.T)
    evals = np.linalg.eigvalsh(c)
    min_eig = float(np.min(evals))
    pos = np.maximum(evals, 0.0)
    tr = float(np.sum(pos))
    if tr <= eps or c.shape[0] <= 1:
        return 0.0, 0.0, min_eig
    p = pos / tr
    nz = p[p > eps]
    s_vn = float(-np.sum(nz * np.log(nz)))
    s_norm = float(s_vn / np.log(float(c.shape[0])))
    return s_vn, s_norm, min_eig


def run_eeg_qc_sentinel(
    eeg_data: np.ndarray,
    ch_names: list[str] | tuple[str, ...],
    fs_hz: float,
    *,
    post_helmert_cov: np.ndarray | None = None,
    max_nan_fraction: float = 0.02,
    min_entropy_norm: float = 0.35,
    max_entropy_norm: float = 0.995,
    min_std_uv: float = 1e-4,
    max_flat_fraction: float = 0.15,
) -> EEGQCResult:
    """Layer-1 Paper #3 EEG sentinel checking finiteness, flat channels, SPD rank & S_vN.

    Low normalized Von Neumann entropy indicates single-channel/blink/electrode-bridge dominance;
    near-1.0 entropy indicates white-noise sensor disconnect.
    """
    x = np.asarray(eeg_data, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"Expected 2D EEG array (n_channels, n_samples), got {x.shape}")
    n_ch, n_samp = int(x.shape[0]), int(x.shape[1])
    nan_frac = float(np.mean(~np.isfinite(x))) if x.size > 0 else 1.0
    ch_list = list(ch_names) if len(ch_names) == n_ch else [f"ch{i}" for i in range(n_ch)]

    x_clean = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    stds = np.std(x_clean, axis=1)
    flat_chs = tuple(ch_list[i] for i in range(n_ch) if stds[i] < min_std_uv)
    flat_ok = (len(flat_chs) / max(1, n_ch)) <= max_flat_fraction

    if post_helmert_cov is not None:
        cov_use = np.asarray(post_helmert_cov, dtype=np.float64)
    else:
        xc = x_clean - np.mean(x_clean, axis=1, keepdims=True)
        cov_use = (xc @ xc.T) / max(1, n_samp - 1)
    s_vn, s_norm, min_eig = compute_von_neumann_entropy_fp64(cov_use)
    spd_ok = bool(np.isfinite(min_eig) and min_eig > 0.0)
    entropy_ok = bool(np.isfinite(s_norm) and min_entropy_norm <= s_norm <= max_entropy_norm)
    nan_ok = bool(nan_frac <= max_nan_fraction)
    fs_ok = bool(np.isfinite(fs_hz) and fs_hz > 0.0)

    reasons = []
    if not fs_ok:
        reasons.append(f"invalid_fs={fs_hz}")
    if not nan_ok:
        reasons.append(f"nan_fraction={nan_frac:.4f} > {max_nan_fraction}")
    if not flat_ok:
        reasons.append(f"flat_channels={len(flat_chs)}/{n_ch}")
    if post_helmert_cov is not None and not spd_ok:
        reasons.append(f"non_spd_min_eig={min_eig:.3e}")
    if not entropy_ok:
        reasons.append(f"von_neumann_norm={s_norm:.3f} outside [{min_entropy_norm}, {max_entropy_norm}]")

    passed = fs_ok and nan_ok and flat_ok and entropy_ok and (spd_ok if post_helmert_cov is not None else True)
    return EEGQCResult(
        passed=passed,
        n_channels=n_ch,
        n_samples=n_samp,
        fs_hz=float(fs_hz),
        nan_fraction=nan_frac,
        flat_channels=flat_chs,
        von_neumann_entropy=s_vn,
        von_neumann_norm=s_norm,
        entropy_ok=entropy_ok,
        min_eigenvalue=min_eig,
        spd_ok=spd_ok,
        reason="; ".join(reasons) if reasons else "OK",
    )
