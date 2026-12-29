"""Paper #3 v5 (JNE) Real-Data Upgrades — Executes ALL 4 Locally Available Upgrades!

Saves strictly to `results/paper3_pd_eeg/v5/` (leaves v3 and v4 100% untouched!):
  1. RAW UNM `ds003490` EO Waveform Re-Run (ALL 75 sessions, local .set/.fdt!):
       - v3 independent-epoch common-phase 200-surrogate Two-Bound attribution
       - BOTH CAR monopolar AND Hjorth surface-Laplacian M1 (`C3/C4` - 4 nearest neighbors)
       - TRUE bin-wise coherency-normalized Nolte (2008) PSI vs old RMS-normalized proxy
  2. UNM Paired `ON <-> OFF` Test-Retest Reliability `ICC(2,1)` (n=25 PD, 1 week apart):
       - EO & EC spectral biomarkers (`ApExp`, `ApOff`, `Theta`, `Alpha`, `Low-Beta`, `High-Beta`)
       - `SpectroHelmert` P1/P2/P3 model probabilities
  3. Sex-Stratified Calibration & 4-Group `(label x sex)` Mondrian CV+ Fairness Audit (Iowa N=149)
  4. Independent SciPy Nonlinear Least-Squares `1/f + Multi-Gaussian Peaks` vs `AnalyticDiffFOOOF`
     (Iowa N=149, diagnosing the flat Iowa HC age slope vs Leroy 2025 `-0.0035/yr`)
"""

from __future__ import annotations

import json
import pathlib
import pickle
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import scipy.io as sio
from scipy import optimize, signal, stats
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src"))

from papers.paper3_pd_eeg.preprocessing_csd import compute_surrogate_corrected_attribution_fp64  # noqa: E402

RAW_UNM = REPO_ROOT / "work_local" / "raw_data" / "paper3_pd_eeg" / "ds003490"
CKPT_DIR = REPO_ROOT / "checkpoints" / "paper3_pd_eeg"
V3_DIR = REPO_ROOT / "results" / "paper3_pd_eeg" / "v3"
OUT_V5 = REPO_ROOT / "results" / "paper3_pd_eeg" / "v5"
OUT_V5.mkdir(parents=True, exist_ok=True)


def _icc_2_1(x: np.ndarray, y: np.ndarray, n_boot: int = 1000, seed: int = 42) -> Dict[str, float]:
    """Two-way random, single-measures absolute-agreement ICC(2,1) + bootstrap 95% CI."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)

    def _calc(a: np.ndarray, b: np.ndarray) -> float:
        m = np.column_stack([a, b])
        k = 2.0
        nn = float(len(a))
        gm = m.mean()
        rm = m.mean(axis=1)
        cm = m.mean(axis=0)
        ssr = k * np.sum((rm - gm) ** 2)
        ssc = nn * np.sum((cm - gm) ** 2)
        sst = np.sum((m - gm) ** 2)
        sse = max(0.0, sst - ssr - ssc)
        msr = ssr / max(nn - 1.0, 1.0)
        msc = ssc / (k - 1.0)
        mse = sse / max((nn - 1.0) * (k - 1.0), 1.0)
        denom = msr + (k - 1.0) * mse + (k / nn) * (msc - mse)
        return float((msr - mse) / denom) if abs(denom) > 1e-12 else 0.0

    pt = _calc(x, y)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots.append(_calc(x[idx], y[idx]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"n": int(n), "icc": pt, "ci_lo": float(lo), "ci_hi": float(hi)}


def _true_binwise_coherency_psi(
    eeg_3d: np.ndarray, acc_3d: np.ndarray, fs_hz: float, f_lo: float = 4.0, f_hi: float = 8.0
) -> np.ndarray:
    """True Nolte (2008) PSI normalized by bin-wise coherency sqrt(S_xx(f) * S_aa(f))."""
    n_ep, C, T_ep = eeg_3d.shape
    nperseg = min(T_ep, int(round(2.0 * fs_hz)))
    step = max(1, nperseg // 2)
    starts = list(range(0, T_ep - nperseg + 1, step))
    win = np.hanning(nperseg)
    freqs = np.fft.rfftfreq(nperseg, d=1.0 / fs_hz)
    bm = np.where((freqs >= f_lo) & (freqs <= f_hi))[0]
    if len(bm) < 2:
        return np.zeros(C, dtype=np.float64)

    segs_x, segs_a = [], []
    for e in range(n_ep):
        for s0 in starts:
            sx = eeg_3d[e, :, s0 : s0 + nperseg]
            sa = acc_3d[e, :, s0 : s0 + nperseg]
            segs_x.append((sx - sx.mean(axis=1, keepdims=True)) * win[None, :])
            segs_a.append((sa - sa.mean(axis=1, keepdims=True)) * win[None, :])
    Zx = np.fft.rfft(np.stack(segs_x, axis=0), axis=2)[:, :, bm]  # (M, C, Fb)
    Za = np.fft.rfft(np.stack(segs_a, axis=0), axis=2)[:, :, bm]  # (M, 3, Fb)

    S_xx = np.maximum(np.mean(np.abs(Zx) ** 2, axis=0), 1e-24)  # (C, Fb)
    S_aa = np.maximum(np.mean(np.abs(Za) ** 2, axis=0), 1e-24)  # (3, Fb)
    S_xa = np.einsum("mcf,mkf->ckf", Zx, Za.conj()) / float(Zx.shape[0])  # (C, 3, Fb)
    # True complex coherency
    Coh = S_xa / np.sqrt(S_xx[:, None, :] * S_aa[None, :, :])
    psi = np.imag(np.sum(np.conj(Coh[:, :, :-1]) * Coh[:, :, 1:], axis=(1, 2))) / float(Coh.shape[1])
    return psi.astype(np.float64)


def _read_unm_set_fdt(bids_sub: str, session: str) -> Tuple[np.ndarray, np.ndarray, List[str], float]:
    """Read local EEGLAB .set/.fdt pair cleanly with scipy.io.loadmat + np.fromfile."""
    base = RAW_UNM / bids_sub / session / "eeg"
    set_p = base / f"{bids_sub}_{session}_task-Rest_eeg.set"
    fdt_p = base / f"{bids_sub}_{session}_task-Rest_eeg.fdt"
    m = sio.loadmat(str(set_p), squeeze_me=True, struct_as_record=False)
    eeg = m["EEG"] if "EEG" in m else m
    fs = float(getattr(eeg, "srate", m.get("srate", 500.0)))
    nbchan = int(getattr(eeg, "nbchan", m.get("nbchan")))
    pnts = int(getattr(eeg, "pnts", m.get("pnts")))
    cl = getattr(eeg, "chanlocs", m.get("chanlocs"))
    ch_names = [str(c.labels).strip() for c in cl]
    raw = np.fromfile(str(fdt_p), dtype="<f4").reshape((pnts, nbchan)).T.astype(np.float64)

    # Split EEG (exclude VEOG, X, Y, Z) and 3-axis accelerometer (X, Y, Z)
    ch_up = [c.upper() for c in ch_names]
    acc_idx = [ch_up.index(ax) for ax in ("X", "Y", "Z")]
    eeg_idx = [i for i, cu in enumerate(ch_up) if cu not in ("VEOG", "HEOG", "EOG", "X", "Y", "Z")]
    return raw[eeg_idx], raw[acc_idx], [ch_names[i] for i in eeg_idx], fs


def _extract_eo_epochs(
    eeg: np.ndarray, acc: np.ndarray, fs: float, intervals: List[List[float]], trim_s: float = 1.0, ep_s: float = 4.0
) -> Tuple[np.ndarray, np.ndarray]:
    """Filter strictly inside each contiguous EO interval, trim boundaries, slice 4 s epochs."""
    nyq = 0.5 * fs
    sos_eeg = signal.butter(4, [1.0 / nyq, 48.0 / nyq], btype="bandpass", output="sos")
    sos_acc = signal.butter(4, [1.0 / nyq, 45.0 / nyq], btype="bandpass", output="sos")
    b_n, a_n = signal.iirnotch(60.0 / nyq, Q=30.0)

    # Downsample 500 -> 250 Hz (factor 2 anti-aliased) for fast exact 2-45 Hz FFT
    fs_out = 250.0
    ep_len = int(round(ep_s * fs_out))
    eeg_eps, acc_eps = [], []
    for t0, t1 in intervals:
        i0, i1 = max(0, int(round(t0 * fs))), min(eeg.shape[1], int(round(t1 * fs)))
        if i1 - i0 < int(round((ep_s + 2 * trim_s) * fs)):
            continue
        xe = eeg[:, i0:i1] - eeg[:, i0:i1].mean(axis=1, keepdims=True)
        xa = acc[:, i0:i1] - acc[:, i0:i1].mean(axis=1, keepdims=True)
        xe = signal.sosfiltfilt(sos_eeg, xe, axis=1)
        xe = signal.filtfilt(b_n, a_n, xe, axis=1)
        xa = signal.sosfiltfilt(sos_acc, xa, axis=1)
        tr = int(round(trim_s * fs))
        xe = xe[:, tr : xe.shape[1] - tr]
        xa = xa[:, tr : xa.shape[1] - tr]
        xe = signal.resample_poly(xe, 1, 2, axis=1)
        xa = signal.resample_poly(xa, 1, 2, axis=1)
        n_ep = xe.shape[1] // ep_len
        for k in range(n_ep):
            eeg_eps.append(xe[:, k * ep_len : (k + 1) * ep_len])
            acc_eps.append(xa[:, k * ep_len : (k + 1) * ep_len])
    return np.stack(eeg_eps, axis=0), np.stack(acc_eps, axis=0)


def _hjorth_m1(eeg_3d: np.ndarray, ch_names: List[str], side: str) -> np.ndarray:
    """Compute surface-Laplacian Hjorth derivation on C3 and C4 (4-nearest neighbors)."""
    cu = [c.upper() for c in ch_names]

    def _lap(center: str, nbrs: List[str]) -> np.ndarray:
        ci = cu.index(center)
        ni = [cu.index(nb) for nb in nbrs if nb in cu]
        return eeg_3d[:, ci, :] - np.mean(eeg_3d[:, ni, :], axis=1)

    c3_lap = _lap("C3", ["FC3", "CP3", "C1", "C5"])
    c4_lap = _lap("C4", ["FC4", "CP4", "C2", "C6"])
    # Return [contra, ipsi] order
    if str(side).upper().startswith("L"):
        return np.stack([c4_lap, c3_lap], axis=1)
    return np.stack([c3_lap, c4_lap], axis=1)


def step1_raw_unm_v3_surrogates() -> Dict[str, Any]:
    print("=== Step 1: Raw UNM ds003490 (75 sessions) v3 Epoch-Common-Phase 200-Surrogates + Hjorth + Bin-wise PSI ===")
    t0 = time.time()
    df_unm = pd.read_csv(CKPT_DIR / "v2_manifest_unm.csv")
    rows = []
    for idx, r in df_unm.iterrows():
        sub, ses = str(r["bids_sub"]), str(r["session"])
        side = str(r["accel_hand_side"])
        intervals = json.loads(str(r["eo_intervals_json"]))
        eeg, acc, ch_names, fs = _read_unm_set_fdt(sub, ses)
        eeg_3d, acc_3d = _extract_eo_epochs(eeg, acc, fs, intervals, trim_s=1.0, ep_s=4.0)
        # Common-average reference for monopolar derivation
        eeg_car = eeg_3d - np.mean(eeg_3d, axis=1, keepdims=True)
        # (a) CAR 200-surrogate v3 attribution
        attr_car = compute_surrogate_corrected_attribution_fp64(
            eeg_car, acc_3d, fs_hz=250.0, ch_names=ch_names, accel_hand_side=side,
            n_surrogates=200, target_band=(4.0, 8.0), seed=100 + idx,
        )
        # (b) Hjorth Laplacian M1 (contra, ipsi) 200-surrogate v3 attribution
        m1_lap = _hjorth_m1(eeg_3d, ch_names, side)
        attr_lap = compute_surrogate_corrected_attribution_fp64(
            m1_lap, acc_3d, fs_hz=250.0, ch_names=["C_contra", "C_ipsi"], accel_hand_side="L",
            n_surrogates=200, target_band=(4.0, 8.0), seed=500 + idx,
        )
        # True bin-wise coherency-normalized Nolte (2008) PSI
        psi_car = _true_binwise_coherency_psi(eeg_car, acc_3d, 250.0, 4.0, 8.0)
        psi_lap = _true_binwise_coherency_psi(m1_lap, acc_3d, 250.0, 4.0, 8.0)
        cu = [c.upper() for c in ch_names]
        contra_nms = ("C4", "CP4", "FC4") if side.upper().startswith("L") else ("C3", "CP3", "FC3")
        ipsi_nms = ("C3", "CP3", "FC3") if side.upper().startswith("L") else ("C4", "CP4", "FC4")
        c_idx = [cu.index(c) for c in contra_nms if c in cu]
        i_idx = [cu.index(c) for c in ipsi_nms if c in cu]
        m_idx = [cu.index(c) for c in ("TP9", "TP10") if c in cu]
        o_idx = [cu.index(c) for c in ("O1", "O2", "OZ", "POZ") if c in cu]

        # Extract scalar excess from v3 helper output (check exact keys once!)
        if idx == 0:
            print("  attr_car keys:", sorted(attr_car.keys()))

        rows.append({
            "bids_sub": sub,
            "session": ses,
            "med_state": str(r["med_state"]),
            "tremor_stratum": str(r["tremor_stratum"]),
            "accel_snr_4_8_db": float(r["accel_snr_4_8_db"]),
            "n_eo_epochs": int(eeg_3d.shape[0]),
            "contra_m1_wf_excess": float(attr_car["m1_excess_full"]),
            "contra_m1_zl_excess": float(attr_car["m1_excess_zerolag"]),
            "ipsi_m1_wf_excess": float(attr_car["ipsi_m1_excess_full"]),
            "tp9_tp10_wf_excess": float(attr_car["tp9_tp10_excess_full"]),
            "occ_wf_excess": float(attr_car["occ_excess_full"]),
            "contra_m1_p_wf": float(attr_car["m1_p_full"]),
            "hjorth_contra_wf_excess": float(attr_lap["per_channel_excess_full"][0]),
            "hjorth_ipsi_wf_excess": float(attr_lap["per_channel_excess_full"][1]),
            "psi_binwise_contra": float(np.mean(psi_car[c_idx])),
            "psi_binwise_ipsi": float(np.mean(psi_car[i_idx])),
            "psi_binwise_tp": float(np.mean(psi_car[m_idx])) if m_idx else 0.0,
            "psi_binwise_occ": float(np.mean(psi_car[o_idx])) if o_idx else 0.0,
            "psi_binwise_hjorth_contra": float(psi_lap[0]),
            "psi_binwise_hjorth_ipsi": float(psi_lap[1]),
            "psi_rms_proxy_contra": float(attr_car["m1_psi_signed"]),
        })
        if (idx + 1) % 25 == 0 or idx == len(df_unm) - 1:
            print(f"  processed {idx+1}/{len(df_unm)} UNM sessions ({time.time()-t0:.1f}s)")

    df_out = pd.DataFrame(rows)
    # Summarize by stratum (and excl. 3 outliers)
    excl = {("sub-022", "ON"), ("sub-012", "OFF"), ("sub-036", "HC")}
    summary = {}
    for st in ("HC", "PD_NonTremulous", "PD_RestTremor+"):
        sub_df = df_out[df_out["tremor_stratum"] == st]
        ex_df = sub_df[~sub_df.apply(lambda x: (x["bids_sub"], x["med_state"]) in excl, axis=1)]
        summary[st] = {
            "n": int(len(sub_df)),
            "contra_m1_mean": float(sub_df["contra_m1_wf_excess"].mean()),
            "contra_m1_median": float(sub_df["contra_m1_wf_excess"].median()),
            "contra_m1_zl_mean": float(sub_df["contra_m1_zl_excess"].mean()),
            "ipsi_m1_mean": float(sub_df["ipsi_m1_wf_excess"].mean()),
            "ipsi_m1_median": float(sub_df["ipsi_m1_wf_excess"].median()),
            "tp9_tp10_mean": float(sub_df["tp9_tp10_wf_excess"].mean()),
            "occ_mean": float(sub_df["occ_wf_excess"].mean()),
            "contra_m1_p_lt_005_rate": float((sub_df["contra_m1_p_wf"] < 0.05).mean()),
            "contra_m1_p_lt_005_n": int((sub_df["contra_m1_p_wf"] < 0.05).sum()),
            "hjorth_contra_mean": float(sub_df["hjorth_contra_wf_excess"].mean()),
            "hjorth_ipsi_mean": float(sub_df["hjorth_ipsi_wf_excess"].mean()),
            "psi_binwise_contra_mean": float(sub_df["psi_binwise_contra"].mean()),
            "psi_binwise_ipsi_mean": float(sub_df["psi_binwise_ipsi"].mean()),
            "psi_binwise_hjorth_contra_mean": float(sub_df["psi_binwise_hjorth_contra"].mean()),
            "psi_rms_proxy_contra_mean": float(sub_df["psi_rms_proxy_contra"].mean()),
            "excl_3_n": int(len(ex_df)),
            "excl_3_contra_m1_mean": float(ex_df["contra_m1_wf_excess"].mean()),
            "excl_3_ipsi_m1_mean": float(ex_df["ipsi_m1_wf_excess"].mean()),
            "excl_3_hjorth_contra_mean": float(ex_df["hjorth_contra_wf_excess"].mean()),
        }
    return {"summary": summary, "per_session": rows, "elapsed_s": round(time.time() - t0, 1)}


def step2_paired_on_off_icc() -> Dict[str, Any]:
    print("=== Step 2: UNM Paired ON <-> OFF Test-Retest ICC(2,1) (n=25 PD, 1 week apart) ===")
    df_unm = pd.read_csv(CKPT_DIR / "v2_manifest_unm.csv")
    sh = json.loads((V3_DIR / "v3_spectrohelmert_and_fpcsw.json").read_text())
    out: Dict[str, Any] = {"spectral_eo": {}, "spectral_ec": {}, "model_probs_eo": {}, "model_probs_ec": {}}

    # Pair indices for PD subjects ON vs OFF
    pd_on = df_unm[(df_unm["label"] == 1) & (df_unm["med_state"] == "ON")].sort_values("bids_sub")
    pd_off = df_unm[(df_unm["label"] == 1) & (df_unm["med_state"] == "OFF")].sort_values("bids_sub")
    assert list(pd_on["bids_sub"]) == list(pd_off["bids_sub"]), "ON/OFF mismatch"
    idx_on = pd_on.index.to_numpy()
    idx_off = pd_off.index.to_numpy()

    for state_tag, pkl_name in (("spectral_eo", "v2_features_unm_EO_P1.pkl"), ("spectral_ec", "v2_features_unm_EC_P1.pkl")):
        with open(CKPT_DIR / pkl_name, "rb") as f:
            feats = pickle.load(f)
        for fk, flbl in (("ap_exp", "ApExp (1/f slope)"), ("ap_off_raw", "ApOff (raw)"),
                         ("peak_pow_theta", "Theta Peak"), ("peak_pow_alpha", "Alpha Peak"),
                         ("peak_pow_low_beta", "Low-Beta Peak"), ("peak_pow_high_beta", "High-Beta Peak")):
            vals = np.array([float(np.mean(it["fooof"][fk])) for it in feats], dtype=np.float64)
            out[state_tag][flbl] = _icc_2_1(vals[idx_on], vals[idx_off], n_boot=1000, seed=42)
            print(f"  {state_tag} | {flbl:20s}: ICC={out[state_tag][flbl]['icc']:.3f} [{out[state_tag][flbl]['ci_lo']:.3f}, {out[state_tag][flbl]['ci_hi']:.3f}]")
        # Channel-wise median ICC(2,1) for scalp-centered ApOff(c) (mean across channels is identically 0!)
        mat_off = np.stack([np.asarray(it["fooof"]["ap_off_centered"], dtype=np.float64) for it in feats], axis=0)
        ch_iccs = [_icc_2_1(mat_off[idx_on, c], mat_off[idx_off, c], n_boot=100, seed=42 + c)["icc"] for c in range(mat_off.shape[1])]
        out[state_tag]["ApOff(c) ch-med"] = {
            "n": int(len(idx_on)), "icc": float(np.median(ch_iccs)),
            "ci_lo": float(np.percentile(ch_iccs, 25)), "ci_hi": float(np.percentile(ch_iccs, 75)),
            "note": "median [IQR] across 61 channels",
        }
        print(f"  {state_tag} | {'ApOff(c) ch-med':20s}: ICC={np.median(ch_iccs):.3f} [IQR {np.percentile(ch_iccs,25):.3f}, {np.percentile(ch_iccs,75):.3f}]")

    # Model probability ON<->OFF ICC across P1/P2/P3
    for arm in ("P1", "P2", "P3"):
        eq = sh[arm]["fusion_modes"]["v3_equal_z_50_50"]
        peo = np.asarray(eq["unm_eo_probs"], dtype=np.float64)
        pec = np.asarray(eq["unm_ec_probs"], dtype=np.float64)
        out["model_probs_eo"][arm] = _icc_2_1(peo[idx_on], peo[idx_off], seed=42)
        out["model_probs_ec"][arm] = _icc_2_1(pec[idx_on], pec[idx_off], seed=42)
        print(f"  {arm} SpectroHelmert prob ON<->OFF: EO ICC={out['model_probs_eo'][arm]['icc']:.3f} [{out['model_probs_eo'][arm]['ci_lo']:.3f},{out['model_probs_eo'][arm]['ci_hi']:.3f}], EC ICC={out['model_probs_ec'][arm]['icc']:.3f} [{out['model_probs_ec'][arm]['ci_lo']:.3f},{out['model_probs_ec'][arm]['ci_hi']:.3f}]")
    return out


def step3_sex_stratified_calibration() -> Dict[str, Any]:
    print("=== Step 3: Sex-Stratified Calibration & (Label x Sex) Mondrian Conformal Audit (Iowa N=149) ===")
    df_i = pd.read_csv(CKPT_DIR / "v2_manifest_iowa.csv")
    y = df_i["label"].to_numpy(dtype=int)
    sex = df_i["sex"].astype(str).str.upper().str[0].to_numpy()
    folds = df_i["fold"].to_numpy(dtype=int) if "fold" in df_i.columns else np.arange(len(y)) % 8
    sh = json.loads((V3_DIR / "v3_spectrohelmert_and_fpcsw.json").read_text())

    def _ece(yt: np.ndarray, pp: np.ndarray, bins: int = 10) -> float:
        edges = np.linspace(0.0, 1.0, bins + 1)
        tot = 0.0
        for b in range(bins):
            m = (pp >= edges[b]) & (pp < edges[b + 1] if b < bins - 1 else pp <= edges[b + 1])
            if np.any(m):
                tot += (np.sum(m) / len(yt)) * abs(float(np.mean(yt[m])) - float(np.mean(pp[m])))
        return float(tot)

    def _brier(yt: np.ndarray, pp: np.ndarray) -> float:
        return float(np.mean((yt - pp) ** 2))

    out: Dict[str, Any] = {}
    for arm in ("P1", "P2", "P3"):
        p_raw = np.clip(np.asarray(sh[arm]["fusion_modes"]["v3_equal_z_50_50"]["oof_probs"], dtype=np.float64), 1e-6, 1 - 1e-6)
        # Nested out-of-fold per-sex Platt temperature/bias (zero leakage!)
        logits = np.log(p_raw / (1.0 - p_raw))
        p_sexcal = np.zeros_like(p_raw)
        thr_sex = np.full_like(p_raw, 0.5)
        for k in np.unique(folds):
            tr, va = folds != k, folds == k
            for sx in ("F", "M"):
                tr_s = tr & (sex == sx)
                va_s = va & (sex == sx)
                if np.sum(tr_s) < 10 or len(np.unique(y[tr_s])) < 2:
                    p_sexcal[va_s] = p_raw[va_s]
                    continue

                def _nll(params):
                    t_inv, b = params
                    z = np.clip(logits[tr_s] * t_inv + b, -15, 15)
                    q = 1.0 / (1.0 + np.exp(-z))
                    return -np.mean(y[tr_s] * np.log(q + 1e-9) + (1 - y[tr_s]) * np.log(1 - q + 1e-9))

                # Clamp temperature T >= 1.0 -> t_inv <= 1.0
                res = optimize.minimize(_nll, x0=[1.0, 0.0], bounds=[(0.2, 1.0), (-1.5, 1.5)], method="L-BFGS-B")
                t_inv, b = res.x
                p_sexcal[va_s] = 1.0 / (1.0 + np.exp(-np.clip(logits[va_s] * t_inv + b, -15, 15)))
                # Optimal Youden threshold on training fold of same sex
                ts = np.linspace(0.30, 0.70, 41)
                best_t, best_ba = 0.5, -1.0
                qtr = 1.0 / (1.0 + np.exp(-np.clip(logits[tr_s] * t_inv + b, -15, 15)))
                for tt in ts:
                    ba = balanced_accuracy_score(y[tr_s], (qtr >= tt).astype(int))
                    if ba > best_ba:
                        best_ba, best_t = ba, float(tt)
                thr_sex[va_s] = best_t

        # 4-group (label x sex) Mondrian OOF split-conformal at alpha=0.15
        alpha = 0.15
        cov_raw, cov_sex = np.zeros(len(y), dtype=bool), np.zeros(len(y), dtype=bool)
        acc_f, acc_m = [], []
        for i in range(len(y)):
            # Fold-disjoint calibration pool
            pool = (folds != folds[i]) & (y == y[i])
            s_pool = 1.0 - np.where(y[pool] == 1, p_raw[pool], 1.0 - p_raw[pool])
            s_i = 1.0 - (p_raw[i] if y[i] == 1 else 1.0 - p_raw[i])
            pval_base = (np.sum(s_pool >= s_i) + 1.0) / (len(s_pool) + 1.0)
            cov_raw[i] = pval_base > alpha

            pool_s = (folds != folds[i]) & (y == y[i]) & (sex == sex[i])
            s_pools = 1.0 - np.where(y[pool_s] == 1, p_sexcal[pool_s], 1.0 - p_sexcal[pool_s])
            s_is = 1.0 - (p_sexcal[i] if y[i] == 1 else 1.0 - p_sexcal[i])
            pval_sx = (np.sum(s_pools >= s_is) + 1.0) / (len(s_pools) + 1.0)
            cov_sex[i] = pval_sx > alpha

        mf, mm = sex == "F", sex == "M"
        out[arm] = {
            "female_n": int(mf.sum()),
            "male_n": int(mm.sum()),
            "base": {
                "f_auroc": float(roc_auc_score(y[mf], p_raw[mf])),
                "m_auroc": float(roc_auc_score(y[mm], p_raw[mm])),
                "f_bal": float(balanced_accuracy_score(y[mf], (p_raw[mf] >= 0.5).astype(int))),
                "m_bal": float(balanced_accuracy_score(y[mm], (p_raw[mm] >= 0.5).astype(int))),
                "f_brier": _brier(y[mf], p_raw[mf]),
                "m_brier": _brier(y[mm], p_raw[mm]),
                "f_ece": _ece(y[mf], p_raw[mf]),
                "m_ece": _ece(y[mm], p_raw[mm]),
                "f_cov_a15": float(cov_raw[mf].mean()),
                "m_cov_a15": float(cov_raw[mm].mean()),
            },
            "sex_cal_mondrian": {
                "f_auroc": float(roc_auc_score(y[mf], p_sexcal[mf])),
                "m_auroc": float(roc_auc_score(y[mm], p_sexcal[mm])),
                "f_bal_thr05": float(balanced_accuracy_score(y[mf], (p_sexcal[mf] >= 0.5).astype(int))),
                "m_bal_thr05": float(balanced_accuracy_score(y[mm], (p_sexcal[mm] >= 0.5).astype(int))),
                "f_bal_youden": float(balanced_accuracy_score(y[mf], (p_sexcal[mf] >= thr_sex[mf]).astype(int))),
                "m_bal_youden": float(balanced_accuracy_score(y[mm], (p_sexcal[mm] >= thr_sex[mm]).astype(int))),
                "f_brier": _brier(y[mf], p_sexcal[mf]),
                "m_brier": _brier(y[mm], p_sexcal[mm]),
                "f_ece": _ece(y[mf], p_sexcal[mf]),
                "m_ece": _ece(y[mm], p_sexcal[mm]),
                "f_cov_a15": float(cov_sex[mf].mean()),
                "m_cov_a15": float(cov_sex[mm].mean()),
            },
        }
        b = out[arm]["base"]
        sc = out[arm]["sex_cal_mondrian"]
        print(f"  {arm} | Base F/M Bal={b['f_bal']:.3f}/{b['m_bal']:.3f} Brier={b['f_brier']:.3f}/{b['m_brier']:.3f} Cov={b['f_cov_a15']:.2f}/{b['m_cov_a15']:.2f} "
              f"-> SexCal F/M Bal(0.5)={sc['f_bal_thr05']:.3f}/{sc['m_bal_thr05']:.3f} Brier={sc['f_brier']:.3f}/{sc['m_brier']:.3f} Cov={sc['f_cov_a15']:.2f}/{sc['m_cov_a15']:.2f}")
    return out


def step4_scipy_aperiodic_validation() -> Dict[str, Any]:
    print("=== Step 4: Independent SciPy Joint (1/f + 2-Gaussian) vs AnalyticDiffFOOOF (Iowa N=149) ===")
    with open(CKPT_DIR / "v2_features_iowa_EO_P1.pkl", "rb") as f:
        fi = pickle.load(f)
    df_i = pd.read_csv(CKPT_DIR / "v2_manifest_iowa.csv")
    ages = df_i["age"].to_numpy(dtype=np.float64)
    y = df_i["label"].to_numpy(dtype=int)

    freqs = np.asarray(fi[0]["freqs"], dtype=np.float64)
    log_f = np.log10(freqs)

    def _model_2g(f, b, chi, a1, c1, w1, a2, c2, w2):
        ap = b - chi * np.log10(f)
        g1 = a1 * np.exp(-0.5 * ((f - c1) / w1) ** 2)
        g2 = a2 * np.exp(-0.5 * ((f - c2) / w2) ** 2)
        return ap + g1 + g2

    ap_exp_ours, ap_off_ours = [], []
    ap_exp_ref, ap_off_ref, r2_ref = [], [], []
    for it in fi:
        psd_m = np.mean(np.asarray(it["log_psd_61"], dtype=np.float64), axis=0)
        ap_exp_ours.append(float(np.mean(it["fooof"]["ap_exp"])))
        ap_off_ours.append(float(np.mean(it["fooof"]["ap_off_raw"])))
        p0 = [float(psd_m[0] + 0.5), 1.0, 0.4, 9.5, 1.8, 0.2, 20.0, 3.5]
        lo = [-15.0, 0.1, 0.0, 5.0, 0.5, 0.0, 13.0, 1.0]
        hi = [15.0, 4.0, 2.5, 14.0, 5.0, 2.0, 35.0, 8.0]
        try:
            popt, _ = optimize.curve_fit(_model_2g, freqs, psd_m, p0=p0, bounds=(lo, hi), maxfev=5000)
            pred = _model_2g(freqs, *popt)
            ss_res = np.sum((psd_m - pred) ** 2)
            ss_tot = np.sum((psd_m - psd_m.mean()) ** 2)
            ap_off_ref.append(float(popt[0]))
            ap_exp_ref.append(float(popt[1]))
            r2_ref.append(float(1.0 - ss_res / max(ss_tot, 1e-12)))
        except Exception:
            ap_off_ref.append(np.nan)
            ap_exp_ref.append(np.nan)
            r2_ref.append(np.nan)

    eo, er = np.asarray(ap_exp_ours), np.asarray(ap_exp_ref)
    oo, orf = np.asarray(ap_off_ours), np.asarray(ap_off_ref)
    ok = np.isfinite(er) & np.isfinite(orf)
    hc = ok & (y == 0) & np.isfinite(ages)
    pd_m = ok & (y == 1) & np.isfinite(ages)

    lr_hc_ref = stats.linregress(ages[hc], er[hc])
    lr_hc_ours = stats.linregress(ages[hc], eo[hc])
    lr_all_ref = stats.linregress(ages[ok], er[ok])
    res = {
        "n_valid": int(ok.sum()),
        "r2_ref_median": float(np.nanmedian(r2_ref)),
        "apexp_pearson_r": float(stats.pearsonr(eo[ok], er[ok])[0]),
        "apexp_spearman_rho": float(stats.spearmanr(eo[ok], er[ok])[0]),
        "apexp_mae": float(np.mean(np.abs(eo[ok] - er[ok]))),
        "apoff_pearson_r": float(stats.pearsonr(oo[ok], orf[ok])[0]),
        "apoff_spearman_rho": float(stats.spearmanr(oo[ok], orf[ok])[0]),
        "apexp_ours_mean": float(np.mean(eo[ok])),
        "apexp_ref_mean": float(np.mean(er[ok])),
        "hc_n": int(hc.sum()),
        "hc_age_span_yr": float(np.ptp(ages[hc])),
        "hc_age_sd_yr": float(np.std(ages[hc], ddof=1)),
        "hc_slope_ours_per_yr": float(lr_hc_ours.slope),
        "hc_slope_ours_p": float(lr_hc_ours.pvalue),
        "hc_slope_ref_per_yr": float(lr_hc_ref.slope),
        "hc_slope_ref_p": float(lr_hc_ref.pvalue),
        "all_slope_ref_per_yr": float(lr_all_ref.slope),
        "all_slope_ref_p": float(lr_all_ref.pvalue),
        "leroy_2025_ref_slope": -0.0035,
    }
    print(f"  ApExp r={res['apexp_pearson_r']:.3f} rho={res['apexp_spearman_rho']:.3f} MAE={res['apexp_mae']:.3f} (ours {res['apexp_ours_mean']:.3f} vs ref {res['apexp_ref_mean']:.3f}, R2 med {res['r2_ref_median']:.3f})")
    print(f"  HC age slope (n={res['hc_n']}, SD={res['hc_age_sd_yr']:.1f}y): ours={res['hc_slope_ours_per_yr']:+.5f} (p={res['hc_slope_ours_p']:.3f}) | ref={res['hc_slope_ref_per_yr']:+.5f} (p={res['hc_slope_ref_p']:.3f})")
    return res


def main() -> None:
    s1 = step1_raw_unm_v3_surrogates()
    (OUT_V5 / "v5_raw_unm_v3_surrogates.json").write_text(json.dumps(s1, indent=2), encoding="utf-8")

    s2 = step2_paired_on_off_icc()
    (OUT_V5 / "v5_paired_on_off_icc.json").write_text(json.dumps(s2, indent=2), encoding="utf-8")

    s3 = step3_sex_stratified_calibration()
    (OUT_V5 / "v5_sex_stratified_calibration.json").write_text(json.dumps(s3, indent=2), encoding="utf-8")

    s4 = step4_scipy_aperiodic_validation()
    (OUT_V5 / "v5_scipy_aperiodic_validation.json").write_text(json.dumps(s4, indent=2), encoding="utf-8")

    print("=== DONE: ALL 4 JNE v5 upgrades saved to", OUT_V5, "===")


if __name__ == "__main__":
    main()
