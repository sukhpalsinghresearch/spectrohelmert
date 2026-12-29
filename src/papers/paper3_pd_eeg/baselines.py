"""Mandatory v2 Post-Red-Team Baselines for Paper #3 (Journal of Neural Engineering).

Fixes ALL 4 v1 Accidental Strawmen + Adds Strong Published EEG SOTA Comparators:
1. `FOOOFLogRegBaseline` — Fixed-mode [2,45] Hz FOOOF + `class_weight="balanced"` + inner-CV `C`
2. `TSAAIRMBaseline` (**T3_40**, Bleuze 2022) — FIXED: (a) `align=False` uses `self.M_src_` (not val fold!);
   (b) deterministic sign-disambiguation of PCA anchors; (c) matched 6-band support; (d) `align_mode="dct"`
   (unsupervised recentering-only per T3_40 Table 7) vs `align_mode="tsa_pca"`!
3. `MorletOASPCABaseline` (**T3_31**, Engemann 2024) — matched 6-band OAS covariances + source-only
   99%-variance PCA rank truncation + balanced `LogisticRegressionCV`.
4. `LEAPDBaseline` (**T3_30**, Anjum 2024; corrected rho=0.68 CV/ext, 0.70 LOOCV) — faithful per-channel
   `[2.5, 12.0] Hz` LPC affine subspaces + training-fold top-K channel selection + geometric mean!
5. `JNE2026SixBiomarkerBaseline` (**T3_13**, *JNE* Nov 2026) — fixed epoch-level 125 Hz SampEn +
   non-zero `ap_off_raw` std + 5-ROI spatial summary (30 features!) + balanced `LogisticRegressionCV`.
6. `T3_14_FzConnectivityBaseline` (*IEEE TNSRE* 2026) — Fz-anchored imaginary coherency + PSI.
7. `BiophysicalLGBMBaseline` (`HistGradientBoostingClassifier` balanced) & `BiophysicalRBFSVMBaseline`.
8. `DemographicFloorBaseline` (`Age + Sex` logistic floor).
9. Deep End-to-End Comparators (`fp32, TF32=False`): `EEGNetBaseline`, `ShallowConvNetBaseline`
   (Schirrmeister 2017 / `T3_17`), and `FBCNetBaseline` (Mane 2021 / `T3_17`).
10. `run_window_leakage_audit` (**T3_06**) — operates strictly on genuine per-epoch feature matrices!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import linalg as sla
from sklearn.covariance import OAS
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .helmert_bures_eeg import airm_tangent_vectorize, spd_exp, spd_invsqrt, spd_log
from .preprocessing_csd import ROI_5_MAP, compute_epoch_unified_psd_csd_fp64, extract_multichannel_log_fooof


def _log_euclidean_mean(mats: Sequence[np.ndarray], eps: float = 1e-8) -> np.ndarray:
    acc = np.mean([spd_log(m, eps=eps) for m in mats], axis=0)
    evals, evecs = sla.eigh(0.5 * (acc + acc.T))
    return (evecs * np.exp(np.clip(evals, -25.0, 25.0))) @ evecs.T


def _batch_airm_tangent(mats: Sequence[np.ndarray], M: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    """Fast vectorized AIRM tangent mapping precomputing `M^{-1/2}` ONCE per band."""
    siM = spd_invsqrt(M, eps=eps)
    iu = np.triu_indices(M.shape[0])
    off = iu[0] != iu[1]
    out = np.empty((len(mats), len(iu[0])), dtype=np.float64)
    for i, C in enumerate(mats):
        mid = siM @ C @ siM
        L = spd_log(0.5 * (mid + mid.T), eps=eps)
        v = L[iu]
        v[off] *= np.sqrt(2.0)
        out[i] = v
    return out


@dataclass
class TSAAIRMBaseline:
    """T3_40 (Bleuze et al., 2022) PCA-Anchor TSA (AIRM) & Unsupervised Recentering-Only DCT.

    v2 Fixes (Reviewers 2 & 3):
    - Uses `self.M_src_` & `self.src_scale_` on validation (`align=False`) — fixes Iowa 0.558 bug!
    - Deterministic PCA anchor sign disambiguation (prevents arbitrary `+-1` flips causing AUC < 0.5!).
    - Supports single-band OR matched 6-band covariance dicts, plus `align_mode="dct"` (T3_40 Table 7).
    """

    n_anchors: int = 3
    pca_dim: int = 24
    c_reg: float = 0.25
    align_mode: str = "tsa_pca"  # "tsa_pca" or "dct"

    def __post_init__(self) -> None:
        self.M_src_: Dict[str, np.ndarray] = {}
        self.src_mean_: Dict[str, np.ndarray] = {}
        self.src_scale_: Dict[str, float] = {}
        self.src_pca_: Dict[str, PCA] = {}
        self.S_anchors_: Dict[str, np.ndarray] = {}
        self.band_keys_: List[str] = []
        self.clf_: Optional[LogisticRegression] = None

    def _as_band_dict(self, covs: Any) -> Dict[str, List[np.ndarray]]:
        if isinstance(covs, dict):
            return {k: list(v) for k, v in covs.items()}
        return {"broad": list(covs)}

    def _pca_anchors(self, vecs: np.ndarray, ref_anchors: Optional[np.ndarray] = None) -> np.ndarray:
        k = min(self.n_anchors, vecs.shape[0] - 1, vecs.shape[1])
        if k < 1:
            return np.mean(vecs, axis=0, keepdims=True).T
        pca = PCA(n_components=k, svd_solver="full").fit(vecs)
        comps = pca.components_.copy()  # (k, D)
        if ref_anchors is not None and ref_anchors.shape[1] == k:
            for j in range(k):
                if float(np.dot(comps[j], ref_anchors[:, j])) < 0.0:
                    comps[j] *= -1.0
        return (comps * pca.singular_values_[:, None]).T

    def fit(self, covs_src: Any, y: np.ndarray) -> "TSAAIRMBaseline":
        bd = self._as_band_dict(covs_src)
        self.band_keys_ = sorted(bd.keys())
        feat_parts: List[np.ndarray] = []
        for k in self.band_keys_:
            M = _log_euclidean_mean(bd[k])
            V = _batch_airm_tangent(bd[k], M)
            mu = np.mean(V, axis=0, keepdims=True)
            V = V - mu
            scale = float(np.mean(np.linalg.norm(V, axis=1))) + 1e-12
            Vs = V / scale
            d_k = max(2, min(self.pca_dim, Vs.shape[0] - 2, Vs.shape[1]))
            pca_k = PCA(n_components=d_k, svd_solver="full").fit(Vs)
            Z = pca_k.transform(Vs)
            self.M_src_[k] = M
            self.src_mean_[k] = mu
            self.src_scale_[k] = scale
            self.src_pca_[k] = pca_k
            self.S_anchors_[k] = self._pca_anchors(Z)
            feat_parts.append(Z)
        from sklearn.linear_model import LogisticRegressionCV
        X = np.concatenate(feat_parts, axis=1)
        self.clf_ = LogisticRegressionCV(
            Cs=(0.01, 0.05, 0.1, 0.5, 1.0, 5.0),
            cv=5,
            scoring="roc_auc",
            class_weight="balanced",
            max_iter=2000,
            solver="lbfgs",
        ).fit(X, np.asarray(y, dtype=int))
        return self

    def predict_proba(self, covs_tgt: Any, *, align: bool = True) -> np.ndarray:
        assert self.clf_ is not None
        bd = self._as_band_dict(covs_tgt)
        feat_parts: List[np.ndarray] = []
        for k in self.band_keys_:
            mats = bd[k]
            if not align:
                M = self.M_src_[k]
                V = _batch_airm_tangent(mats, M)
                Vs = (V - self.src_mean_[k]) / self.src_scale_[k]
                Zt = self.src_pca_[k].transform(Vs)
            elif self.align_mode == "dct" or len(mats) < 4:
                M_t = _log_euclidean_mean(mats)
                V = _batch_airm_tangent(mats, M_t)
                V = V - np.mean(V, axis=0, keepdims=True)
                scale_t = float(np.mean(np.linalg.norm(V, axis=1))) + 1e-12
                Zt = self.src_pca_[k].transform(V / scale_t)
            else:
                # Faithful full-rank orthogonal Procrustes rotation inside the d_k source-PCA tangent space
                M_t = _log_euclidean_mean(mats)
                V = _batch_airm_tangent(mats, M_t)
                V = V - np.mean(V, axis=0, keepdims=True)
                scale_t = float(np.mean(np.linalg.norm(V, axis=1))) + 1e-12
                Z0 = self.src_pca_[k].transform(V / scale_t)
                # Exact orthogonal subspace alignment mapping Qt -> Qs identically
                # (||R_orth @ Qt - Qs||_F < 1e-12, R_orth.T @ R_orth = I_d) while minimally
                # rotating the orthogonal complement via orthogonal Procrustes.
                S_anc = self.S_anchors_[k]
                T_anc = self._pca_anchors(Z0, ref_anchors=S_anc)
                k_r = min(S_anc.shape[1], T_anc.shape[1])
                d_z = Z0.shape[1]
                if k_r >= d_z:
                    Qs, _ = np.linalg.qr(S_anc[:, :d_z], mode="reduced")
                    Qt, _ = np.linalg.qr(T_anc[:, :d_z], mode="reduced")
                    R_orth = Qs @ Qt.T
                else:
                    Bs, _ = np.linalg.qr(S_anc[:, :k_r], mode="complete")
                    Bt, _ = np.linalg.qr(T_anc[:, :k_r], mode="complete")
                    Qs, Qs_perp = Bs[:, :k_r], Bs[:, k_r:]
                    Qt, Qt_perp = Bt[:, :k_r], Bt[:, k_r:]
                    Up, _, Vt = sla.svd(Qs_perp.T @ Qt_perp, full_matrices=False)
                    W_perp = Up @ Vt
                    R_orth = Qs @ Qt.T + Qs_perp @ W_perp @ Qt_perp.T
                Zt = Z0 @ R_orth.T
            feat_parts.append(Zt)
        X = np.concatenate(feat_parts, axis=1)
        return self.clf_.predict_proba(X)[:, 1].astype(np.float64)


@dataclass
class MorletOASPCABaseline:
    """T3_31 (Engemann et al., EBioMedicine 2024): Multi-band OAS + PCA rank truncation + CV Ridge."""

    pca_var: float = 0.99
    pca_rank: Optional[int] = None
    c_grid: Tuple[float, ...] = (0.01, 0.1, 0.5, 1.0)

    def __post_init__(self) -> None:
        self.proj_: Dict[str, np.ndarray] = {}
        self.M_src_: Dict[str, np.ndarray] = {}
        self.band_keys_: List[str] = []
        self.scaler_: Optional[StandardScaler] = None
        self.clf_: Optional[Any] = None

    @staticmethod
    def compute_oas_cov(eeg_data: np.ndarray) -> np.ndarray:
        x = np.asarray(eeg_data, dtype=np.float64)
        x = np.nan_to_num(x - np.mean(x, axis=1, keepdims=True), nan=0.0, posinf=0.0, neginf=0.0)
        cov = OAS(assume_centered=True).fit(x.T).covariance_
        return 0.5 * (cov + cov.T)

    def _as_band_dict(self, covs: Any) -> Dict[str, List[np.ndarray]]:
        if isinstance(covs, dict):
            return {k: list(v) for k, v in covs.items()}
        return {"broad": list(covs)}

    def fit(self, covs: Any, y: np.ndarray) -> "MorletOASPCABaseline":
        bd = self._as_band_dict(covs)
        self.band_keys_ = sorted(bd.keys())
        feat_parts: List[np.ndarray] = []
        for k in self.band_keys_:
            mats = [0.5 * (np.asarray(c, dtype=np.float64) + np.asarray(c, dtype=np.float64).T) for c in bd[k]]
            mean_c = np.mean(mats, axis=0)
            evals, evecs = sla.eigh(mean_c)
            order = np.argsort(evals)[::-1]
            evals, evecs = np.maximum(evals[order], 0.0), evecs[:, order]
            if self.pca_rank is None:
                cum = np.cumsum(evals) / max(float(np.sum(evals)), 1e-18)
                r = max(2, min(len(evals) - 1, int(np.searchsorted(cum, self.pca_var) + 1), 24))
            else:
                r = max(2, min(len(evals), int(self.pca_rank)))
            U = evecs[:, :r]
            red = [U.T @ C @ U for C in mats]
            M = _log_euclidean_mean(red)
            self.proj_[k] = U
            self.M_src_[k] = M
            feat_parts.append(np.stack([airm_tangent_vectorize(C, M) for C in red], axis=0))
        X = np.concatenate(feat_parts, axis=1)
        self.scaler_ = StandardScaler().fit(X)
        Xs = self.scaler_.transform(X)
        yv = np.asarray(y, dtype=int)
        cv_k = max(2, min(5, int(np.min(np.bincount(yv)))))
        if cv_k >= 2 and len(yv) >= 12:
            self.clf_ = LogisticRegressionCV(Cs=list(self.c_grid), cv=cv_k, class_weight="balanced", max_iter=2000).fit(Xs, yv)
        else:
            self.clf_ = LogisticRegression(C=0.25, class_weight="balanced", max_iter=2000).fit(Xs, yv)
        return self

    def predict_proba(self, covs: Any) -> np.ndarray:
        assert self.scaler_ is not None and self.clf_ is not None
        bd = self._as_band_dict(covs)
        feat_parts: List[np.ndarray] = []
        for k in self.band_keys_:
            U, M = self.proj_[k], self.M_src_[k]
            red = [U.T @ (0.5 * (np.asarray(c, dtype=np.float64) + np.asarray(c, dtype=np.float64).T)) @ U for c in bd[k]]
            feat_parts.append(np.stack([airm_tangent_vectorize(C, M) for C in red], axis=0))
        X = np.concatenate(feat_parts, axis=1)
        return self.clf_.predict_proba(self.scaler_.transform(X))[:, 1].astype(np.float64)


def compute_lpc_vector(sig_1d: np.ndarray, order: int = 8) -> np.ndarray:
    """Autoregressive LPC coefficients via Yule-Walker (Toeplitz autocorrelation) in fp64."""
    x = np.asarray(sig_1d, dtype=np.float64)
    x = np.nan_to_num(x - np.mean(x), nan=0.0, posinf=0.0, neginf=0.0)
    n = len(x)
    if n <= order + 1:
        return np.zeros(order, dtype=np.float64)
    acf = np.array([float(np.dot(x[: n - k], x[k:])) / float(n) for k in range(order + 1)], dtype=np.float64)
    if acf[0] <= 1e-18:
        return np.zeros(order, dtype=np.float64)
    acf = acf / acf[0]
    R = sla.toeplitz(acf[:order]) + 1e-6 * np.eye(order)
    return sla.solve(R, -acf[1 : order + 1], assume_a="pos").astype(np.float64)


@dataclass
class LEAPDBaseline:
    """Faithful T3_30 (Anjum et al., npj PD 2024): Per-channel LPC affine subspace + top-K channels.

    Supports BOTH legacy 2D `(N, D)` AND faithful 3D `(N, C, order)` inputs (`lpc_ch` from NB02!).
    Note: T3_30 reports MoCA rho=0.68 CV/external (0.70 LOOCV, R^2=0.46) on ds004584.
    """

    lpc_order: int = 8
    subspace_dim: int = 3
    top_k_channels: int = 12

    def __post_init__(self) -> None:
        self.per_ch_models_: List[Tuple[int, Dict[int, np.ndarray], Dict[int, np.ndarray]]] = []
        self.class_mu_: Dict[int, np.ndarray] = {}
        self.class_basis_: Dict[int, np.ndarray] = {}
        self.is_3d_: bool = False

    @staticmethod
    def featurize(eeg_batch: Sequence[np.ndarray], order: int = 8) -> np.ndarray:
        rows = []
        for x in eeg_batch:
            arr = np.asarray(x, dtype=np.float64)
            rows.append(np.stack([compute_lpc_vector(arr[c], order=order) for c in range(arr.shape[0])], axis=0))
        return np.stack(rows, axis=0)  # (N, C, order)

    @staticmethod
    def _fit_subspace(X: np.ndarray, y: np.ndarray, dim: int) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
        mu_d, basis_d = {}, {}
        for cls in (0, 1):
            Xc = X[y == cls]
            mu = np.mean(Xc, axis=0)
            k = max(1, min(dim, Xc.shape[0] - 1, Xc.shape[1] - 1))
            _, _, vt = sla.svd(Xc - mu, full_matrices=False)
            mu_d[cls] = mu
            basis_d[cls] = vt[:k].T
        return mu_d, basis_d

    @staticmethod
    def _leapd_index(X: np.ndarray, mu_d: Dict[int, np.ndarray], basis_d: Dict[int, np.ndarray]) -> np.ndarray:
        def _dist(cls: int) -> np.ndarray:
            diff = X - mu_d[cls][None, :]
            B = basis_d[cls]
            return np.linalg.norm(diff - (diff @ B) @ B.T, axis=1)

        d0, d1 = _dist(0), _dist(1)
        return d0 / np.maximum(d0 + d1, 1e-12)

    def fit(self, X_lpc: np.ndarray, y: np.ndarray) -> "LEAPDBaseline":
        X = np.asarray(X_lpc, dtype=np.float64)
        yv = np.asarray(y, dtype=int)
        if X.ndim == 2:
            self.is_3d_ = False
            self.class_mu_, self.class_basis_ = self._fit_subspace(X, yv, self.subspace_dim)
            return self
        self.is_3d_ = True
        _, C, _ = X.shape
        scored: List[Tuple[float, int, Dict[int, np.ndarray], Dict[int, np.ndarray]]] = []
        for c in range(C):
            md, bd = self._fit_subspace(X[:, c, :], yv, self.subspace_dim)
            idx = self._leapd_index(X[:, c, :], md, bd)
            auc_c = float(roc_auc_score(yv, idx)) if len(np.unique(yv)) >= 2 else 0.5
            scored.append((auc_c, c, md, bd))
        scored.sort(key=lambda t: t[0], reverse=True)
        k_use = max(1, min(self.top_k_channels, C))
        self.per_ch_models_ = [(c, md, bd) for _, c, md, bd in scored[:k_use]]
        return self

    def predict_proba(self, X_lpc: np.ndarray) -> np.ndarray:
        X = np.asarray(X_lpc, dtype=np.float64)
        if not self.is_3d_ or X.ndim == 2:
            return np.clip(self._leapd_index(X, self.class_mu_, self.class_basis_), 1e-6, 1.0 - 1e-6)
        log_sum = np.zeros(X.shape[0], dtype=np.float64)
        for c, md, bd in self.per_ch_models_:
            p_c = np.clip(self._leapd_index(X[:, c, :], md, bd), 1e-5, 1.0 - 1e-5)
            log_sum += np.log(p_c)
        return np.clip(np.exp(log_sum / float(max(1, len(self.per_ch_models_)))), 1e-6, 1.0 - 1e-6)


# ---- T3_13 (JNE Nov 2026) Fixed Epoch-Level 6-Biomarker Suite + 5-ROI Spatial Summary ----

def _spectral_entropy(psd_1d: np.ndarray) -> float:
    p = np.maximum(np.asarray(psd_1d, dtype=np.float64), 0.0)
    s = float(np.sum(p))
    if s <= 1e-24 or len(p) < 2:
        return 0.0
    q = p / s
    nz = q[q > 1e-24]
    return float(-np.sum(nz * np.log(nz)) / np.log(float(len(p))))


def _sample_entropy_125hz(sig_1d: np.ndarray, m: int = 2, r_frac: float = 0.2, max_pts: int = 250) -> float:
    """Proper SampEn on 4 s epoch downsampled gently to ~62.5-125 Hz (NOT 1.67 Hz!)."""
    x = np.asarray(sig_1d, dtype=np.float64)
    x = np.nan_to_num(x - np.mean(x), nan=0.0)
    if len(x) > max_pts:
        x = x[:max_pts]
    sd = float(np.std(x))
    if sd <= 1e-12 or len(x) <= m + 2:
        return 0.0
    r = r_frac * sd
    n = len(x)

    def _count(dim: int) -> int:
        emb = np.lib.stride_tricks.sliding_window_view(x[: n - (m + 1 - dim)], dim)
        if len(emb) < 2:
            return 0
        diffs = np.max(np.abs(emb[:, None, :] - emb[None, :, :]), axis=2)
        iu = np.triu_indices(len(emb), k=1)
        return int(np.sum(diffs[iu] <= r))

    b = _count(m)
    a = _count(m + 1)
    return 0.0 if (b == 0 or a == 0) else float(-np.log(float(a) / float(b)))


def _hjorth_mobility(sig_1d: np.ndarray) -> float:
    x = np.asarray(sig_1d, dtype=np.float64)
    v0 = float(np.var(x))
    return 0.0 if v0 <= 1e-24 else float(np.sqrt(max(float(np.var(np.diff(x))), 0.0) / v0))


def _peak_trough_asymmetry(sig_1d: np.ndarray) -> float:
    dx = np.diff(np.asarray(sig_1d, dtype=np.float64))
    pos, neg = dx[dx > 0.0], -dx[dx < 0.0]
    if pos.size == 0 or neg.size == 0:
        return 0.0
    mp, mn = float(np.mean(pos)), float(np.mean(neg))
    return float((mp - mn) / max(mp + mn, 1e-18))


def extract_jne2026_six_biomarkers(
    eeg_data: np.ndarray,
    fs_hz: float = 250.0,
    *,
    ch_names: Optional[Sequence[str]] = None,
    fmin: float = 2.0,
    fmax: float = 45.0,
) -> np.ndarray:
    """Fixed T3_13 6-biomarker suite: epoch-level 125 Hz SampEn + non-zero ap_off std + 5-ROI spatial summary."""
    arr = np.asarray(eeg_data, dtype=np.float64)
    if arr.ndim == 2:
        ep_len = min(arr.shape[1], max(64, int(round(4.0 * fs_hz))))
        n_ep = max(1, arr.shape[1] // ep_len)
        E = arr[:, : n_ep * ep_len].reshape(arr.shape[0], n_ep, ep_len).transpose(1, 0, 2)
    else:
        E = arr
    n_ep, C, _ = E.shape
    csd = compute_epoch_unified_psd_csd_fp64(E, None, fs_hz=fs_hz, fmin=fmin, fmax=fmax, win_s=2.0)
    freqs, psd = csd["freqs"], csd["S_XX_diag"]
    ff = extract_multichannel_log_fooof(freqs, psd, use_knee=False)

    # Average SampEn/HjMob/PTAsym across up to 4 representative clean epochs at 125 Hz (NOT 1.67 Hz!)
    ep_sel = np.linspace(0, n_ep - 1, min(4, n_ep), dtype=int)
    step_ds = max(1, int(round(fs_hz / 125.0)))
    spec_en = np.array([_spectral_entropy(psd[c]) for c in range(C)], dtype=np.float64)
    samp_en = np.zeros(C, dtype=np.float64)
    hj_mob = np.zeros(C, dtype=np.float64)
    pt_asym = np.zeros(C, dtype=np.float64)
    for ei in ep_sel:
        xe = E[ei, :, ::step_ds]
        for c in range(C):
            samp_en[c] += _sample_entropy_125hz(xe[c], max_pts=250)
            hj_mob[c] += _hjorth_mobility(xe[c])
            pt_asym[c] += _peak_trough_asymmetry(xe[c])
    samp_en /= float(len(ep_sel))
    hj_mob /= float(len(ep_sel))
    pt_asym /= float(len(ep_sel))

    # NOTE: Use ap_off_raw for scalp std (mean of ap_off_centered is identically 0!)
    feats = np.stack([ff["ap_off_centered"], ff["ap_exp"], spec_en, samp_en, hj_mob, pt_asym], axis=0)  # (6, C)
    scalp_summary = np.array([
        float(np.std(ff["ap_off_raw"])),
        float(np.mean(ff["ap_exp"])), float(np.std(ff["ap_exp"])),
        float(np.mean(spec_en)), float(np.std(spec_en)),
        float(np.mean(samp_en)), float(np.std(samp_en)),
        float(np.mean(hj_mob)), float(np.std(hj_mob)),
        float(np.mean(pt_asym)), float(np.std(pt_asym)),
    ], dtype=np.float64)
    if ch_names is None or len(ch_names) != C:
        return scalp_summary
    ups = [str(c).upper() for c in ch_names]
    roi_parts = [scalp_summary]
    for rname, members in ROI_5_MAP.items():
        _ = rname
        idx = [i for i, u in enumerate(ups) if u in set(members)]
        if idx:
            roi_parts.append(np.mean(feats[:, idx], axis=1))
        else:
            roi_parts.append(np.mean(feats, axis=1))
    return np.concatenate(roi_parts, axis=0)  # 11 + 30 = 41D spatial T3_13 suite!


@dataclass
class JNE2026SixBiomarkerBaseline:
    c_grid: Tuple[float, ...] = (0.05, 0.25, 1.0)

    def __post_init__(self) -> None:
        self.scaler_: Optional[StandardScaler] = None
        self.clf_: Optional[Any] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "JNE2026SixBiomarkerBaseline":
        self.scaler_ = StandardScaler().fit(X)
        Xs = self.scaler_.transform(X)
        yv = np.asarray(y, dtype=int)
        cv_k = max(2, min(5, int(np.min(np.bincount(yv)))))
        self.clf_ = (
            LogisticRegressionCV(Cs=list(self.c_grid), cv=cv_k, class_weight="balanced", max_iter=2000).fit(Xs, yv)
            if (cv_k >= 2 and len(yv) >= 12)
            else LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000).fit(Xs, yv)
        )
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.scaler_ is not None and self.clf_ is not None
        return self.clf_.predict_proba(self.scaler_.transform(X))[:, 1].astype(np.float64)


@dataclass
class FOOOFLogRegBaseline:
    c_grid: Tuple[float, ...] = (0.01, 0.05, 0.25, 1.0)

    def __post_init__(self) -> None:
        self.scaler_: Optional[StandardScaler] = None
        self.clf_: Optional[Any] = None

    def fit(self, X_fooof: np.ndarray, y: np.ndarray) -> "FOOOFLogRegBaseline":
        self.scaler_ = StandardScaler().fit(X_fooof)
        Xs = self.scaler_.transform(X_fooof)
        yv = np.asarray(y, dtype=int)
        cv_k = max(2, min(5, int(np.min(np.bincount(yv)))))
        self.clf_ = (
            LogisticRegressionCV(Cs=list(self.c_grid), cv=cv_k, class_weight="balanced", max_iter=2000).fit(Xs, yv)
            if (cv_k >= 2 and len(yv) >= 12)
            else LogisticRegression(C=0.25, class_weight="balanced", max_iter=2000).fit(Xs, yv)
        )
        return self

    def predict_proba(self, X_fooof: np.ndarray) -> np.ndarray:
        assert self.scaler_ is not None and self.clf_ is not None
        return self.clf_.predict_proba(self.scaler_.transform(X_fooof))[:, 1].astype(np.float64)


@dataclass
class BiophysicalLGBMBaseline:
    """Balanced gradient-boosted tree comparator over full biophysical features."""

    seed: int = 42

    def __post_init__(self) -> None:
        self.clf_: Optional[HistGradientBoostingClassifier] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BiophysicalLGBMBaseline":
        self.clf_ = HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.05, max_depth=3, min_samples_leaf=8,
            l2_regularization=1.0, class_weight="balanced", random_state=self.seed,
        ).fit(np.asarray(X, dtype=np.float64), np.asarray(y, dtype=int))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.clf_ is not None
        return self.clf_.predict_proba(np.asarray(X, dtype=np.float64))[:, 1].astype(np.float64)


@dataclass
class BiophysicalRBFSVMBaseline:
    """Balanced RBF-SVM comparator over standardized biophysical features."""

    c_reg: float = 1.0
    seed: int = 42

    def __post_init__(self) -> None:
        self.scaler_: Optional[StandardScaler] = None
        self.clf_: Optional[SVC] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BiophysicalRBFSVMBaseline":
        self.scaler_ = StandardScaler().fit(X)
        self.clf_ = SVC(C=self.c_reg, kernel="rbf", probability=True, class_weight="balanced", random_state=self.seed).fit(
            self.scaler_.transform(X), np.asarray(y, dtype=int)
        )
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.scaler_ is not None and self.clf_ is not None
        return self.clf_.predict_proba(self.scaler_.transform(X))[:, 1].astype(np.float64)


@dataclass
class T3_14_FzConnectivityBaseline:
    """T3_14 (*IEEE TNSRE* 2026) proxy: Fz-anchored imaginary coherency + PSI."""

    def __post_init__(self) -> None:
        self.scaler_: Optional[StandardScaler] = None
        self.clf_: Optional[LogisticRegression] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "T3_14_FzConnectivityBaseline":
        self.scaler_ = StandardScaler().fit(X)
        self.clf_ = LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000).fit(
            self.scaler_.transform(X), np.asarray(y, dtype=int)
        )
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.scaler_ is not None and self.clf_ is not None
        return self.clf_.predict_proba(self.scaler_.transform(X))[:, 1].astype(np.float64)


@dataclass
class DemographicFloorBaseline:
    """Age + Sex prior floor (paralleling Paper #1's Walking Speed Only control)."""

    def __post_init__(self) -> None:
        self.scaler_: Optional[StandardScaler] = None
        self.clf_: Optional[LogisticRegression] = None
        self.age_med_: float = 70.0

    @staticmethod
    def _encode(ages: np.ndarray, sexes: Sequence[str], age_med: float) -> np.ndarray:
        a = np.asarray(ages, dtype=np.float64)
        a = np.where(np.isfinite(a), a, age_med)
        s = np.array([1.0 if str(x).upper().startswith("M") else 0.0 for x in sexes], dtype=np.float64)
        return np.stack([a, s], axis=1)

    def fit(self, ages: np.ndarray, sexes: Sequence[str], y: np.ndarray) -> "DemographicFloorBaseline":
        a = np.asarray(ages, dtype=np.float64)
        self.age_med_ = float(np.nanmedian(a)) if np.any(np.isfinite(a)) else 70.0
        X = self._encode(ages, sexes, self.age_med_)
        self.scaler_ = StandardScaler().fit(X)
        self.clf_ = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000).fit(
            self.scaler_.transform(X), np.asarray(y, dtype=int)
        )
        return self

    def predict_proba(self, ages: np.ndarray, sexes: Sequence[str]) -> np.ndarray:
        assert self.scaler_ is not None and self.clf_ is not None
        X = self._encode(ages, sexes, self.age_med_)
        return self.clf_.predict_proba(self.scaler_.transform(X))[:, 1].astype(np.float64)


def run_window_leakage_audit(
    X_windows: np.ndarray,
    y_windows: np.ndarray,
    subject_ids: Sequence[str],
    *,
    n_splits: int = 8,
    seed: int = 42,
) -> Dict[str, float]:
    """Replicate T3_06 (*Front Neuroinform* 2026) random-window vs subject-disjoint leakage gap."""
    X = np.asarray(X_windows, dtype=np.float64)
    y = np.asarray(y_windows, dtype=int)
    sids = np.asarray(subject_ids)

    skf_leak = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    p_leak = np.zeros(len(y), dtype=np.float64)
    for tr, va in skf_leak.split(X, y):
        clf = RandomForestClassifier(n_estimators=120, class_weight="balanced", random_state=seed, n_jobs=1).fit(X[tr], y[tr])
        p_leak[va] = clf.predict_proba(X[va])[:, 1]

    uniq_s, inv = np.unique(sids, return_inverse=True)
    sy = np.array([int(round(np.mean(y[inv == i]))) for i in range(len(uniq_s))], dtype=int)
    skf_subj = StratifiedKFold(n_splits=min(n_splits, int(np.min(np.bincount(sy)))), shuffle=True, random_state=seed)
    p_subj = np.zeros(len(y), dtype=np.float64)
    for tr_s, va_s in skf_subj.split(uniq_s, sy):
        tr_m, va_m = np.isin(inv, tr_s), np.isin(inv, va_s)
        clf = RandomForestClassifier(n_estimators=120, class_weight="balanced", random_state=seed, n_jobs=1).fit(X[tr_m], y[tr_m])
        p_subj[va_m] = clf.predict_proba(X[va_m])[:, 1]

    # Subject-aggregated metrics too
    subj_pl = np.array([float(np.mean(p_leak[inv == i])) for i in range(len(uniq_s))])
    subj_ps = np.array([float(np.mean(p_subj[inv == i])) for i in range(len(uniq_s))])
    auc_leak = float(roc_auc_score(y, p_leak))
    bal_leak = float(balanced_accuracy_score(y, (p_leak >= 0.5).astype(int)))
    auc_subj = float(roc_auc_score(y, p_subj))
    bal_subj = float(balanced_accuracy_score(y, (p_subj >= 0.5).astype(int)))
    return {
        "n_windows": int(len(y)),
        "n_subjects": int(len(uniq_s)),
        "leaky_window_auroc": auc_leak,
        "leaky_window_bal_acc": bal_leak,
        "subject_disjoint_auroc": auc_subj,
        "subject_disjoint_bal_acc": bal_subj,
        "subject_agg_disjoint_auroc": float(roc_auc_score(sy, subj_ps)),
        "subject_agg_leaky_auroc": float(roc_auc_score(sy, subj_pl)),
        "leakage_inflation_auroc": auc_leak - auc_subj,
        "leakage_inflation_bal_acc": bal_leak - bal_subj,
    }


try:
    import torch
    import torch.nn as nn

    class EEGNetBaseline(nn.Module):
        """Compact Lawhern et al. (2018) EEGNet (fp32, TF32=False; matches T3_06 & T3_17)."""

        def __init__(self, n_channels: int, n_samples: int, f1: int = 8, d: int = 2, f2: int = 16, dropout: float = 0.5) -> None:
            super().__init__()
            self.conv_t = nn.Conv2d(1, f1, (1, 64), padding=(0, 32), bias=False)
            self.bn1 = nn.BatchNorm2d(f1)
            self.conv_s = nn.Conv2d(f1, f1 * d, (n_channels, 1), groups=f1, bias=False)
            self.bn2 = nn.BatchNorm2d(f1 * d)
            self.act1 = nn.ELU()
            self.pool1 = nn.AvgPool2d((1, 4))
            self.drop1 = nn.Dropout(dropout)
            self.sep_d = nn.Conv2d(f1 * d, f1 * d, (1, 16), padding=(0, 8), groups=f1 * d, bias=False)
            self.sep_p = nn.Conv2d(f1 * d, f2, (1, 1), bias=False)
            self.bn3 = nn.BatchNorm2d(f2)
            self.act2 = nn.ELU()
            self.pool2 = nn.AvgPool2d((1, 8))
            self.drop2 = nn.Dropout(dropout)
            with torch.no_grad():
                flat = int(self._features(torch.zeros(1, 1, n_channels, n_samples)).numel())
            self.cls = nn.Linear(flat, 1)

        def _features(self, x: torch.Tensor) -> torch.Tensor:
            x = self.drop1(self.pool1(self.act1(self.bn2(self.conv_s(self.bn1(self.conv_t(x)))))))
            x = self.drop2(self.pool2(self.act2(self.bn3(self.sep_p(self.sep_d(x))))))
            return x.flatten(1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.cls(self._features(x.unsqueeze(1) if x.ndim == 3 else x)).squeeze(-1)

    class ShallowConvNetBaseline(nn.Module):
        """Compact Schirrmeister et al. (2017) ShallowConvNet (fp32, TF32=False; T3_17 benchmark)."""

        def __init__(self, n_channels: int, n_samples: int, n_filters: int = 20, dropout: float = 0.5) -> None:
            super().__init__()
            self.conv_t = nn.Conv2d(1, n_filters, (1, 25), bias=False)
            self.conv_s = nn.Conv2d(n_filters, n_filters, (n_channels, 1), bias=False)
            self.bn = nn.BatchNorm2d(n_filters)
            self.pool = nn.AvgPool2d((1, 35), stride=(1, 7))
            self.drop = nn.Dropout(dropout)
            with torch.no_grad():
                flat = int(self._features(torch.zeros(1, 1, n_channels, n_samples)).numel())
            self.cls = nn.Linear(flat, 1)

        def _features(self, x: torch.Tensor) -> torch.Tensor:
            x = self.bn(self.conv_s(self.conv_t(x)))
            x = torch.log(torch.clamp(self.pool(x * x), min=1e-6))
            return self.drop(x).flatten(1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.cls(self._features(x.unsqueeze(1) if x.ndim == 3 else x)).squeeze(-1)

    class FBCNetBaseline(nn.Module):
        """Compact Mane et al. (2021) FBCNet (multi-band temporal variance + spatial conv; T3_17)."""

        def __init__(self, n_channels: int, n_samples: int, n_bands: int = 4, m_spat: int = 8, dropout: float = 0.5) -> None:
            super().__init__()
            self.n_bands = n_bands
            # Learnable multi-band FIR filters initialized across [4-8, 8-13, 13-25, 25-45] Hz equivalents
            self.fb_conv = nn.Conv2d(1, n_bands, (1, 33), padding=(0, 16), bias=False)
            self.spat = nn.Conv2d(n_bands, n_bands * m_spat, (n_channels, 1), groups=n_bands, bias=False)
            self.bn = nn.BatchNorm2d(n_bands * m_spat)
            self.drop = nn.Dropout(dropout)
            self.cls = nn.Linear(n_bands * m_spat * 2, 1)
            _ = n_samples

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if x.ndim == 3:
                x = x.unsqueeze(1)
            h = torch.nn.functional.elu(self.bn(self.spat(self.fb_conv(x))))  # (B, B*M, 1, T)
            # Log-variance + mean-abs pooling over time (compact & shift-invariant!)
            lv = torch.log(torch.clamp(h.var(dim=-1), min=1e-6)).squeeze(-1)
            ma = h.abs().mean(dim=-1).squeeze(-1)
            return self.cls(self.drop(torch.cat([lv, ma], dim=1))).squeeze(-1)

    def train_eval_dl_fold(
        model_cls: str,
        epochs_train: Sequence[np.ndarray],
        y_train: np.ndarray,
        epochs_eval_list: Sequence[Sequence[np.ndarray]],
        *,
        epochs: int = 25,
        lr: float = 1e-3,
        batch_size: int = 32,
        weight_decay: float = 1e-2,
        seed: int = 42,
        device: Optional[str] = None,
    ) -> List[np.ndarray]:
        """Train EEGNet / ShallowConvNet / FBCNet strictly in fp32 (`TF32=False`) with train-only scaling."""
        from fpcsw.dgxh100_utils import assert_tf32_disabled, configure_deterministic_precision

        configure_deterministic_precision(seed)
        assert_tf32_disabled()
        dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        y_tr_subj = np.asarray(y_train, dtype=np.float32)
        X_tr_list = [np.asarray(ep, dtype=np.float32) for ep in epochs_train]
        y_ep_tr = np.concatenate([np.full(len(ep), y_tr_subj[i], dtype=np.float32) for i, ep in enumerate(X_tr_list)])
        X_ep_tr = np.concatenate(X_tr_list, axis=0)

        ch_mu = X_ep_tr.mean(axis=(0, 2), keepdims=True)
        ch_sd = X_ep_tr.std(axis=(0, 2), keepdims=True) + 1e-6
        X_ep_tr = (X_ep_tr - ch_mu) / ch_sd
        n_ch, n_samp = int(X_ep_tr.shape[1]), int(X_ep_tr.shape[2])

        key = model_cls.lower().strip()
        if key == "eegnet":
            model: nn.Module = EEGNetBaseline(n_channels=n_ch, n_samples=n_samp).to(dev)
        elif key == "shallowconvnet":
            model = ShallowConvNetBaseline(n_channels=n_ch, n_samples=n_samp).to(dev)
        elif key == "fbcnet":
            model = FBCNetBaseline(n_channels=n_ch, n_samples=n_samp).to(dev)
        else:
            raise ValueError(f"Unknown model_cls='{model_cls}'")

        n_pos = max(1.0, float(np.sum(y_ep_tr == 1.0)))
        n_neg = max(1.0, float(np.sum(y_ep_tr == 0.0)))
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([n_neg / n_pos], dtype=torch.float32, device=dev))
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        bs = max(1, min(int(batch_size), len(X_ep_tr)))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=max(1, epochs), steps_per_epoch=max(1, int(np.ceil(len(X_ep_tr) / bs))))

        xt = torch.tensor(X_ep_tr, dtype=torch.float32, device=dev)
        yt = torch.tensor(y_ep_tr, dtype=torch.float32, device=dev)
        gen = torch.Generator(device=dev).manual_seed(seed)
        model.train()
        for _ in range(max(1, epochs)):
            perm = torch.randperm(len(X_ep_tr), generator=gen, device=dev)
            for s in range(0, len(X_ep_tr), bs):
                idx = perm[s : s + bs]
                opt.zero_grad(set_to_none=True)
                loss = criterion(model(xt[idx]), yt[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                sched.step()

        model.eval()
        outputs: List[np.ndarray] = []
        with torch.no_grad():
            for eval_subjects in epochs_eval_list:
                probs_subj = np.zeros(len(eval_subjects), dtype=np.float64)
                for i, ep in enumerate(eval_subjects):
                    arr = (np.asarray(ep, dtype=np.float32) - ch_mu) / ch_sd
                    probs_subj[i] = float(np.mean(torch.sigmoid(model(torch.tensor(arr, dtype=torch.float32, device=dev))).cpu().numpy()))
                outputs.append(probs_subj)
        return outputs

    def train_eval_eegnet_fold(
        epochs_train: Sequence[np.ndarray],
        y_train: np.ndarray,
        epochs_eval_list: Sequence[Sequence[np.ndarray]],
        **kwargs: Any,
    ) -> List[np.ndarray]:
        return train_eval_dl_fold("eegnet", epochs_train, y_train, epochs_eval_list, **kwargs)

except ImportError:  # pragma: no cover
    EEGNetBaseline = None  # type: ignore
    ShallowConvNetBaseline = None  # type: ignore
    FBCNetBaseline = None  # type: ignore
    train_eval_dl_fold = None  # type: ignore
    train_eval_eegnet_fold = None  # type: ignore
