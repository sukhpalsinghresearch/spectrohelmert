"""Comprehensive mathematical & invariant tests for Paper #3 v2 (SpectroHelmert)."""

from __future__ import annotations

import ast
import json
import os
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fpcsw import (
    CheckpointManager,
    assert_tf32_disabled,
    compute_von_neumann_entropy_fp64,
    configure_deterministic_precision,
    configure_single_thread_blas,
    run_eeg_qc_sentinel,
    setup_colab_workspace,
)
from papers.paper3_pd_eeg.baselines import (
    BiophysicalLGBMBaseline,
    BiophysicalRBFSVMBaseline,
    DemographicFloorBaseline,
    FOOOFLogRegBaseline,
    JNE2026SixBiomarkerBaseline,
    LEAPDBaseline,
    MorletOASPCABaseline,
    T3_14_FzConnectivityBaseline,
    TSAAIRMBaseline,
    extract_jne2026_six_biomarkers,
    run_window_leakage_audit,
)
from papers.paper3_pd_eeg.bids_audit import (
    COMMON_19_10_20,
    assert_dataset_allowed,
    assert_zero_subject_overlap,
    build_table1_forensic_manifest,
    compute_accel_tremor_snr,
    flag_rest_tremor_positive,
    make_stratified_8fold_splits,
    parse_rest_eo_ec_intervals,
)
from papers.paper3_pd_eeg.conformal_eval import (
    demographic_subgroup_audit,
    evaluate_bidirectional_on_off_conformal,
    evaluate_open_set_cross_disorder,
    moca_stratified_iowa_audit,
    paired_on_off_wilcoxon_audit,
    train_test_cosine_similarity_audit,
)
try:
    from papers.paper3_pd_eeg.figures_v2 import (
        generate_figure1_drawio_xml,
        plot_figure1_pipeline,
        plot_figure2_benchmark_and_preprocessing,
        plot_figure3_on_off_and_conformal,
        plot_figure4_accel_attribution,
        plot_figure5_biophysics_topographies_and_icc,
        plot_figureS1_helmert_and_cross_disorder,
        plot_figureS2_ablations_fairness_and_bidirectional,
    )
    from papers.paper3_pd_eeg.tables_v2 import emit_booktabs_latex
    _HAS_LEGACY_V2_VIZ = True
except ImportError:
    _HAS_LEGACY_V2_VIZ = False
from papers.paper3_pd_eeg.helmert_bures_eeg import (
    HelmertBuresEEG,
    build_helmert_basis,
    bures_frechet_barycenter,
    bures_monge_map,
    bures_tangent_vectorize,
    bures_transport_spd,
    bures_wasserstein_distance,
    epoch_huber_band_covs_fp64,
    fit_huber_tyler_spd_fp64,
    fit_naive_pre_helmert_tyler_audit,
    helmert_re_ref_and_cov,
    insert_zero_ref_and_order,
    reconcile_common_10_10_union,
)
from papers.paper3_pd_eeg.preprocessing_csd import (
    AgeResidualizer,
    compute_epoch_unified_psd_csd_fp64,
    compute_surrogate_corrected_attribution_fp64,
    compute_welch_psd_fp64,
    extract_multichannel_log_fooof,
    extract_paper3_recording_worker,
    fit_log_fooof_channel_fp64,
    preprocess_eeg_epochs_arm,
)
from papers.paper3_pd_eeg.spectrohelmert import (
    SpectroHelmertFusion,
    compute_clinical_correlations,
    compute_paired_delong_and_holm,
    compute_split_half_icc,
    run_chaibub_neto_battery,
)



class TestPaper3PDEEGv2Suite(unittest.TestCase):
    def setUp(self) -> None:
        configure_single_thread_blas()
        configure_deterministic_precision(42)

    def test_exclusions_overlap_and_ds004504_allowed(self) -> None:
        for ok_ds in ("ds004584", "ds003490", "ds004504"):
            self.assertEqual(assert_dataset_allowed(ok_ds), ok_ds)
        # ds006036 is intermittent photic stimulation (non-resting!) -> STRICTLY EXCLUDED!
        for bad in ("ds007020", "ds002778", "ds006036"):
            with self.assertRaises(ValueError):
                assert_dataset_allowed(bad)
        self.assertEqual(len(COMMON_19_10_20), 19)
        self.assertIn("Pz", COMMON_19_10_20)

        ov = assert_zero_subject_overlap({"iowa": ["iowa:s1"], "unm": ["unm:s1"], "ahepa": ["ahepa:s1"]})
        self.assertEqual(ov["overlap"], 0)
        with tempfile.TemporaryDirectory() as tmp:
            old_d, old_l = os.environ.get("NEURO_DRIVE_ROOT"), os.environ.get("NEURO_LOCAL_ROOT")
            try:
                os.environ["NEURO_DRIVE_ROOT"] = str(Path(tmp) / "drive")
                os.environ["NEURO_LOCAL_ROOT"] = str(Path(tmp) / "local")
                p3 = setup_colab_workspace(paper_slug="paper3_pd_eeg")
                p1 = setup_colab_workspace()
                self.assertEqual(p3["checkpoints"].name, "paper3_pd_eeg")
                self.assertEqual(p1["checkpoints"].name, "paper1_gait")
                cm = CheckpointManager(p3["checkpoints"], p3["drive_checkpoints"])
                cm.save_json("p3_v2_smoke", {"ok": True})
                self.assertTrue(cm.exists("p3_v2_smoke"))
            finally:
                os.environ.pop("NEURO_DRIVE_ROOT", None) if old_d is None else os.environ.__setitem__("NEURO_DRIVE_ROOT", old_d)
                os.environ.pop("NEURO_LOCAL_ROOT", None) if old_l is None else os.environ.__setitem__("NEURO_LOCAL_ROOT", old_l)

    def test_three_site_helmert_invariance_and_exact_isometric_bures(self) -> None:
        rng = np.random.default_rng(7)
        C, T = 19, 800
        chs = list(COMMON_19_10_20)
        v = rng.normal(0.0, 1.0, size=(C, T))
        v[0, 50:55] += 20.0
        pz_i, cpz_i = chs.index("Pz"), chs.index("Cz")
        a12_ref = 0.5 * (v[chs.index("T7") : chs.index("T7") + 1] + v[chs.index("T8") : chs.index("T8") + 1])

        v_iowa = (v - v[pz_i : pz_i + 1])[[i for i in range(C) if i != pz_i]]
        chs_i = [i for i in range(C) if i != pz_i]
        v_unm = (v - v[cpz_i : cpz_i + 1])[[i for i in range(C) if i != cpz_i]]
        v_ahepa = v - a12_ref  # linked mastoid offset subtracted uniformly!

        Q = build_helmert_basis(C)
        np.testing.assert_allclose(Q.T @ Q, np.eye(C - 1), atol=1e-13)
        np.testing.assert_allclose(Q.T @ np.ones(C), np.zeros(C - 1), atol=1e-13)

        C_i, xt_i, _ = helmert_re_ref_and_cov(v_iowa, [chs[i] for i in chs_i], chs, Q, online_ref="Pz")
        C_u, xt_u, _ = helmert_re_ref_and_cov(v_unm, [chs[i] for i in range(C) if i != cpz_i], chs, Q, online_ref="Cz")
        C_a, xt_a, _ = helmert_re_ref_and_cov(v_ahepa, chs, chs, Q, online_ref="A1-A2")
        np.testing.assert_allclose(xt_i, xt_u, atol=1e-12)
        np.testing.assert_allclose(xt_i, xt_a, atol=1e-12)
        np.testing.assert_allclose(C_i, C_u, atol=1e-11)
        np.testing.assert_allclose(C_i, C_a, atol=1e-11)

        # Broken pre-Helmert Tyler singularity proof
        xi_full = insert_zero_ref_and_order(v_iowa, [chs[i] for i in chs_i], chs, online_ref="Pz")
        broken = fit_naive_pre_helmert_tyler_audit(xi_full, Q, eps_diag=0.0)
        self.assertTrue(broken["tyler_singular_or_nan"])

        # EXACT ISOMETRIC BURES TANGENT PULLBACK: ||vec||_2 == d_BW(M, C)!
        d = 6
        A1 = rng.normal(size=(d, d)); M = A1 @ A1.T + 0.5 * np.eye(d)
        A2 = rng.normal(size=(d, d)); B = A2 @ A2.T + 0.5 * np.eye(d)
        T_map = bures_monge_map(M, B)
        np.testing.assert_allclose(T_map @ M @ T_map, B, atol=1e-8)
        bw_dist = bures_wasserstein_distance(M, B)
        tang_vec = bures_tangent_vectorize(B, M)
        self.assertAlmostEqual(float(np.linalg.norm(tang_vec)), bw_dist, places=5)

    def test_unified_psd_csd_scaling_keep_mask_and_surrogates(self) -> None:
        fs = 250.0
        rng = np.random.default_rng(12)
        from scipy import signal as sp_sig

        t = np.arange(0, 60.0, 1.0 / fs)
        n_ep, ep_len = 15, int(4.0 * fs)
        sos_tr = sp_sig.butter(4, [4.5 / (0.5 * fs), 6.5 / (0.5 * fs)], btype="bandpass", output="sos")
        trem = sp_sig.sosfiltfilt(sos_tr, rng.normal(size=len(t)))
        trem = trem / np.std(trem) * 1.5
        trem_lag = np.imag(sp_sig.hilbert(trem))
        acc = rng.normal(0.0, 0.2, size=(3, len(t)))
        acc[0] += trem
        eeg = rng.normal(0.0, 0.4, size=(8, len(t)))
        eeg[0] += 1.2 * trem
        eeg[2] += 1.2 * trem_lag
        eeg_3d = eeg[:, : n_ep * ep_len].reshape(8, n_ep, ep_len).transpose(1, 0, 2)
        acc_3d = acc[:, : n_ep * ep_len].reshape(3, n_ep, ep_len).transpose(1, 0, 2)

        # Synchronized keep_mask check
        eeg_3d[3] *= 25.0  # inject giant artifact in epoch 3
        clean_ep, keep_mask, meta, _ = preprocess_eeg_epochs_arm(eeg_3d, fs, ["Fp1", "Fp2", "C3", "C4", "P3", "P4", "O1", "O2"], arm="P2", already_filtered=True)
        self.assertEqual(len(keep_mask), n_ep)
        self.assertEqual(int(np.sum(keep_mask)), clean_ep.shape[0])
        self.assertFalse(bool(keep_mask[3]))
        acc_clean = acc_3d[keep_mask]
        self.assertEqual(acc_clean.shape[0], clean_ep.shape[0])

        # Exact PSD/CSD scaling check: diag(S_XX) from CSD == diag(S_XX) from EEG-only call to 1e-12!
        u_eeg = compute_epoch_unified_psd_csd_fp64(clean_ep, None, fs_hz=fs, win_s=2.0)
        u_both = compute_epoch_unified_psd_csd_fp64(clean_ep, acc_clean, fs_hz=fs, win_s=2.0)
        np.testing.assert_allclose(u_eeg["S_XX_diag"], u_both["S_XX_diag"], rtol=1e-12, atol=1e-12)

        # 200 distinct common-phase-randomized surrogates recover true coupling & null ~ 0
        attr_c = compute_surrogate_corrected_attribution_fp64(
            clean_ep, acc_clean, fs_hz=fs, ch_names=["Fp1", "Fp2", "C3", "C4", "P3", "P4", "O1", "O2"],
            accel_hand_side="R", n_surrogates=200, seed=42,
        )
        self.assertGreater(attr_c["delta_excess_full"], 0.10)
        self.assertLess(attr_c["p_full"], 0.05)

        eeg_null = rng.normal(0.0, 0.5, size=clean_ep.shape)
        attr_n = compute_surrogate_corrected_attribution_fp64(
            eeg_null, acc_clean, fs_hz=fs, ch_names=["Fp1", "Fp2", "C3", "C4", "P3", "P4", "O1", "O2"],
            accel_hand_side="R", n_surrogates=200, seed=43,
        )
        self.assertLess(abs(attr_n["delta_excess_full"]), 0.08)

        # Zero-splice per-epoch Huber-CSD 6-SPD bank + 5 log-energy ratios
        Q8 = build_helmert_basis(8)
        covs, svns, erat = epoch_huber_band_covs_fp64(clean_ep, Q8, fs_hz=fs)
        self.assertEqual(len(covs), 6)
        self.assertEqual(erat.shape, (5,))
        self.assertAlmostEqual(float(np.mean(erat)), 0.0, places=9)
        self.assertTrue(all(np.all(np.isfinite(c)) for c in covs.values()))

    def test_v2_baselines_fusion_conformal_tables_and_figures(self) -> None:
        rng = np.random.default_rng(21)
        C, T, fs = 8, 1000, 250.0
        ch_names = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "O1", "O2"]
        n_src, n_tgt = 24, 16
        y_src = np.array([0] * 12 + [1] * 12)
        y_tgt = np.array([0] * 8 + [1] * 8)
        ep_s = [rng.normal(0.0, 1.0 + 0.3 * y_src[i], size=(3, C, T)) for i in range(n_src)]
        ep_t = [rng.normal(0.0, 1.0 + 0.3 * y_tgt[i], size=(3, C, T)) for i in range(n_tgt)]
        Q = build_helmert_basis(C)
        covs_s = {b: [] for b in ("broad", "theta", "alpha", "low_beta", "high_beta", "low_gamma")}
        covs_t = {b: [] for b in covs_s}
        er_s, er_t = [], []
        for e in ep_s:
            cb, _, er = epoch_huber_band_covs_fp64(e, Q, fs_hz=fs)
            for k in covs_s: covs_s[k].append(cb[k])
            er_s.append(er)
        for e in ep_t:
            cb, _, er = epoch_huber_band_covs_fp64(e, Q, fs_hz=fs)
            for k in covs_t: covs_t[k].append(cb[k])
            er_t.append(er)
        er_s, er_t = np.stack(er_s), np.stack(er_t)

        # Helmert-BuresEEG v2 (dual metric, rank-safe subspace, block-Frob norm)
        hb = HelmertBuresEEG(subspace_rank=5, metric="dual").fit(covs_s, y_src, energy_ratios=er_s)
        p_hb = hb.predict_proba(covs_t, energy_ratios=er_t, adapt_zero_label=True)
        z_hb = hb.predict_logits(covs_t, energy_ratios=er_t, adapt_zero_label=True)
        emb_hb = hb.extract_latent_embedding(covs_t, energy_ratios=er_t, adapt_zero_label=True)
        self.assertEqual(p_hb.shape, (n_tgt,))
        self.assertEqual(z_hb.shape, (n_tgt,))
        self.assertEqual(emb_hb.shape[1], 8)

        # Fixed TSA-AIRM (align=False uses M_src!) + DCT + Multi-band Morlet-OAS + 3D LEAPD + 5-ROI JNE6
        for mode in ("tsa_pca", "dct"):
            tsa = TSAAIRMBaseline(align_mode=mode).fit(covs_s, y_src)
            self.assertEqual(tsa.predict_proba(covs_t, align=False).shape, (n_tgt,))
            self.assertEqual(tsa.predict_proba(covs_t, align=True).shape, (n_tgt,))
        moas = MorletOASPCABaseline().fit(covs_s, y_src)
        self.assertEqual(moas.predict_proba(covs_t).shape, (n_tgt,))

        lpc_s = LEAPDBaseline.featurize([e[0] for e in ep_s], order=8)
        lpc_t = LEAPDBaseline.featurize([e[0] for e in ep_t], order=8)
        self.assertEqual(lpc_s.ndim, 3)
        self.assertEqual(LEAPDBaseline(top_k_channels=4).fit(lpc_s, y_src).predict_proba(lpc_t).shape, (n_tgt,))

        jne_s = np.stack([extract_jne2026_six_biomarkers(e, fs_hz=fs, ch_names=ch_names) for e in ep_s])
        jne_t = np.stack([extract_jne2026_six_biomarkers(e, fs_hz=fs, ch_names=ch_names) for e in ep_t])
        self.assertEqual(jne_s.shape[1], 41)
        self.assertEqual(JNE2026SixBiomarkerBaseline().fit(jne_s, y_src).predict_proba(jne_t).shape, (n_tgt,))
        self.assertEqual(BiophysicalLGBMBaseline().fit(jne_s, y_src).predict_proba(jne_t).shape, (n_tgt,))
        self.assertEqual(BiophysicalRBFSVMBaseline().fit(jne_s, y_src).predict_proba(jne_t).shape, (n_tgt,))
        self.assertEqual(T3_14_FzConnectivityBaseline().fit(jne_s[:, :6], y_src).predict_proba(jne_t[:, :6]).shape, (n_tgt,))
        self.assertEqual(DemographicFloorBaseline().fit(np.linspace(55, 80, n_src), ["M", "F"] * 12, y_src).predict_proba(np.linspace(55, 80, n_tgt), ["M", "F"] * 8).shape, (n_tgt,))

        # SpectroHelmertFusion + ICC + DeLong/Holm + Open-Set Track 2
        folds = np.repeat(np.arange(4), 6)
        fus = SpectroHelmertFusion().fit_nested_oof(
            {"spec": rng.normal(0, 1, n_src) + y_src, "bw": rng.normal(0, 1, n_src) + y_src},
            y_src, folds,
            logits_dict_targets={"unm": np.stack([rng.normal(0, 1, n_tgt), rng.normal(0, 1, n_tgt)], axis=1)},
        )
        self.assertEqual(fus["target_fold_probs"]["unm"].shape, (4, n_tgt))
        icc = compute_split_half_icc(rng.normal(0, 1, 20), rng.normal(0, 0.2, 20) + 1.0)
        self.assertIn("icc", icc)
        os_res = evaluate_open_set_cross_disorder(
            fus["oof_probs"], y_src, rng.normal(size=(n_src, 16)),
            rng.uniform(0.1, 0.9, 15), ["AD"] * 5 + ["FTD"] * 5 + ["CN"] * 5, rng.normal(size=(15, 16)),
            mmse_ahepa=np.linspace(15, 30, 15),
        )
        self.assertIn("ood_auroc_id_vs_ad_ftd", os_res)

        # Picklability of NB02 worker
        import pickle as _pkl
        self.assertEqual(_pkl.loads(_pkl.dumps(extract_paper3_recording_worker)), extract_paper3_recording_worker)

        # Tables + Draw.io XML + 600-DPI Figures 1-5 & S1-S2 smoke (only when legacy v2 viz modules exist)
        if _HAS_LEGACY_V2_VIZ:
            with tempfile.TemporaryDirectory() as tmp:
                td = Path(tmp)
                pc, pt = emit_booktabs_latex(pd.DataFrame({"Model": ["SpectroHelmert_v2"], "AUROC": [0.815], "Missing": [np.nan]}), td / "t.csv", td / "t.tex", caption="Test", label="tab:t")
                self.assertTrue(pc.exists() and pt.exists())
                self.assertNotIn("NaN", pt.read_text(encoding="utf-8"))

                f1 = plot_figure1_pipeline(td / "f1", n_common=61)
                xml_p = td / "f1.drawio"
                self.assertTrue(xml_p.exists())
                ET.parse(xml_p)  # Valid Draw.io XML!
                for p in f1:
                    self.assertTrue(p.exists() and p.stat().st_size > 5000)
                plot_figure2_benchmark_and_preprocessing(
                    pd.DataFrame({"model": ["SpectroHelmert v2", "T3_06"], "auroc": [0.81, 0.73], "ci_lo": [0.74, 0.65], "ci_hi": [0.88, 0.80]}),
                    pd.DataFrame({"P1 EO": [0.79, 0.65], "P3 EO": [0.82, 0.70]}, index=["SH", "BL"]),
                    {"SH": (np.array([0, 0.2, 1]), np.array([0, 0.8, 1]), 0.82)},
                    {"MoCA>=26": 0.78, "MoCA<26": 0.88, "Leaky": 0.90, "Disjoint": 0.62},
                    td / "f2",
                )
                plot_figure3_on_off_and_conformal(
                    p_hb[8:], np.clip(p_hb[8:] + 0.05, 0, 1), np.array([True, False] * 4), 0.34, None,
                    {"Iowa": (np.linspace(0.1, 0.9, 5), np.linspace(0.1, 0.9, 5), "ECE=0.05")},
                    pd.DataFrame({"coverage": [0.4, 0.6, 0.8], "selective_acc": [0.9, 0.82, 0.76], "naive_matched_acc": [0.85, 0.79, 0.74]}),
                    td / "f3",
                )
                df_t3 = pd.DataFrame({"group": ["HC"] * 6 + ["PD"] * 6, "med_state": ["HC"] * 6 + ["OFF"] * 3 + ["ON"] * 3, "tremor_stratum": ["HC"] * 6 + ["PD_NonTremulous"] * 3 + ["PD_RestTremor+"] * 3, "accel_snr_4_8_db": np.linspace(2, 18, 12), "m1_excess_full": rng.normal(0.02, 0.01, 12), "occ_excess_full": rng.normal(0.01, 0.01, 12), "delta_null_full": np.full(12, 0.05), "delta_excess_zl": np.full(12, 0.01), "delta_excess_lagged": np.full(12, 0.02)})
                plot_figure4_accel_attribution(df_t3, {"Raw": 0.78, "Zero-Lag": 0.77, "Wiener": 0.76, "Art-Only": 0.54}, td / "f4")
                freqs = np.linspace(2, 45, 50)
                plot_figure5_biophysics_topographies_and_icc(freqs, rng.normal(0, 0.2, (8, 8, 50)), rng.normal(0, 0.2, (8, 8, 50)), ch_names, rng.normal(size=8), rng.normal(size=8), rng.normal(size=8), pd.DataFrame({"feature": ["ApExp", "IAF"], "icc": [0.85, 0.79], "ci_lo": [0.75, 0.68], "ci_hi": [0.92, 0.88]}), td / "f5")
                plot_figureS1_helmert_and_cross_disorder(np.linspace(0.02, 2.0, 10), {"Pre-Helmert": 0.23, "Post-Helmert": 7e-14}, {"Iowa": np.full(10, 0.85), "UNM": np.full(10, 0.83)}, os_res, np.array([[40, 9], [10, 90]]), np.array([[18, 7], [5, 20]]), td / "fs1")
                plot_figureS2_ablations_fairness_and_bidirectional(pd.DataFrame({"Variant": ["Full", "w/o BW"], "EO_OFF": [0.80, 0.76]}), {"I->U ON": 0.80, "U->I": 0.72}, {"Age": {"observed_auroc": 0.8, "null_mean_auroc": 0.5}}, pd.DataFrame({"Subgroup": ["Male", "Female"], "AUROC": [0.81, 0.68], "Balanced_Acc": [0.78, 0.65]}), td / "fs2")

    def test_partcoh_v2_analytic_shift_invariance_and_dl_baselines(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch not installed in base Anaconda env.")

        from papers.paper3_pd_eeg.baselines import train_eval_dl_fold
        from papers.paper3_pd_eeg.partcoh_logfooof import (
            AnalyticDiffFOOOF,
            PartCohLogFOOOFNet,
            predict_partcoh_logfooof,
            train_partcoh_logfooof,
        )

        configure_deterministic_precision(42)
        self.assertTrue(assert_tf32_disabled()["tf32_disabled"])
        freqs = np.linspace(2.0, 45.0, 87)
        rng = np.random.default_rng(13)
        X = (2.0 - 1.5 * np.log10(freqs))[None, None, :] + rng.normal(0.0, 0.15, size=(16, 12, len(freqs)))
        y = np.array([0] * 8 + [1] * 8, dtype=np.float32)
        X[y == 1, :, 10:15] += 0.4
        ages = np.linspace(55, 80, 16)
        parcor = rng.uniform(-0.6, 0.6, size=(16, 12, 8)).astype(np.float32)

        # EXACT SHIFT-INVARIANCE THEOREM: log10(P) + 3.5 -> identical ap_off_centered, ap_exp, osc_resid!
        layer = AnalyticDiffFOOOF(freqs, n_channels=12, use_knee=False)
        xt = torch.tensor(X[:4], dtype=torch.float32)
        o1 = layer(xt)
        o2 = layer(xt + 3.5)
        torch.testing.assert_close(o1["ap_off_centered"], o2["ap_off_centered"], atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(o1["ap_exp"], o2["ap_exp"], atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(o1["osc_resid"], o2["osc_resid"], atol=1e-4, rtol=1e-4)

        for use_knee in (False, True):
            fit = train_partcoh_logfooof(
                X[:12], y[:12], freqs, log_psd_val=X[12:], y_val=y[12:],
                ages_train=ages[:12], ages_val=ages[12:],
                parcor_train=parcor[:12], parcor_val=parcor[12:],
                use_knee=use_knee, epochs=4, batch_size=6, device="cpu",
            )
            preds = predict_partcoh_logfooof(fit["model"], X[12:], ages=ages[12:], parcor=parcor[12:], age_mean=fit["age_mean"])
            self.assertTrue(np.all(np.isfinite(preds["probs"])))
            self.assertEqual(preds["latent_emb"].shape, (4, 8))
            np.testing.assert_allclose(np.mean(preds["ap_off_centered"], axis=1), 0.0, atol=1e-5)

        # All 3 deep end-to-end baselines (EEGNet, ShallowConvNet, FBCNet)
        ep_tr = [rng.normal(0.0, 1.0, size=(2, 12, 500)).astype(np.float32) for _ in range(8)]
        y_ep = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.float32)
        ep_ev = [rng.normal(0.0, 1.0, size=(2, 12, 500)).astype(np.float32) for _ in range(4)]
        for cls_name in ("eegnet", "shallowconvnet", "fbcnet"):
            (pv,) = train_eval_dl_fold(cls_name, ep_tr, y_ep, [ep_ev], epochs=2, batch_size=8, seed=42, device="cpu")
            self.assertEqual(pv.shape, (4,))
            self.assertTrue(np.all((pv >= 0.0) & (pv <= 1.0) & np.isfinite(pv)))

    def test_notebooks_valid_json_and_python_ast(self) -> None:
        nb_dir = ROOT / "notebooks" / "paper3_pd_eeg"
        if not nb_dir.exists():
            nb_dir = ROOT / "notebooks"
        if not nb_dir.exists():
            self.skipTest("notebooks not yet scaffolded.")
        found = sorted(p.name for p in nb_dir.glob("*.ipynb"))
        self.assertGreaterEqual(len(found), 6)
        for name in found:
            nb = json.loads((nb_dir / name).read_text(encoding="utf-8"))
            self.assertEqual(nb.get("nbformat"), 4)
            for cell in nb["cells"]:
                if cell["cell_type"] == "code":
                    src = "".join(cell["source"])
                    clean = "\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith(("!", "%")))
                    ast.parse(clean, filename=name)

    def test_v7_exact_procrustes_hjorth_psi_icc_and_mondrian(self) -> None:
        from papers.paper3_pd_eeg.baselines import TSAAIRMBaseline
        from papers.paper3_pd_eeg.run_v5_jne_upgrades import (
            _hjorth_m1,
            _icc_2_1,
            _true_binwise_coherency_psi,
        )

        # 1. Exact orthogonal subspace alignment: ||R_orth Qt - Qs||_F < 1e-12 & R_orth^T R_orth = I
        rng = np.random.default_rng(7)
        d, k_r = 24, 3
        Bs, _ = np.linalg.qr(rng.normal(size=(d, d)), mode="complete")
        Bt, _ = np.linalg.qr(rng.normal(size=(d, d)), mode="complete")
        for Qs, Qt in ((Bs[:, :k_r], Bt[:, :k_r]), (Bs[:, :k_r], Bs[:, k_r : 2 * k_r])):
            Bs_c, _ = np.linalg.qr(Qs, mode="complete")
            Bt_c, _ = np.linalg.qr(Qt, mode="complete")
            q_s, q_sp = Bs_c[:, :k_r], Bs_c[:, k_r:]
            q_t, q_tp = Bt_c[:, :k_r], Bt_c[:, k_r:]
            Up, _, Vt = np.linalg.svd(q_sp.T @ q_tp, full_matrices=False)
            R_orth = q_s @ q_t.T + q_sp @ (Up @ Vt) @ q_tp.T
            np.testing.assert_allclose(R_orth.T @ R_orth, np.eye(d), atol=1e-12)
            np.testing.assert_allclose(R_orth @ Qt, Qs, atol=1e-12)

        # Smoke-test TSAAIRMBaseline with LogisticRegressionCV
        covs = []
        for i in range(20):
            A = rng.normal(size=(8, 40))
            if i >= 10:
                A[:3] *= 1.8
            covs.append((A @ A.T) / 40.0 + np.eye(8) * 0.05)
        y = np.array([0] * 10 + [1] * 10, dtype=int)
        tsa = TSAAIRMBaseline(align_mode="tsa_pca", pca_dim=6).fit({"broad": covs}, y)
        pr = tsa.predict_proba({"broad": covs[:6]}, align=True)
        self.assertEqual(pr.shape, (6,))
        self.assertTrue(np.all(np.isfinite(pr) & (pr >= 0.0) & (pr <= 1.0)))

        # 2. Hjorth surface-Laplacian M1 invariance to constant common-mode offset
        ch = ["C3", "FC3", "CP3", "C1", "C5", "C4", "FC4", "CP4", "C2", "C6"]
        eeg = rng.normal(size=(4, len(ch), 250))
        lap1 = _hjorth_m1(eeg, ch, "R")
        lap2 = _hjorth_m1(eeg + 17.5, ch, "R")
        np.testing.assert_allclose(lap1, lap2, atol=1e-12)
        self.assertEqual(lap1.shape, (4, 2, 250))

        # 3. True bin-wise coherency Nolte PSI finite and bounded under white noise
        acc = rng.normal(size=(4, 3, 500))
        eeg_long = rng.normal(size=(4, 6, 500))
        psi = _true_binwise_coherency_psi(eeg_long, acc, 250.0, 4.0, 8.0)
        self.assertEqual(psi.shape, (6,))
        self.assertTrue(np.all(np.isfinite(psi)))
        self.assertLess(float(np.max(np.abs(psi))), 3.0)

        # 4. ICC(2,1) exact recovery on identical arrays -> 1.0
        v = rng.normal(size=25)
        ic = _icc_2_1(v, v, n_boot=100, seed=42)
        self.assertAlmostEqual(ic["icc"], 1.0, places=6)



    def test_v8_phipson_smyth_and_unit_scale_tyler(self) -> None:
        from fpcsw.layer3_xai_audit import paired_bootstrap_delta_auroc
        from papers.paper3_pd_eeg.helmert_bures_eeg import build_helmert_basis, fit_naive_pre_helmert_tyler_audit

        rng = np.random.default_rng(7)
        y = np.array([0] * 25 + [1] * 25)
        p_good = np.clip(y * 0.85 + (1 - y) * 0.15 + rng.normal(0, 0.05, 50), 0.01, 0.99)
        p_bad = np.clip((1 - y) * 0.85 + y * 0.15 + rng.normal(0, 0.05, 50), 0.01, 0.99)
        res = paired_bootstrap_delta_auroc(y, p_good, p_bad, n_resamples=200, seed=42)
        self.assertAlmostEqual(res["p_two_sided"], 2.0 / 201.0, places=9)

        X_full = rng.normal(0, 1e-5, size=(19, 500))
        Q19 = build_helmert_basis(19)
        aud_full = fit_naive_pre_helmert_tyler_audit(X_full, Q19, eps_diag=0.0)
        self.assertFalse(aud_full["tyler_singular_or_nan"])
        self.assertEqual(aud_full["raw_rank"], 19)

        X_zero_ref = X_full - X_full[0:1, :]
        aud_zero = fit_naive_pre_helmert_tyler_audit(X_zero_ref, Q19, eps_diag=0.0)
        self.assertTrue(aud_zero["tyler_singular_or_nan"])


    def test_v9_unreg_post_helmert_tyler_and_rpa(self) -> None:
        from papers.paper3_pd_eeg.helmert_bures_eeg import build_helmert_basis, project_helmert_first
        from papers.paper3_pd_eeg.run_v9_strengthening_experiments import _rpa_fit_transform_band, _safe_tyler_fp64

        rng = np.random.default_rng(19)
        X = rng.normal(0.0, 1.0, size=(19, 500))
        x1 = X - X[0:1, :]
        x2 = x1 - x1[1:2, :]
        Q19 = build_helmert_basis(19)

        _, fail_pre, _ = _safe_tyler_fp64(x1, shrinkage=0.0)
        self.assertTrue(fail_pre)
        t1 = project_helmert_first(x1, Q19)
        t2 = project_helmert_first(x2, Q19)
        c1, fail1, cond1 = _safe_tyler_fp64(t1, shrinkage=0.0)
        c2, fail2, _ = _safe_tyler_fp64(t2, shrinkage=0.0)
        self.assertFalse(fail1 or fail2)
        self.assertTrue(np.isfinite(cond1) and cond1 > 1.0)
        rel_err = float(np.linalg.norm(c1 - c2, ord="fro") / np.linalg.norm(c1, ord="fro"))
        self.assertLess(rel_err, 1e-13)

        def _rand_spd(scale: float) -> np.ndarray:
            A = rng.normal(size=(8, 60))
            return scale * ((A @ A.T) / 60.0 + 0.1 * np.eye(8))

        covs_s = [_rand_spd(1.0) for _ in range(12)]
        covs_t = [_rand_spd(2.5) for _ in range(10)]
        Ts, Tt = _rpa_fit_transform_band(covs_s, covs_t, stretch=True)
        self.assertEqual(Ts.shape, (12, 36))
        self.assertEqual(Tt.shape, (10, 36))
        self.assertTrue(np.all(np.isfinite(Ts)) and np.all(np.isfinite(Tt)))


if __name__ == "__main__":
    unittest.main()

