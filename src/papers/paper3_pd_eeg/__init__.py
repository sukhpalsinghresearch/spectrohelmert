"""Paper #3: PD Resting EEG, Tremor Coherence & Dopaminergic ON/OFF Shift (v5).

Algorithms:
- `PartCoh-LogFOOOF` (`fp32`, `TF32=False`): Fixed-mode `[2,45] Hz` log10-FOOOF +
  aperiodic-subtracted oscillatory peaks + scalp-centered `ApOff` + HC age-residualized `ApExp`
  + differentiable Burg/PARCOR reflection poles + 200-surrogate Two-Bound Nolte vs Wiener accel.
- `Helmert-BuresEEG` (`fp64` CPU LAPACK): zero-ref re-insertion -> PROJECT FIRST via
  orthonormal `(C-1)`-D Helmert Q -> post-Helmert Huber/Tyler scatter -> zero-label BW transport.
- `FP-CSW` Bidirectional ON/OFF Conformal Gate (`fp64`).
"""

from .baselines import (
    FOOOFLogRegBaseline,
    JNE2026SixBiomarkerBaseline,
    LEAPDBaseline,
    MorletOASPCABaseline,
    TSAAIRMBaseline,
    extract_jne2026_six_biomarkers,
    run_window_leakage_audit,
)
from .bids_audit import (
    ALLOWED_DATASETS,
    COMMON_19_10_20,
    DATASET_SPECS,
    EXCLUDED_DATASETS,
    assert_dataset_allowed,
    assert_zero_subject_overlap,
    build_table1_forensic_manifest,
    compute_accel_tremor_snr,
    download_openneuro_s3,
    flag_rest_tremor_positive,
    identify_accel_and_non_eeg_channels,
    load_ds003490_extra_clinical_xlsx,
    make_stratified_8fold_splits,
    parse_ds003490_manifest,
    parse_ds004504_manifest,
    parse_ds004584_manifest,
    parse_rest_eo_ec_intervals,
)
from .conformal_eval import (
    compute_risk_coverage_curve,
    demographic_subgroup_audit,
    evaluate_bidirectional_on_off_conformal,
    evaluate_open_set_cross_disorder,
    moca_stratified_iowa_audit,
    paired_on_off_wilcoxon_audit,
    train_test_cosine_similarity_audit,
)
from .helmert_bures_eeg import (
    HelmertBuresEEG,
    airm_tangent_vectorize,
    band_filter_and_helmert_covs,
    build_helmert_basis,
    bures_frechet_barycenter,
    bures_monge_map,
    bures_tangent_vectorize,
    bures_transport_spd,
    bures_wasserstein_distance,
    canonicalize_ch_name,
    epoch_huber_band_covs_fp64,
    fit_huber_tyler_spd_fp64,
    fit_naive_pre_helmert_tyler_audit,
    helmert_re_ref_and_cov,
    insert_zero_ref_and_order,
    project_helmert_first,
    reconcile_common_10_10_union,
)
from .preprocessing_csd import (
    DEFAULT_BANDS,
    AgeResidualizer,
    compute_cross_spectral_matrices_fp64,
    compute_epoch_unified_psd_csd_fp64,
    compute_surrogate_corrected_attribution_fp64,
    compute_welch_psd_fp64,
    extract_multichannel_log_fooof,
    extract_paper3_recording_worker,
    fit_log_fooof_channel_fp64,
    partialize_psd_two_bound_fp64,
    preprocess_eeg_arm,
    preprocess_eeg_epochs_arm,
)
from .spectrohelmert import (
    SpectroHelmertFusion,
    compute_clinical_correlations,
    compute_cohens_d_sign_consistency,
    compute_paired_delong_and_holm,
    compute_split_half_icc,
    run_chaibub_neto_battery,
)

__all__ = [
    "ALLOWED_DATASETS",
    "EXCLUDED_DATASETS",
    "DATASET_SPECS",
    "assert_dataset_allowed",
    "assert_zero_subject_overlap",
    "download_openneuro_s3",
    "parse_ds004584_manifest",
    "parse_ds003490_manifest",
    "identify_accel_and_non_eeg_channels",
    "load_ds003490_extra_clinical_xlsx",
    "make_stratified_8fold_splits",
    "parse_rest_eo_ec_intervals",
    "compute_accel_tremor_snr",
    "flag_rest_tremor_positive",
    "build_table1_forensic_manifest",
    "canonicalize_ch_name",
    "reconcile_common_10_10_union",
    "insert_zero_ref_and_order",
    "build_helmert_basis",
    "project_helmert_first",
    "fit_huber_tyler_spd_fp64",
    "fit_naive_pre_helmert_tyler_audit",
    "bures_wasserstein_distance",
    "bures_frechet_barycenter",
    "bures_monge_map",
    "bures_transport_spd",
    "bures_tangent_vectorize",
    "helmert_re_ref_and_cov",
    "band_filter_and_helmert_covs",
    "HelmertBuresEEG",
    "DEFAULT_BANDS",
    "preprocess_eeg_arm",
    "compute_welch_psd_fp64",
    "fit_log_fooof_channel_fp64",
    "extract_multichannel_log_fooof",
    "extract_paper3_recording_worker",
    "AgeResidualizer",
    "compute_cross_spectral_matrices_fp64",
    "partialize_psd_two_bound_fp64",
    "compute_surrogate_corrected_attribution_fp64",
    "FOOOFLogRegBaseline",
    "TSAAIRMBaseline",
    "MorletOASPCABaseline",
    "LEAPDBaseline",
    "JNE2026SixBiomarkerBaseline",
    "extract_jne2026_six_biomarkers",
    "run_window_leakage_audit",
    "evaluate_bidirectional_on_off_conformal",
    "paired_on_off_wilcoxon_audit",
    "train_test_cosine_similarity_audit",
    "demographic_subgroup_audit",
    "moca_stratified_iowa_audit",
]

try:
    from .baselines import EEGNetBaseline, train_eval_eegnet_fold
    from .partcoh_logfooof import (
        DiffLogFOOOFLayer,
        DiffPARCOREncoder,
        PartCohLogFOOOFNet,
        burg_parcor_features_np,
        predict_partcoh_logfooof,
        train_partcoh_logfooof,
    )

    __all__.extend(
        [
            "EEGNetBaseline",
            "train_eval_eegnet_fold",
            "DiffLogFOOOFLayer",
            "DiffPARCOREncoder",
            "PartCohLogFOOOFNet",
            "burg_parcor_features_np",
            "train_partcoh_logfooof",
            "predict_partcoh_logfooof",
        ]
    )
except ImportError:  # Allow CPU-only / non-PyTorch imports for NB01/NB02/Helmert-BuresEEG
    pass
