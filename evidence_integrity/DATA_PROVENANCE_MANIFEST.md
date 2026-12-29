# DATA_PROVENANCE_MANIFEST — Paper #3 (`SpectroHelmert` + `FP-CSW`, v9)

**Audit Date:** 2026-12-29 | **Protocol:** Section 22 (Scientific Evidence Integrity)

## 1. Dataset Provenance, Versioning & Licensing
| Dataset | Version | DOI | License | Role | Local Raw Status |
|---|---|---|---|---|---|
| OpenNeuro `ds004584` (Iowa) | `v1.0.0` | `10.18112/openneuro.ds004584.v1.0.0` | CC0-1.0 | Primary Train / 10-fold CV | Local (`1,070` files, `298` `.set`/`.fdt`, `3.08 GB` binaries) |
| OpenNeuro `ds003490` (UNM) | `v1.1.0` | `10.18112/openneuro.ds003490.v1.1.0` | CC0-1.0 | Frozen External Test (EO primary, EC secondary) | Local (`631` files, `150` `.set`/`.fdt`, `6.27 GB` binaries) |
| OpenNeuro `ds004504` (AHEPA) | `v1.0.8` | `10.18112/openneuro.ds004504.v1.0.8` | CC0-1.0 | Track-2 OOD Stress Test (19 ch, AD/FTD/HC) | Colab/Drive only (verified locally via hashed `v2_manifest_ahepa.csv` & `v2_t2_19ch_ahepa_EC_P1.pkl`) |

**Enforced Exclusions:** `ds007020` (100% overlap with `ds004584` + privacy hazard); `ds002778` (author anti-ML warning).

## 2. Manifest Forensic Verification (Zero Duplication, Zero Cross-Site Overlap, Zero Imputation)
| Cohort | Recordings | Unique Subjects | Dup `(subj,ses)` | Groups (unique subj) | Online Ref | Age Mean±SD (missing) |
|---|---|---|---|---|---|---|
| IOWA | 149 | 149 | 0 | `{'HC': 49, 'PD': 100}` | `['Pz']` | 69.32±7.97 (miss=0) |
| UNM | 75 | 50 | 0 | `{'HC': 25, 'PD': 25}` | `['CPz']` | 69.5±9.07 (miss=0) |
| AHEPA | 88 | 88 | 0 | `{'AD': 36, 'CN': 29, 'FTD': 23}` | `['A1 A2']` | 66.17±7.36 (miss=0) |

- **Cross-cohort `subject_id` overlap:** Iowa∩UNM = `0`, Iowa∩AHEPA = `0`, UNM∩AHEPA = `0`.
- **Cross-cohort `raw_id` overlap:** Iowa∩UNM = `0`.
- **UNM Tremor+ stratification:** `9` recordings, `6` unique PD subjects (`6` unique subjects overall; stratum counts `{'PD_NonTremulous': 41, 'HC': 25, 'PD_RestTremor+': 9}`).
- **Real vs. Synthetic Taxonomy:** `312` real clinical EEG recordings (`149 + 75 + 88`). `0` imputed patient measurements. `0` synthetic patient records in training/evaluation. Circular time-shift surrogates (`200` per PD recording) are used strictly as phase-preserving statistical null controls in Wiener partialization.
- **Non-finite JSON entries scan (`v8` + `v9`):** `0` non-finite entries found (expectedly inspected below).

## 3. Flagged & Documented Statistical Anomalies
- **ANOM-01 — Pre-Helmert unregularized Tyler scatter NaN singularity:** v9_table4_rankfix_controls.json: pre_helmert_tyler_unreg produced 312/312 NaN across Iowa/UNM/AHEPA due to rank-deficient online-reference covariance (zero row/col -> singular matrix). *Interpretation:* Expected mathematical behavior motivating post-Helmert projection; NOT data corruption.
- **ANOM-02 — Post-Helmert RPA P3 inverted internal/external AUROC gap:** v9_per_split_sensitivity_all_arms_and_rpa.json: Post-Helmert RPA under P3 achieved Iowa OOF 0.602 vs mean external 0.821 (EO-OFF 0.870, EC-OFF 0.837). *Interpretation:* Flagged for careful investigation and conservative reporting in v9: unsupervised source-target Procrustes re-centering aligns covariance geometry across sites, but high external gain (+0.219 above Iowa OOF) on small UNM test sets (n=25 PD/25 HC) reflects variance/shift effects and should NOT be misframed as a calibrated clinical model.
- **ANOM-03 — CAR + drop-last vs Post-Helmert condition number reversal under shrinkage:** v9_table4_rankfix_controls.json: Unregularized (alpha=0.0) Post-Helmert achieves 1.3-4.5x lower kappa than CAR+drop-last; under alpha=0.05 shrinkage, CAR+drop-last achieves lower kappa on Iowa/UNM (581/721 vs 1035/1292). *Interpretation:* Explicitly reported in v9 Table 4 / text to avoid overclaiming universal conditioning dominance.
- **ANOM-04 — ShallowConvNet inverted polarity after matched affine calibration:** v9_matched_calibration_table3.json: ShallowConvNet yielded mean slope a=0.125, intercept b=-0.412, ext bal acc 60.0% (Sn 16-32%, Sp 92-100%). *Interpretation:* Indicates weak/inverted cross-site log-odds alignment under frozen transfer rather than a bug; reported transparently in Table 3 / Table S16.

## 4. SHA-256 Checksum Inventory (Key Metadata, Checkpoints, Results & v9 Deliverables)
| Category | File | Bytes | SHA-256 (prefix 16…full in JSON) |
|---|---|---|---|
| `raw_bids_metadata:ds004584` | `work_local\raw_data\paper3_pd_eeg\ds004584\.gitattributes` | 385 | `8a59773996a80c81…` |
| `raw_bids_metadata:ds004584` | `work_local\raw_data\paper3_pd_eeg\ds004584\CHANGES` | 35 | `bd60cbafdd8c9e72…` |
| `raw_bids_metadata:ds004584` | `work_local\raw_data\paper3_pd_eeg\ds004584\dataset_description.json` | 504 | `fc5928408c4930c1…` |
| `raw_bids_metadata:ds004584` | `work_local\raw_data\paper3_pd_eeg\ds004584\participants.json` | 615 | `6913c5b45c2bb8b9…` |
| `raw_bids_metadata:ds004584` | `work_local\raw_data\paper3_pd_eeg\ds004584\participants.tsv` | 5,915 | `f4ead5d1590e0a8f…` |
| `raw_bids_metadata:ds004584` | `work_local\raw_data\paper3_pd_eeg\ds004584\README` | 259 | `4b22718f92c91b98…` |
| `raw_bids_metadata:ds004584` | `work_local\raw_data\paper3_pd_eeg\ds004584\task-Rest_events.json` | 2 | `4f53cda18c2baa0c…` |
| `raw_bids_metadata:ds003490` | `work_local\raw_data\paper3_pd_eeg\ds003490\.gitattributes` | 284 | `c255934f64aea785…` |
| `raw_bids_metadata:ds003490` | `work_local\raw_data\paper3_pd_eeg\ds003490\annex-uuid` | 36 | `a34b969a7fdde4f6…` |
| `raw_bids_metadata:ds003490` | `work_local\raw_data\paper3_pd_eeg\ds003490\CHANGES` | 34 | `da40213184fd1a58…` |
| `raw_bids_metadata:ds003490` | `work_local\raw_data\paper3_pd_eeg\ds003490\dataset_description.json` | 306 | `7315a4df0ab1563c…` |
| `raw_bids_metadata:ds003490` | `work_local\raw_data\paper3_pd_eeg\ds003490\participants.json` | 476 | `2332d6f700de79fb…` |
| `raw_bids_metadata:ds003490` | `work_local\raw_data\paper3_pd_eeg\ds003490\participants.tsv` | 1,699 | `e435a5d9b6906ad7…` |
| `raw_bids_metadata:ds003490` | `work_local\raw_data\paper3_pd_eeg\ds003490\README` | 820 | `11d3cfc63b662058…` |
| `manifest_csv` | `checkpoints\paper3_pd_eeg\v2_manifest_ahepa.csv` | 45,772 | `9b7bce4f4fb95b65…` |
| `manifest_csv` | `checkpoints\paper3_pd_eeg\v2_manifest_iowa.csv` | 87,261 | `fc9df6cd45649719…` |
| `manifest_csv` | `checkpoints\paper3_pd_eeg\v2_manifest_unm.csv` | 65,191 | `8207c17aa4186a70…` |
| `features_pkl_P1_hash` | `checkpoints\paper3_pd_eeg\v2_features_iowa_EO_P1.pkl` | 335,768,692 | `b860737951fb53f5…` |
| `features_pkl_P1_hash` | `checkpoints\paper3_pd_eeg\v2_features_unm_EC_P1.pkl` | 158,385,318 | `e221784ded754750…` |
| `features_pkl_P1_hash` | `checkpoints\paper3_pd_eeg\v2_features_unm_EO_P1.pkl` | 166,625,660 | `597140265b01c344…` |
| `track2_19ch_pkl` | `checkpoints\paper3_pd_eeg\v2_t2_19ch_ahepa_EC_P1.pkl` | 55,334,137 | `5df5b84373ac4ee4…` |
| `track2_19ch_pkl` | `checkpoints\paper3_pd_eeg\v2_t2_19ch_iowa_EO_P1.pkl` | 93,690,734 | `2e9b1ac28a30c5c5…` |
| `track2_19ch_pkl` | `checkpoints\paper3_pd_eeg\v2_t2_19ch_unm_EC_P1.pkl` | 43,845,366 | `a02e31e8b3ddfae9…` |
| `track2_19ch_pkl` | `checkpoints\paper3_pd_eeg\v2_t2_19ch_unm_EO_P1.pkl` | 44,342,534 | `8f03123847ee678a…` |
| `v9_perfold_logits_npz` | `checkpoints\paper3_pd_eeg\v9_p1_stream1_perfold_logits.npz` | 11,596 | `53f5580168c1fc94…` |
| `common_channel_list` | `checkpoints\paper3_pd_eeg\v2_common_61_channels.json` | 523 | `da96571f1d25c74f…` |
| `v8_result_json` | `results\paper3_pd_eeg\v8\v8_full_precision_ranks_and_holm.json` | 36,765 | `0de6034e92c8c49f…` |
| `v8_result_json` | `results\paper3_pd_eeg\v8\v8_real_helmert_swap.json` | 1,994 | `2bba27b640abb627…` |
| `v8_result_json` | `results\paper3_pd_eeg\v8\v8_track2_ahepa_fixed.json` | 7,275 | `91a6f69509b845ca…` |
| `v8_result_json` | `results\paper3_pd_eeg\v8\v8_transductive_per_split_sensitivity.json` | 1,347 | `5a97fe7ed7828262…` |
| `v8_result_json` | `results\paper3_pd_eeg\v8\v8_tremor_unique_subject.json` | 2,736 | `9f0761c3b9035df5…` |
| `v8_result_json` | `results\paper3_pd_eeg\v8\v8_youden_and_icc_tiers.json` | 6,173 | `aa51a81a0566081a…` |
| `v9_result_json` | `results\paper3_pd_eeg\v9\v9_matched_calibration_table3.json` | 14,378 | `84452691b72396cc…` |
| `v9_result_json` | `results\paper3_pd_eeg\v9\v9_per_split_sensitivity_all_arms_and_rpa.json` | 6,710 | `e934e00c28126366…` |
| `v9_result_json` | `results\paper3_pd_eeg\v9\v9_stream1_ablations_and_tremor_impact.json` | 14,461 | `e2d5692676636ab6…` |
| `v9_result_json` | `results\paper3_pd_eeg\v9\v9_table4_rankfix_controls.json` | 5,075 | `def945b2a55120aa…` |
| `v9_result_json` | `results\paper3_pd_eeg\v9\v9_true_perfold_stream1_cvplus.json` | 13,518 | `b9a884b778df8b07…` |
| `v9_final_package` | `PAPER3_JNE_V9_FINAL_PACKAGE\paper3_spectrohelmert_jne_v9.pdf` | 739,657 | `f3ca8265d200d992…` |
| `v9_final_package` | `PAPER3_JNE_V9_FINAL_PACKAGE\paper3_spectrohelmert_jne_v9.tex` | 73,353 | `c058d2e4f5daa3d0…` |
| `v9_final_package` | `PAPER3_JNE_V9_FINAL_PACKAGE\supplementary_paper3_jne_v9.pdf` | 349,124 | `4ab3d8c2b0b68244…` |
| `v9_final_package` | `PAPER3_JNE_V9_FINAL_PACKAGE\supplementary_paper3_jne_v9.tex` | 38,822 | `cd2c9635935ac926…` |
| `v9_final_package` | `PAPER3_JNE_V9_FINAL_PACKAGE\references.bib` | 20,561 | `1e9d181a37fa4f93…` |
| `v9_final_package` | `PAPER3_JNE_V9_FINAL_PACKAGE\Paper3_SpectroHelmert_JNE_v9_Overleaf.zip` | 750,539 | `0f29131351b8e748…` |
| `v9_final_package` | `PAPER3_JNE_V9_FINAL_PACKAGE\GA_SpectroHelmert_JNE.png` | 538,512 | `3bd7dff902ca80bb…` |
