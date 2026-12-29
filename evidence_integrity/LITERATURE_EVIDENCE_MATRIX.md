# LITERATURE_EVIDENCE_MATRIX — Paper #3 (`SpectroHelmert` + `FP-CSW`, v9)

**Audit Date:** 2026-12-29 | **Protocol:** Section 28 (Structured 16+ Field Evidence Matrix)

- **Total rows:** `56` (`48` cited in `v9` `references.bib` + `8` newly discovered competitors/originators/preprints).
- **Review-depth counts:** `{'FULLTEXT_REVIEWED': 21, 'ABSTRACT_OR_METADATA_ONLY': 32, 'DATASET_METADATA_VERIFIED': 3}`.
- **Full machine-readable CSV (19 columns):** [`LITERATURE_EVIDENCE_MATRIX.csv`](LITERATURE_EVIDENCE_MATRIX.csv).
- **Honesty policy:** Unreported fields are explicitly marked `Not reported`. Full-text review is asserted ONLY where verified local `.txt` full texts exist.

## Key `FULLTEXT_REVIEWED` + Newly Discovered Entries
| Key | Depth | Cites | Dataset / N | Reported Results | External Val. | Overlap w/ Paper #3 |
|---|---|---:|---|---|---|---|
| `T3_01` | `FULLTEXT_REVIEWED` | 9 | NatMEG longitudinal PD + HC; exter / 27 PD + 30 HC (4-yr F/ | R^2=0.195 neuro-only; R^2=0.250 w/ clinical baseline; co | Yes (independent N=18 PD | Uses FOOOF (not differentiable); no Helmer |
| `T3_04` | `FULLTEXT_REVIEWED` | 3 | PD w/ LID, PD non-dyskinetic (EPD) / Not reported in dossie | 4-6 Hz wake theta elevated in LID (d=1.54 vs HC, d=0.85  | No | Zero ML/geometry/conformal overlap |
| `T3_06` | `FULLTEXT_REVIEWED` | 2 | OpenNeuro ds004584 (Iowa PD/HC EO  / N=149 PD/HC (100 PD, 4 | RF bal acc 92.02% (AUC 0.994) leaky vs 56.17% (AUC 0.675 | No (Iowa internal only) | Same ds004584 training set; no Helmert/BW/ |
| `T3_10` | `FULLTEXT_REVIEWED` | 0 | Pooled OpenNeuro ds004584 + ds0034 / Pooled Iowa + UNM ON-o | Unimodal EEG 59.5% acc (0.512 AUC) post-GWO; 44.6% (0.38 | No (pooled train/test ac | Uses ds004584 + ds003490 (ON-only); no fro |
| `T3_11` | `FULLTEXT_REVIEWED` | 0 | TD and PIGD PD resting-state EEG ( / Not reported in dossie | Opposite M1 low-beta shifts: PIGD +1.26 dB vs TD -0.20 d | No | Zero ML/geometry/conformal overlap |
| `T3_13` | `FULLTEXT_REVIEWED` | 0 | ds002778 (UCSD), ds003490 (UNM, 1- / 3 cohorts (UCSD 31, UN | Kendall's W=0.599 (HC vs OFF), 0.848 (HC vs ON), 0.781 ( | Cross-cohort statistical | Shares ds003490; no Helmert/BW/PartCoh-Log |
| `T3_14` | `FULLTEXT_REVIEWED` | 0 | OpenNeuro ds002778 (UCSD) / N=31 (15 PD, 16 HC) | Fz outflow LOOCV AUC=0.64; NNI tracks delta-UPDRS-III | No | Different cohort; no Helmert/BW/accel/conf |
| `T3_17` | `FULLTEXT_REVIEWED` | 37 | Multi-task benchmark incl. ds00277 / 4,800 DL trainings acr | Minimal Filt ranked #1 overall; FBCNet slightly favored  | No frozen ds004584->ds00 | Uses ds003490 OFF-only; no Helmert/BW/trem |
| `T3_19` | `FULLTEXT_REVIEWED` | 28 | 5-center invasive STN-LFP cohort ( / N=119 PD patients | Relative power inflated beta d by 170% via denominator c | Multicenter pooling (no  | LFP (not scalp EEG); no ML/conformal |
| `T3_20` | `FULLTEXT_REVIEWED` | 26 | Real-world clinical resting EEG / N=532 | ApExp flattens -0.003 to -0.004/yr; alpha peak -0.015 Hz | No | Zero ML/geometry/conformal overlap |
| `T3_23` | `FULLTEXT_REVIEWED` | 19 | OpenNeuro ds004504 / ds006036 + OS / N=88 AHEPA + N=109 OSF | 88.4% / 87.9% zero-shot acc on OSF; cosine leakage check | Yes (independent OSF N=1 | Shares ds004504; different task (AD vs PD) |
| `T3_24` | `FULLTEXT_REVIEWED` | 18 | Essential tremor MEG + VIM-LFP + E / Not reported in dossie | EMG-M1 r=0.72; VIM-M1 beta r=-0.56; tremor peaks 4.4-5.1 | No | Closest tremor-accel paper, distinct disea |
| `T3_30` | `FULLTEXT_REVIEWED` | 80 | OpenNeuro ds004584 (Iowa) + prospe / N=149 Iowa + N=32 exte | MoCA rho=0.68 CV/ext (0.70 LOOCV, R^2=0.46); external AU | Yes (same-institution se | Same ds004584; no Helmert/BW/UNM/tremor/co |
| `T3_31` | `FULLTEXT_REVIEWED` | 55 | TUAB (n=1,360) + TDBRAIN (n=1,134- / N>2,494 clinical EEGs | Autoreject helps ML; ICA consistently drops AUC/R^2 (-0. | No PD cohort | PCA rank-reduction vs Helmert Q; no PD/tre |
| `T3_34` | `FULLTEXT_REVIEWED` | 498 | OpenNeuro ds004504 (Thessaloniki,  / N=88 (36 AD, 23 FTD, 2 | CC0 public BIDS EEG dataset w/ MMSE | Not applicable | Dataset reference |
| `T3_37` | `FULLTEXT_REVIEWED` | 336 | Simulated + empirical neural spect / Not reported in dossie | 1 Hz lower border lets delta hijack fit; notch filters i | Not applicable | Methodological anchor |
| `T3_40` | `FULLTEXT_REVIEWED` | 44 | 18 public BCI datasets (ERP/MI/SSV / 18 BCI databases | Improves cross-subject/database BCI transfer via Procrus | Cross-database BCI (non- | Closest geometric transfer paper; AIRM tan |
| `T3_41` | `FULLTEXT_REVIEWED` | 36 | OpenNeuro ds002778 (UCSD) / N=31 (15 PD ON/OFF, 16 | No significant OFF vs ON cortical beta (p=0.074, 0.094); | No | No ML/Helmert/BW/accel/conformal |
| `T3_43` | `FULLTEXT_REVIEWED` | 2857 | Simulated + human EEG/MEG/LFP data / Multi-dataset validati | Decouples oscillatory peaks from 1/f offset/exponent/kne | Not applicable (tool pap | Offline FOOOF vs 4-step unrolled IRLS |
| `T3_44` | `FULLTEXT_REVIEWED` | 105 | TUH (n=1,385) + Cam-CAN (n=643 MEG / N>2,000 recordings | Diagnoses CAR/ICA rank deficiency crashing AIRM; reduced | Cross-modality benchmark | Rank-deficiency fix via PCA vs determinist |
| `NEW_RODRIGUES2019` | `ABSTRACT_OR_METADATA_ONLY` | 326 | 8 public BCI datasets (3 paradigms / 243 subjects | Not reported in abstract snippet | Yes (multi-dataset BCI,  | Originator of RPA comparator |
| `NEW_ZANINI2018` | `ABSTRACT_OR_METADATA_ONLY` | 557 | BCI datasets / Not reported in snippe | Not reported in snippet | Non-PD BCI | Originator of DCT comparator |
| `NEW_BROOKSHIRE2024` | `ABSTRACT_OR_METADATA_ONLY` | 279 | AD EEG + epilepsy seizure EEG / 2 datasets + lit surve | Segment holdout strongly overestimates unseen-subject pe | No | Complements T3_06 |
| `NEW_IMU2023` | `ABSTRACT_OR_METADATA_ONLY` | 53 | UNM (train) + Iowa (external test) / UNM n=54 train; Iowa n | 80.4% patient-level internal (72.7% epoch); 82.8% extern | Yes (UNM n=54 -> Iowa n= | Uses same two public sites in reverse; hig |
| `NEW_CERCOR2023` | `ABSTRACT_OR_METADATA_ONLY` | 41 | Healthy young adults (EO, EC, 3 ta / N=49 | Aperiodic ICC>0.70; periodic ICC>0.66; notes poor SpecPa | No | Supports ICC evaluation & EO caution |
| `NEW_TNSRE2025_FR` | `ABSTRACT_OR_METADATA_ONLY` | 14 | EEG, LFP, intracortical recordings / Not reported in abstra | Aperiodic exponent depends on fit frequency range | Not reported | Methodological caution |
| `NEW_BIORXIV2026_NN` | `ABSTRACT_OR_METADATA_ONLY` | 5 | EEG recordings / Not reported in abstra | Non-neural sources systematically impact aperiodic EEG p | Not reported | Supports P1-P3 artifact audit |
| `NEW_ARXIV2026_CP` | `ABSTRACT_OR_METADATA_ONLY` | 0 | EEG classification case study / Not reported | Not reported | Not reported | Track for peer-reviewed publication |
