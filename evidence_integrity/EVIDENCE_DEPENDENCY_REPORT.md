# EVIDENCE_DEPENDENCY_REPORT — Paper #3 (`SpectroHelmert` + `FP-CSW`, v9)

**Audit Date:** 2026-12-29 | **Protocol:** Section 23 (Evidence Dependency and Citation-Chain Verification)

## 1. Purpose
Trace foundational claims in Paper #3 (`paper3_spectrohelmert_jne_v9.tex`) back to original primary publications, expose secondary-citation hops, detect circular citation risks, map participant-cohort reuse across apparently independent studies, and verify whether any foundational work has been corrected or retracted.

## 2. Retraction & Correction Status of Dependency Chain
- **Live check (Crossref + DataCite + OpenAlex + PubMed E-utilities, 2026-12-29):** **`0/48` cited references are retracted** and **`0/48` carry errata or correction notices** (see `CITATION_VERIFICATION_REPORT.json`).
- **Preprint / Thesis provenance:**
  - `REF_MANE2021` (`FBCNet`): verified as **arXiv preprint `2104.01233`** (412 OpenAlex cites; no separate journal publication of the FBCNet paper found; its earlier precursor is *IEEE EMBC 2020*, `10.1109/embc44109.2020.9175874`, *"A Multi-view CNN with Novel Variance Layer for Motor Imagery Brain Computer Interface"*).
  - `REF_BURG1975` (Burg PhD thesis, Stanford Univ.): no DOI; OpenAlex title search surfaces follow-up papers (1974–1982) rather than the thesis record itself (`openalex=1980` benign mismatch).

## 3. Foundational Claim Tracing & Secondary-Citation Gaps
| Foundational Claim in Paper #3 `v9` | Cited in `v9` | True Primary Originator (Verified via Snowball/API) | Status / Action |
|---|---|---|---|
| **Riemannian Procrustes Analysis (`RPA`)** | `JNE_NILSSON2026` (2026) | **Rodrigues, Jutten & Congedo (2019)**, *IEEE TBME* (`10.1109/tbme.2018.2889705`, online 2018, 326 cites) | **SECONDARY-CITATION GAP:** Add primary citation to `references.bib` in camera-ready revision (logged in `HUMAN_REVIEW_REQUIRED.md`). |
| **Direct Testing / Covariance Recentering (`DCT`) & Riemannian Transfer Learning** | `T3_40` (Bleuzé 2022) | **Zanini et al. (2018)**, *IEEE TBME* (`10.1109/tbme.2017.2742541`, online 2017, 557 cites) | **SECONDARY-CITATION GAP:** Add primary citation to `references.bib` (logged in `HUMAN_REVIEW_REQUIRED.md`). |
| **Riemannian Tangent-Space Classification of EEG Covariances** | `T3_40`, `T3_44`, `T3_31` | **Barachant et al. (2012/2013)**, *IEEE TBME* (`10.1109/tbme.2011.2172210`, 1,298 cites) | **SECONDARY-CITATION GAP:** Optional foundational citation if space allows. |
| **Window / Segment Leakage in Clinical DL-EEG** | `T3_06` (Aggul 2026) | **Brookshire et al. (2024)**, *Front. Neurosci.* (`10.3389/fnins.2024.1373515`, 279 cites) | **CONTEXTUAL UPGRADE:** Aggul 2026 directly tests PD (`ds004584`), whereas Brookshire 2024 is the widely cited translational EEG originator; recommend citing alongside `T3_06`. |
| **Bures–Wasserstein Metric & Geodesics on SPD Matrices** | `REF_BHATIA2019` (2019) | Bhatia, Jain & Lim (2019), *Expositiones Mathematicae* (`10.1016/j.exmath.2018.01.002`, 611 cites) | **DIRECTLY TRACED (Primary).** |
| **Aperiodic `1/f` + Periodic Parameterization (`FOOOF`/`specparam`)** | `T3_43` (Donoghue 2020) | Donoghue et al. (2020), *Nat. Neurosci.* (`10.1038/s41593-020-00744-x`, 2,857 cites) | **DIRECTLY TRACED (Primary).** |
| **Imaginary Coherence / Zero-Lag Suppression & PSI** | `REF_NOLTE2004`, `REF_NOLTE2008` | Nolte et al. (2004) *Clin. Neurophysiol.*; Nolte et al. (2008) *PRL* | **DIRECTLY TRACED (Primary).** Note: review depth locally is `ABSTRACT_OR_METADATA_ONLY`. |
| **Conformal Prediction & Jackknife+ / CV+** | `REF_VOVK2005`, `REF_BARBER2021` | Vovk et al. (2005); Barber et al. (2021), *Ann. Stat.* (`10.1214/20-aos1965`) | **DIRECTLY TRACED (Primary).** Note: distribution-shift extension **Barber et al. (2023)** (*Ann. Stat.*, `10.1214/23-aos2276`, 1,497 cites) discovered via snowballing; recommend citing when discussing exchangeability breakdown under site shift. |
| **Tyler's Distribution-Free Scatter M-Estimator** | `REF_TYLER1987` | Tyler (1987), *Ann. Stat.* (`10.1214/aos/1176350263`) | **DIRECTLY TRACED (Primary).** |
| **Hjorth Orthogonal Surface Laplacian** | `REF_HJORTH1975` | Hjorth (1975), *Electroencephalogr. Clin. Neurophysiol.* (`10.1016/0013-4694(75)90056-5`) | **DIRECTLY TRACED (Primary).** |
| **Standardized Reference-Free EEG (`REST` / Infinite Reference)** | *Not cited in `v9`* | Yao (2001) / Hu et al. (2018–2019) (note: `0` hits in automated keyword sweep; identified conceptually in domain review) | **CONCEPTUAL ORIGINATOR NOTE:** Distinct from Helmert (`REST` uses forward head model leadfield; Helmert is purely algebraic/data-independent). Clarify if researcher wishes to add a reference (verify DOI manually before citing). |
| **Confounding Permutation Test & Identity Confounding** | `REF_CHAIBUBNETO2019`, `REF_CHAIBUBNETO2019KDD` | Chaibub Neto et al. (2019) *npj Digit. Med.* & *KDD* | **DIRECTLY TRACED (Primary).** |

## 4. Cohort Reuse & Hidden Overlap Dependency Map (Section 23)
Apparently independent publications in the PD-EEG literature repeatedly reuse **the same 4 public OpenNeuro/legacy cohorts**, creating an illusion of independent generalization if counted naively:

| Underlying Dataset | Site & Cohort | Paper #3 `v9` Role | Other Literature Papers Reusing Same Subjects | Dependency Risk |
|---|---|---|---|---|
| **Iowa `ds004584`** | Univ. of Iowa (`N=149`: 100 PD ON, 49 HC; `Pz` ref) | Primary training / 8-fold CV | `T3_06`, `T3_10` (pooled w/ UNM), `T3_30` (+28-subj Iowa subset in `T3_18`, `T3_22`, `T3_39`, and `10.1016/j.imu.2023.101352` external test!) | **HIGH:** `ds007020` = 100% overlap (**excluded**). Any comparison to `T3_06`/`T3_10`/`T3_30`/`imu.2023` shares Iowa participants. |
| **UNM `ds003490`** | Univ. of New Mexico (`N=50`: 25 PD ON/OFF + 25 HC; `CPz` ref + 3-ax accel) | Frozen external test (`75` sessions) | `T3_10` (ON-only), `T3_13` (1-min EO), `T3_17` (OFF-only), `T3_36` (oddball), `T3_38` (UNM `d002`), and `10.1016/j.imu.2023.101352` (train `n=54`) | **HIGH:** Same 25 PD / 25 HC reappear across 6+ papers under different preprocessing/medication subsets! Small-$N$ benchmark reuse does **not** prove universal clinical generalizability. |
| **UCSD `ds002778`** | UC San Diego (`N=31`: 15 PD ON/OFF + 16 HC) | **Excluded** (author anti-ML caution) | `T3_13`, `T3_14`, `T3_17`, `T3_18`, `T3_22`, `T3_26`, `T3_38`, `T3_39`, `T3_41` | **CRITICAL:** Heavily over-mined leaky benchmark (`96.7–99.9%` window-leakage inflation across multiple papers). |
| **AHEPA `ds004504` / `ds006036`** | Thessaloniki (`N=88`: 36 AD, 23 FTD, 29 CN; `A1–A2` ref) | Track-2 open-set OOD (`ds004504` EC only; `ds006036` excluded) | `T3_17`, `T3_21`, `T3_23`, `T3_34` | **MODERATE:** `ds006036` shares the same 88 subjects as `ds004504` (photic stimulation protocol; properly excluded from resting EEG). |

## 5. Circularity & Benchmark-Concentration Findings
1. **No circular citation loops detected** in the `v9` empirical proof chain (`DATA_PROVENANCE_MANIFEST` → executed Python/notebooks → `v8`/`v9` JSONs → manuscript tables).
2. **Literature benchmark concentration warning:** Every major public PD resting-EEG ML benchmark draws from only **two** 60+ channel cohorts (`ds004584`, `ds003490`) plus **one** tiny 32-channel cohort (`ds002778`). Paper #3 `v9` explicitly discloses that its findings establish cross-site transfer behavior between Iowa and UNM (plus AHEPA open-set specificity), **not** universal multi-continent clinical generalizability.
3. **One foundational paper caveat (`T3_19` Gerster et al. 2025):** Its 170% relative-power distortion warning derives from **invasive subthalamic nucleus LFP**, not scalp EEG. Paper #3 `v9` already discloses this explicitly in the Introduction (`"noting that [T3_19] analyzed subthalamic local field potentials"`).
