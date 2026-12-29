# LITERATURE_SEARCH_LOG — Paper #3 (`SpectroHelmert` + `FP-CSW`, v9)

**Search Date:** 2026-12-29 | **Protocol:** Sections 24–27 (Multi-Source Discovery, Broad-to-Narrow, Snowballing, AI-Assisted Screening)

## 1. Accessible Databases Queried Live (21 Queries)
| Query ID | Database | Category | Query | Total Hits | Retrieved | Status |
|---|---|---|---|---:|---:|---|
| `OA-01` | OpenAlex | `concept_pair:PD_EEG_aperiodic` | `Parkinson resting EEG aperiodic FOOOF specparam` | 62 | 25 | `OK` |
| `OA-02` | OpenAlex | `adversarial:helmert_ref_free_SPD` | `Helmert OR reference-free EEG covariance Riemannian SPD` | 16687 | 25 | `OK` |
| `OA-03` | OpenAlex | `adversarial:BW_EEG` | `Bures-Wasserstein EEG covariance domain adaptation` | 56 | 25 | `OK` |
| `OA-04` | OpenAlex | `concept_pair:PD_tremor_coherence` | `Parkinson EEG accelerometer tremor coherence partialization` | 158 | 25 | `OK` |
| `OA-05` | OpenAlex | `adversarial:conformal_neuro_EEG` | `conformal prediction EEG Parkinson OR dementia OR Alzheimer` | 2147486 | 25 | `OK` |
| `OA-06` | OpenAlex | `concept_pair:RPA_TSA_EEG` | `Riemannian Procrustes alignment tangent space EEG cross-site transfer` | 25 | 25 | `OK` |
| `OA-07` | OpenAlex | `concept_pair:EEG_leakage` | `window leakage subject-independent clinical EEG machine learning` | 4383 | 25 | `OK` |
| `OA-08` | OpenAlex | `counterevidence:preprocessing_degradation` | `EEG preprocessing ICLabel autoreject deep learning benchmark degradation` | 6 | 6 | `OK` |
| `PM-01` | PubMed | `concept_pair:PD_EEG_aperiodic` | `("Parkinson disease"[Title/Abstract] OR Parkinson[Title/Abstract]) AND EEG[Title/Abst` | 18 | 18 | `OK` |
| `PM-02` | PubMed | `concept_pair:EEG_tremor_coherence` | `EEG[Title/Abstract] AND (tremor[Title/Abstract] AND accelerometer[Title/Abstract]) AN` | 1 | 1 | `OK` |
| `PM-03` | PubMed | `adversarial:riemannian_ref_free` | `EEG[Title/Abstract] AND ("Riemannian"[Title/Abstract] OR "Bures-Wasserstein"[Title/Ab` | 21 | 20 | `OK` |
| `PM-04` | PubMed | `adversarial:conformal_EEG` | `"conformal prediction"[Title/Abstract] AND EEG[Title/Abstract]` | 3 | 3 | `OK` |
| `EPMC-01` | EuropePMC | `concept_pair:PD_EEG_external_aperiodic` | `"Parkinson" AND "EEG" AND ("aperiodic" OR "FOOOF") AND ("cross-dataset" OR "external"` | 52 | 20 | `OK` |
| `EPMC-02` | EuropePMC | `adversarial:helmert_REST_cov` | `"EEG" AND ("Helmert" OR "REST") AND ("covariance" OR "Riemannian")` | 5144 | 20 | `OK` |
| `EPMC-03` | EuropePMC | `adversarial:BW_covariance_EEG` | `"Bures-Wasserstein" AND ("EEG" OR "BCI" OR "covariance")` | 13 | 13 | `OK` |
| `CR-01` | Crossref | `adversarial:ref_free_SPD` | `reference-free EEG Riemannian SPD covariance` | 1396988 | 15 | `OK` |
| `CR-02` | Crossref | `adversarial:BW_EEG_transfer` | `Bures Wasserstein Riemannian EEG transfer learning` | — | 0 | `ERROR` |
| `CR-03` | Crossref | `concept_pair:PD_EEG_levodopa` | `Parkinson resting EEG levodopa ON OFF biomarker` | — | 0 | `ERROR` |
| `AX-01` | arXiv | `preprint:BW_EEG` | `all:"Bures-Wasserstein" AND (all:EEG OR all:covariance)` | 43 | 15 | `OK` |
| `AX-02` | arXiv | `preprint:conformal_EEG` | `all:"conformal prediction" AND all:EEG` | 1 | 1 | `OK` |
| `AX-03` | arXiv | `preprint:helmert_EEG` | `all:"Helmert" AND all:EEG` | 0 | 0 | `OK` |
| `NA-SCOP` | Scopus | `access_restriction_disclosure` | `N/A` | — | 0 | `NOT ACCESSIBLE — NOT SEARCHED (requires paid Elsevier API key / institutional subscription)` |
| `NA-WEB ` | Web of Science | `access_restriction_disclosure` | `N/A` | — | 0 | `NOT ACCESSIBLE — NOT SEARCHED (requires Clarivate institutional API key)` |
| `NA-ACM ` | ACM Digital Library | `access_restriction_disclosure` | `N/A` | — | 0 | `NOT ACCESSIBLE — NOT SEARCHED (no unauthenticated bulk search API)` |
| `NA-GOOG` | Google Scholar | `access_restriction_disclosure` | `N/A` | — | 0 | `NOT ACCESSIBLE — NOT SEARCHED (automated scraping restricted / anti-bot gated; no official API)` |
| `NA-IEEE` | IEEE Xplore API | `access_restriction_disclosure` | `N/A` | — | 0 | `NOT ACCESSIBLE — NOT SEARCHED (requires IEEE API key; IEEE journal papers partially covered via Crossref/OpenAlex)` |

## 2. Backward + Forward Citation Snowballing (9 Seed Works, OpenAlex 1-Hop)
| Seed Key | OpenAlex ID | Backward Total | Backward Fetched | Forward Total | Forward Fetched |
|---|---|---:|---:|---:|---:|
| `T3_43` | `W3110151578` | 87 | 25 | 2747 | 20 |
| `T3_40` | `W4310612975` | 38 | 25 | 43 | 20 |
| `T3_31` | `W4401322011` | 157 | 25 | 55 | 20 |
| `T3_06` | `W7214752306` | 33 | 25 | 2 | 2 |
| `T3_13` | `W7225320890` | 63 | 25 | 0 | 0 |
| `JNE_KUMAR2026` | `W7225331718` | 29 | 25 | 1 | 1 |
| `JNE_NILSSON2026` | `W7234272633` | 27 | 24 | 0 | 0 |
| `REF_BHATIA2019` | `W2771202495` | 35 | 25 | 580 | 20 |
| `REF_BARBER2021` | `W2943913950` | 31 | 25 | 884 | 20 |

## 3. Deduplication & AI-Assisted Screening Summary
- **Total raw records retrieved (queries + snowball):** `634`
- **Duplicates removed (normalized DOI + title):** `48`
- **Unique records screened (`SCREENING_INVENTORY.csv`):** `586`
- **Already cited in v9 `references.bib`:** `12`
- **Preprints clearly separated:** `60` (`526` peer-reviewed/other)
- **AI screening classes:** `{'relevant': 44, 'uncertain': 215, 'irrelevant': 204, 'potentially_relevant': 123}`
- **Random audit sample of AI-excluded papers (`seed=20261229`):** `n = 20` (for human verification in `HUMAN_REVIEW_REQUIRED.md`).

### Stopping Criterion & Coverage Limitations
- 1-hop backward/forward snowballing capped at 25 backward / 20 forward works per seed (top-cited forward works). Additional relevant papers may exist beyond the 20-paper forward cap or inside inaccessible subscription databases (`Scopus`, `Web of Science`, `ACM DL API`, `Google Scholar`, `IEEE Xplore API`).

## 4. Random Audit Sample of `n=20` AI-Excluded (`irrelevant`) Records
| # | Year | DOI | Title | AI Exclusion Reason |
|---|---:|---|---|---|
| 1 | 2024 | `10.48550/arxiv.2306.10193` | Conformal Language Modeling | Insufficient overlap with PD/EEG/geometry/spectral/conformal scope |
| 2 | 2025 | `10.1214/24-aoas1998` | Learn then test: Calibrating predictive algorithms to achieve risk control | Insufficient overlap with PD/EEG/geometry/spectral/conformal scope |
| 3 | 2021 | `10.1016/j.neuron.2021.01.023` | Behavior needs neural variability | Insufficient overlap with PD/EEG/geometry/spectral/conformal scope |
| 4 | 2014 | `10.1016/j.tics.2014.01.002` | Characterizing the dynamics of mental representations: the temporal generalization method | Insufficient overlap with PD/EEG/geometry/spectral/conformal scope |
| 5 | 2026 | `—` | Hamiltonian Lift of Bures--Wasserstein Covariance Dynamics with a Spectral Floor | Insufficient overlap with PD/EEG/geometry/spectral/conformal scope |
| 6 | 2000 | `10.1161/01.cir.101.23.e215` | PhysioBank, PhysioToolkit, and PhysioNet: Components of a New Research Resource for Complex Phy | Insufficient overlap with PD/EEG/geometry/spectral/conformal scope |
| 7 | 2025 | `—` | An associated bundle approach to the Bures--Wasserstein geometry of fixed rank covariance matri | Off-domain topic (non-EEG / non-neurophysiology) |
| 8 | 2002 | `10.1006/jmva.2001.2005` | On the n-Coupling Problem | Insufficient overlap with PD/EEG/geometry/spectral/conformal scope |
| 9 | 1970 | `10.1137/0707001` | The Rotation of Eigenvectors by a Perturbation. III | Insufficient overlap with PD/EEG/geometry/spectral/conformal scope |
| 10 | 2026 | `10.1016/j.isci.2025.114282` | Divergence unveils further distinct phenotypic traits of human brain connectomics fingerprint. | Insufficient overlap with PD/EEG/geometry/spectral/conformal scope |
| 11 | 2012 | `10.48550/arxiv.1201.0490` | Scikit-learn: Machine Learning in Python | Insufficient overlap with PD/EEG/geometry/spectral/conformal scope |
| 12 | 2024 | `10.48550/arxiv.2407.14303` | Multi-Source and Test-Time Domain Adaptation on Multivariate Signals using Spatio-Temporal Mong | Insufficient overlap with PD/EEG/geometry/spectral/conformal scope |
| 13 | 2020 | `10.48550/arxiv.2006.02572` | Entropic Optimal Transport between Unbalanced Gaussian Measures has a Closed Form | Insufficient overlap with PD/EEG/geometry/spectral/conformal scope |
| 14 | 2018 | `10.48550/arxiv.1803.00567` | Computational Optimal Transport | Insufficient overlap with PD/EEG/geometry/spectral/conformal scope |
| 15 | 2020 | `10.1016/b978-0-12-814725-2.00010-8` | Manifold-valued image processing with SPD matrices | Insufficient overlap with PD/EEG/geometry/spectral/conformal scope |
| 16 | 2011 | `10.1137/100805741` | Barycenters in the Wasserstein Space | Insufficient overlap with PD/EEG/geometry/spectral/conformal scope |
| 17 | 2026 | `10.64898/2026.08.29.747943` | Cortical Hierarchy Dynamically Organizes Large-Scale Neural Propagation | Insufficient overlap with PD/EEG/geometry/spectral/conformal scope |
| 18 | 2021 | `10.1111/rssb.12445` | Conformal Inference of Counterfactuals and Individual Treatment Effects | Insufficient overlap with PD/EEG/geometry/spectral/conformal scope |
| 19 | 2022 | `10.3390/brainsci12050659` | Motor Imagery Classification via Kernel-Based Domain Adaptation on an SPD Manifold. | Insufficient overlap with PD/EEG/geometry/spectral/conformal scope |
| 20 | 1993 | `10.1016/0034-4877(93)90060-r` | Density operators as an arena for differential geometry | Insufficient overlap with PD/EEG/geometry/spectral/conformal scope |

## 5. Supplemental Web Adversarial Novelty Queries (`search_web`, 2026-12-29)
| Query ID | Source | Exact Query | Access / Notes | Returned Domains / Key Signals |
|---|---|---|---|---|
| `WEB-01` | `search_web` | `"Helmert" OR "reference-free" EEG covariance SPD Riemannian` | Google-grounded web search (no raw hit count exposed) | `mdpi.com`, `hogrefe.com` — confirmed Helmert sub-matrix orthonormal basis removes rank deficiency in average-referenced EEG covariance matrices (`K-1` SPD subspace); no PD cross-site `Pz`/`CPz` zero-reinsertion + BW transport study returned. |
| `WEB-02` | `search_web` | `"Bures-Wasserstein" EEG domain adaptation OR Parkinson` | Google-grounded web search (no raw hit count exposed) | `arxiv.org`, `biorxiv.org`, `neurips.cc`, `mdpi.com`, `researchgate.net` — confirmed BW distance used for general SPD/EEG clustering and covariance robustness; no combined PD ON/OFF + Helmert + tremor-partialization pipeline returned. |
| `WEB-03` | `search_web` | `"conformal prediction" Parkinson EEG OR dementia OOD` | Google-grounded web search (no raw hit count exposed) | `researchgate.net`, `frontiersin.org`, `arxiv.org`, `mriindia.com` — confirmed conformal prediction emerging for EEG/dementia uncertainty; no paired PD ON/OFF Mondrian CV+ + BW OOD gating study returned. |

> **Transparency Note:** `CR-02` and `CR-03` returned HTTP/timeout errors from Crossref on 2026-12-29 and are logged accurately as `ERROR` above rather than retried silently or omitted. All other 19/21 API queries succeeded with `HTTP 200`.
