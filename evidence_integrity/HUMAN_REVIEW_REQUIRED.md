# HUMAN_REVIEW_REQUIRED — Paper #3 (`SpectroHelmert` + `FP-CSW`, v9)

**Audit Date:** 2026-12-29 | **Protocol:** Section 32 (Researcher Approval and Accountability)

> **Important:** AI agents performed discovery, live API verification, screening, manifest hashing, and report synthesis. Per Section 32, **final scientific accountability, authorship metadata, citation additions, and approval of core claims require the human researchers.** AI reviewer assessments do **not** replace independent human peer review.

## 1. Camera-Ready Submission Metadata (4 Placeholders — Researcher Input Required)
| # | Item | Current Status in `v9` | Required Researcher Action |
|---|---|---|---|
| M1 | Corresponding author email | `[insert corresponding author e-mail]` placeholder | Supply verified institutional email for Poonam Saini (or designated corresponding author). |
| M2 | Author ORCID IDs | Not populated (zero fabricated IDs) | Supply exact ORCIDs for Sukhpal Singh, Husanbir Singh Pannu, and Poonam Saini. |
| M3 | Funding / Grant statement | Placeholder / omitted | Supply exact grant agency & grant ID (or confirm `"No external funding received"`). |
| M4 | Public GitHub / Code Archive URL | Local `spectrohelmert_code/` staged | Push repository, optionally mint Zenodo DOI, and supply final public URL. |

## 2. Newly Discovered Prior-Art & Originator Citations (Researcher Decision: Add to `references.bib`?)
| Priority | Paper (Live API Verified) | Why It Matters | Recommended Action |
|---|---|---|---|
| **HIGH** | **Rodrigues, Jutten & Congedo (2019)**, *IEEE TBME*, `10.1109/tbme.2018.2889705` (326 cites) | Primary originator of **RPA** (currently cited only secondarily via `JNE_NILSSON2026`). | **Add** primary citation when mentioning RPA (Section 23). |
| **HIGH** | **Zanini et al. (2018)**, *IEEE TBME*, `10.1109/tbme.2017.2742541` (557 cites) | Primary originator of **DCT / Riemannian transfer learning** (currently cited only secondarily via `T3_40`). | **Add** primary citation alongside `T3_40`. |
| **HIGH** | **`10.1016/j.imu.2023.101352` (2023)**, *Informatics in Medicine Unlocked* (53 cites) | Reverse-direction external PD EEG CNN (`UNM n=54 -> Iowa n=28`, **`82.8%` ext. patient acc.**). | **Read full text** & acknowledge in Section 2/Discussion (do not omit competing external benchmark!). |
| **MEDIUM** | **Brookshire et al. (2024)**, *Front. Neurosci.*, `10.3389/fnins.2024.1373515` (279 cites) | Foundational translational DL-EEG window-leakage study preceding `T3_06`. | **Add** alongside `T3_06` if space allows. |
| **MEDIUM** | **Barber et al. (2023)**, *Ann. Stat.*, `10.1214/23-aos2276` (1,497 cites) | Foundational conformal prediction **beyond exchangeability** (site shift!). | **Add** in Section 3.5 / Discussion alongside `REF_BARBER2021`. |
| **MEDIUM** | **`10.1093/cercor/bhad482` (2023)**, *Cerebral Cortex* (41 cites) | `SpecParam` test-retest ICC reliability (`>0.70` aperiodic; notes EO poor-fit rate). | **Read full text** & compare against our Iowa EO + UNM 1-wk ICC(2,1). |
| **LOW** | **`10.64898/2026.01.29.702285` (2026)**, bioRxiv PREPRINT | *Non-Neural Sources Systematically Impact Aperiodic EEG Activity* — note: **preprint**! | Monitor for peer-reviewed publication before citing as primary evidence. |
| **LOW** | **`arXiv:2602.19483v2` (2026)**, PREPRINT | *Making Conformal Predictors Robust in Healthcare Settings: a Case Study on EEG Classification* | Monitor for peer-reviewed publication; clearly distinguish as preprint if cited. |
| **LOW** | **`10.1109/tnsre.2025.3649641` (2025)**, *IEEE TNSRE* | Frequency-range dependence of aperiodic exponent. | Optional citation reinforcing `[2,45] Hz` specification. |
| **LOW** | **`10.1016/j.clinph.2024.09.019` (2024)**, *Clin. Neurophysiol.* | `ComBat` harmonization for multisite resting EEG features. | Optional discussion mention as future feature-level comparator. |
| **CHECK** | **`REF_MANE2021` (FBCNet)** | Verified as **arXiv `2104.01233`** (412 cites); precursor is *IEEE EMBC 2020* (`10.1109/embc44109.2020.9175874`). | Keep arXiv `2104.01233` explicitly tagged as preprint (or cite EMBC 2020 alongside). |
| **CHECK** | **`REF_BURG1975` (Burg PhD thesis)** | No DOI; OpenAlex title search returned 1980 IEEE TASSP follow-up (`openalex=1980` benign mismatch). | Confirm original Stanford thesis bibliographic details from library copy if desired. |

## 3. Manual Audit Needed on Abstract-Only Cited References & AI-Excluded Sample
1. **24 / 48 cited references are currently `ABSTRACT_OR_METADATA_ONLY` locally** (see `CITATION_VERIFICATION_REPORT.md` — notably the 8 JNE refs, `REF_NOLTE2004/2008`, `REF_BHATIA2019`, `REF_BARBER2021`, `REF_TYLER1987`, `REF_HJORTH1975`, `REF_VOVK2005`, `REF_COLLINS2024`, `REF_KOONLI2016`). The human researcher should verify exact equation/claim wording against institutional PDF access for any foundational method details cited in prose.
2. **Audit of `n=20` AI-excluded (`irrelevant`) papers** in `LITERATURE_SEARCH_LOG.md` Section 4:
   - **Flagged potential false-negative exclusions for quick human glance:**
     - `#12`: `10.48550/arxiv.2407.14303` (*"Multi-Source and Test-Time Domain Adaptation on Multivariate Signals using Spatio-Temporal Monge..."*) — excluded only because `"EEG"`/`"Parkinson"` did not appear verbatim in title/abstract; potentially relevant OT/Monge method!
     - `#19`: `10.3390/brainsci12050659` (*"Motor Imagery Classification via Kernel-Based Domain Adaptation on an SPD Manifold"*) — potentially relevant SPD domain-adaptation neighbor!
     - `#2`: `10.1214/24-aoas1998` (*"Learn then test: Calibrating predictive algorithms to achieve risk control"*) — foundational risk-control calibration paper.
     - *(Estimated AI rule-based screening caution rate from `n=20` audit: ~2–3/20 methodologically adjacent items lacked explicit `EEG`/`PD` keyword hits; human reviewer should skim `SCREENING_INVENTORY.csv` `uncertain`/`potentially_relevant` rows if expanding to a formal systematic review.)*

## 4. Database Access Restrictions & Coverage Decisions
- Five databases were **not accessible** via unauthenticated APIs on 2026-12-29: **`Scopus`**, **`Web of Science`**, **`ACM Digital Library`**, **`Google Scholar`**, and **`IEEE Xplore API`**. Plus Crossref queries `CR-02` and `CR-03` errored. If required by the authors or journal, perform manual institutional searches in Scopus/WoS/IEEE Xplore before submission.
- Raw `.set`/`.fdt` files for **OpenNeuro `ds004504` (AHEPA)** reside on Google Colab/Drive rather than local disk (local verification rests on SHA-256-hashed `v2_manifest_ahepa.csv` and `v2_t2_19ch_ahepa_EC_P1.pkl`). Researcher may optionally archive local raw copies if institutional storage permits.

## 5. Core Scientific Claims Requiring Final Researcher Sign-Off
1. Confirm acceptance of **evaluative/integrative novelty positioning** (rather than claiming first-ever components), especially given `COUNTEREVIDENCE_REPORT.md` items `CE-01`–`CE-10` (no-transport `Helmert-BW` > damped transport; `Helmert-AIRM`/`RPA` ≥ `Helmert-BW`; `CAR+drop-last` lower `κ` under `α=0.05` shrinkage; `FP-CSW` `2/7/6` vs `CC-Naive`).
2. Confirm approval of the `v9` Table 4 note disclosing minor `v8` vs `v9` rounding difference on shrunk Post-Helmert (`8.92/7.43/8.32e-16` vs `8.58/6.91/8.47e-16`).
3. Confirm whether to add `Rodrigues 2019`, `Zanini 2018`, `Brookshire 2024`, `Barber 2023`, and `10.1016/j.imu.2023.101352` into `v9` **before** JNE upload (minor surgical bibliography update only, zero experiment reruns needed!).
