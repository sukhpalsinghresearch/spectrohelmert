# RESEARCH_GAP_ANALYSIS — Paper #3 (`SpectroHelmert` + `FP-CSW`, v9)

**Audit Date:** 2026-12-29 | **Protocol:** Section 30 (Grounded Gap Analysis — NOT Based on Network Sparsity Alone)

## 1. Decomposed Scientific Gaps & Supporting Evidence
1. **Gap 1 — Online-reference rank deficiency & pre-scatter invariance in cross-site PD EEG:**
   - *Evidence:* Multi-site PD resting EEG cohorts record with incompatible online references (`Pz` in `ds004584`, `CPz` in `ds003490`, `A1–A2` in `ds004504`). Prior harmonization uses channel subsetting (`T3_06` 18-ch, `T3_10` 29-ch) or data-dependent PCA (`T3_31`, `T3_44`), neither of which is algebraically invariant to online-reference change before robust scatter estimation.
   - *Verified in `v9`:* `pre_helmert_tyler_unreg` fails `312/312` recordings with NaN; `post_helmert_tyler_unreg` succeeds `312/312` (`0` NaN, swap err `≤1.16e-14`, `1.3–4.5×` lower `κ` than unregularized `CAR+drop-last`).
2. **Gap 2 — Unmeasured peripheral tremor contamination in `ds003490` resting EEG:**
   - *Evidence:* In the 50-paper `T3_PDEEG` deep-read corpus, **`0/50` papers** utilize `ds003490`'s simultaneous 3-axis hand accelerometer. Even `T3_13` (*JNE* 2026), `T3_10` (2026), and `T3_17` (2025) omit it, leaving open whether PD slowing/classification reflects peripheral rest tremor.
   - *Verified in `v9`:* Raw-waveform 200-surrogate zero-lag & full complex Wiener partialization across all 75 EO sessions (`12/12` AUROC changes non-negative, `p≥0.059`; unique `n=6` Tremor+ Hjorth M1 contralateral trend `p=0.076`).
3. **Gap 3 — Preprocessing paradox across univariate vs. multivariate pipelines:**
   - *Evidence:* `T3_31` and `T3_17` show ICA degrades ML decoding (AUC/R²), whereas `T3_13` shows ICA/ASR amplifies univariate effect sizes on Dataset 1 while flipping signs across sites. Most PD EEG papers report only one preprocessing arm.
   - *Verified in `v9`:* Symmetric `P1`/`P2`/`P3` ladder across all 17 models (`60` rows incl. RPA in Supp. Table S1).
4. **Gap 4 — Missing conformal/calibration/fairness/open-set auditing in cross-site PD EEG:**
   - *Evidence:* Across the 50-paper `T3_PDEEG` corpus, **`0/50` papers** apply conformal prediction sets, matched-coverage abstention baselines (`CC-Naive`), disentangled sex-fairness parity, or open-set AD/FTD specificity testing under frozen cross-site PD transfer. (A new 2026 preprint, `arXiv:2602.19483v2`, addresses robust conformal prediction on EEG generally, outside PD ON/OFF.)
   - *Verified in `v9`:* True per-fold Mondrian CV+ (`88–94%` coverage at `α=0.10`, `0` empty sets, `2/7/6` vs `CC-Naive`), 4-group Mondrian closing sex gaps to `0.0–1.0 pp`, and AHEPA open-set spectral OOD (`0.690–0.703` AUROC, `13.9–17.4%` dementia flagged).
5. **Gap 5 — Missing empirical separation of geometric alignment variants vs. matched calibration:**
   - *Evidence:* Deep CNN benchmarks (`EEGNet`, `ShallowConvNet`, `FBCNet`) often report AUROC without matched balanced-NLL calibration or frozen target-threshold checks, and rarely compare `TSA-AIRM`, `DCT`, `RPA`, `Helmert-AIRM`, and `Helmert-BW` side-by-side.
   - *Verified in `v9`:* Matched Iowa-OOF affine calibration exposes `ShallowConvNet` polarity inversion (`60.0%` ext. bal. acc., `Sn 16–32%/Sp 92–100%`) while `SpectroHelmert` retains `73.5%` (`Sn 68–84%/Sp 68–76%`).

## 2. Explicit Non-Claims (Gaps We Do NOT Overclaim)
- We **do not** claim `CITATION_NETWORK.md` sparsity (e.g., `2` edges linking `Conformal_Reliability ↔ PD_EEG_Clinical_DL_Benchmarks`) proves absence of prior work.
- We **do not** claim Paper #3 resolves **multi-site clinical generalizability** across `>2` PD hospitals or prospective clinical deployment — both remain open future work (noting `10.1016/j.imu.2023.101352` tested the reverse `UNM -> Iowa n=28` direction).
- We **do not** claim `Helmert-BW` beats simpler Log-Euclidean recentering (`Helmert-AIRM` or `Post-Helmert RPA`) — in fact, both match or beat `Helmert-BW` in key slices (see `COUNTEREVIDENCE_REPORT.md`).
