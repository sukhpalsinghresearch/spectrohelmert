# EDITORIAL_SCREENING_REPORT — Paper 3 (Section 38, Pre-Peer-Review)

> *Per Section 38, no artificial acceptance probabilities are assigned.*

| # | Editor Question | Assessment | Status |
|---|---|---|---|
| 1 | Research problem? | Incompatible online references, tremor mixing, shift/calibration collapse, absent AD/FTD OOD checks in PD resting EEG. | Clear |
| 2 | Why important? | Prevents false cross-site generalization claims and rank-deficient Tyler estimator breakdowns. | Clear |
| 3 | What is unresolved? | Joint pre-scatter invariance + tremor partialization + matched calibration + fairness + open-set OOD in one benchmark. | Clear |
| 4 | What was done? | `N=287/312` OpenNeuro cohorts, 17 models, 3 preprocessing arms (`P1–P3`), 200-surrogate tremor, per-fold CV+, ICC, 4G parity, AHEPA OOD. | Clear |
| 5 | What was discovered? | `0/312` NaNs, `2.79` rank, `74.5%` BalAcc, `AIRM` `2.00` arm-avg, `BW` no-trans `0.768 > 0.762`, `12/12` non-neg tremor, `0.0–1.0 pp` 4G gap, `0.690–0.703` OOD. | Clear & honest |
| 6 | Distinctive contribution? | Algebraic pre-scatter reference invariance paired with rigorous multi-axis cross-site reliability auditing. | Clear |
| 7 | Evidence proportional to claims? | Yes: `COUNTEREVIDENCE_REPORT.md` items `CE-01`–`CE-10` openly disclosed (incl. `AIRM >= BW`, `n=6 p=0.076`, `2/7/6` vs `CC-Naive`). | **SATISFIED** |
| 8 | Why *JNE*? | Direct dialogue with 8 cited *JNE* papers (Kumar 2026, Nilsson 2026, Kremer 2024, Bakas 2025, Ke 2023, Averna 2023, Denoyer 2025, Sibilano 2023). | **SATISFIED** |
| 9 | Differentiated from prior work? | Includes all 5 originator/competitor citations (`Rodrigues 2019`, `Zanini 2018`, `Brookshire 2024`, `Barber 2023`, `Sugden & Diamandis 2023`). | **SATISFIED** |
| 10 | Desk-rejection risks? | Reverse-direction `UNM->Iowa` benchmark (`Sugden & Diamandis 2023`, `82.8%`) is already acknowledged; small `n=6` Tremor+ sample clearly flagged as exploratory. | **MANAGEABLE** |
