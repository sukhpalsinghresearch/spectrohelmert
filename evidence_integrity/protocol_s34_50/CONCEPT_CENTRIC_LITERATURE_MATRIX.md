# CONCEPT_CENTRIC_LITERATURE_MATRIX — Paper 3 (Webster & Watson 2002, Section 41)

Full item-level CSV covering all **53** `v10`/`v11` references saved to `CONCEPT_CENTRIC_LITERATURE_MATRIX.csv`.

| Concept Theme | Key Studies | Synthesis & Link to Paper 3 |
|---|---|---|
| Aperiodic `1/f` & spectral separation | `T3_43`, `T3_37`, `T3_19`, `JNE_KE2023`, `JNE_AVERNA2023`, `T3_20` | Motivates shift-invariant `2–45 Hz` `log10`-PSD + HC age residualization (noting `T3_19` studied STN LFPs). |
| Reference invariance & robust scatter | `REF_TYLER1987`, `REF_HJORTH1975`, `T3_13`, `T3_17`, `T3_31` | Pre-Helmert zero-reference rank deficiency causes `312/312` unreg. Tyler NaNs; solved by project-first `(C-1)` Helmert. |
| Riemannian/OT cross-site transfer | `REF_BHATIA2019`, `REF_RODRIGUES2019`, `REF_ZANINI2018`, `T3_40`, `JNE_NILSSON2026`, `JNE_BAKAS2025` | Benchmarks `Helmert-BW` directly vs `Helmert-AIRM`, `TSA-AIRM`, `DCT`. |
| Leakage, reliability & calibration | `T3_06`, `REF_BROOKSHIRE2024`, `REF_BARBER2021`, `Barber2023`, `JNE_KUMAR2026`, `REF_KOONLI2016` | Enforces zero subject overlap, per-fold Mondrian CV+, matched affine calibration, and paired ON/OFF ICC. |
| Tremor & peripheral coupling | `T3_24`, `REF_NOLTE2008`, `T3_04`, `T3_11`, `T3_41` | Grounds 200-surrogate zero-lag vs Wiener partialization and Hjorth M1 bin-wise PSI. |
