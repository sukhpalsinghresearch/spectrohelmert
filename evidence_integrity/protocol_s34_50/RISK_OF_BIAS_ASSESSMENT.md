# RISK_OF_BIAS_ASSESSMENT — Paper 3 (PROBAST+AI 2025, Section 46/50)

| Domain | Rating | Primary Rationale |
|---|---|---|
| **1. Participants** | **Low / Some Concerns** | Zero-overlap OpenNeuro cohorts (`N=287/312`), explicit pre-modeling exclusions (`ds007020`, `ds002778`, `ds006036`); modest sample sizes (`UNM N=50`, `Tremor+ n=6`). |
| **2. Predictors** | **Low** | Algebraic Helmert invariance (`<=8.92e-16`), `TF32=False` `fp32/fp64`, zero target-label alignment. |
| **3. Outcome** | **Some Concerns** | Published clinical diagnostic labels without autopsy confirmation; unharmonized clinical staging across cohorts. |
| **4. Analysis** | **Low / Some Concerns** | Subject-disjoint 8-fold CV, true per-fold CV+, matched affine calibration, 200-surrogate tremor tests, open negative findings (`CE-01`–`CE-10`). Descriptive Friedman across correlated arms explicitly labeled. |
