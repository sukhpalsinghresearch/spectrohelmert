# METHODOLOGICAL_BIAS_REGISTER — Paper 3 (Section 44)

| ID | Category | Source | Mitigation | Residual |
|---|---|---|---|---|
| `B01` | Selection bias | Public OpenNeuro academic cohorts | Zero-overlap 3-cohort design | Moderate |
| `B02` | Sampling bias | Iowa PD-heavy (`100/149`); Tremor+ `n=6` | Balanced NLL (`tau=0.50`) + unique-subject tests | High for Tremor+ |
| `B03` | Measurement bias | Incompatible online references (`Pz`/`CPz`/`A1-A2`) | Project-first `(C-1)` Helmert | Mitigated |
| `B04` | Information bias | No harmonized UPDRS across Iowa/UNM/AHEPA | MoCA stratification on Iowa only | Unresolved |
| `B05` | Verification bias | Clinical diagnoses (no autopsy) | Noted in Limitations | Unresolved |
| `B06` | Confounding | Aging (`1/f`), cognition (MoCA), medication, tremor | HC age residualization, ON/OFF ICC, Wiener tremor control | Residual cognitive/med effects |
| `B07` | Label uncertainty | Tremor+ SNR threshold choice (`13.55` vs `9.92` dB) | HC-calibrated `3x1.4826xMAD` reported + sensitivity | Mitigated |
| `B08` | Dataset artefacts | Minimal cleaning vs Autoreject/ICLabel rank loss | All 3 arms reported systematically | Controlled |
| `B09` | Site/device effects | 61-ch vs 19-ch AHEPA, EO vs EC mismatch | EC-matched spectral OOD (`0.690–0.703`) | Requires matched state |
| `B10` | Demographic imbalance | Female rate 36–50%; PD vs HC sex skew | 4G-Mondrian closes gap to `0.0–1.0 pp` | Mitigated |
| `B11` | Data leakage | Window overlap & reference-channel leakage | Subject-disjoint CV + per-fold CV+ | Mitigated |
| `B12` | Estimation bias | Descriptive Friedman across correlated UNM arms | Explicitly labeled *descriptive* + arm-avg. check | Transparent |
| `B13` | Selective reporting | Hiding `AIRM >= BW`, `no-trans > damped`, `2/7/6` | Complete reporting | Mitigated |
| `B14` | Shared dependencies | Iowa/UNM widely reused in PD EEG literature | Added AHEPA + reverse-direction ref | Moderate |
