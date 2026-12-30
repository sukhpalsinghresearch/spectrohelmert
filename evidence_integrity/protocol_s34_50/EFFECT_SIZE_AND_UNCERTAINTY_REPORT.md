# EFFECT_SIZE_AND_UNCERTAINTY_REPORT — Paper 3 (Section 43)

| Metric / Comparison | Value | Uncertainty / Test | Source |
|---|---:|---|---|
| Pre->Post Helmert Tyler NaNs | `312/312 -> 0/312` | Exact across Iowa/UNM/AHEPA | `v9_table4_rankfix_controls.json` |
| Swap error (shrunk Post-Helmert) | `<= 8.92e-16` median | Max `<= 3.34e-15` | `v8_real_helmert_swap.json` |
| Unreg. `kappa` vs `CAR+drop-last` | `1.3–4.5x` lower | `18.9k/48.6k/452` vs `70.1k/61.9k/2.02k` | `v9_table4_rankfix_controls.json` |
| 12-cell Friedman mean rank (`k=17`) | `#1: 2.79` | Descriptive `chi2=151.0, p=4.93e-24` | `v8_full_precision_ranks_and_holm.json` |
| `SpectroHelmert` P1 ext. BalAcc | `74.5%` (EC-OFF `82.0%`) | Matched affine `73.5%` vs `ShallowConvNet 60.0%` | `v9_matched_calibration_table3.json` |
| No-transport vs damped `Helmert-BW` | `0.768` vs `0.762` | Counterevidence disclosed (`CE`) | `v9_per_split_sensitivity_all_arms_and_rpa.json` |
| Tremor Wiener EO transitions | `12/12` non-neg. | `p>=0.059`; Hjorth `n=6: +0.0408 vs +0.0164, p=0.076` | `v9_stream1_ablations_and_tremor_impact.json` |
| 1-week ON/OFF ICC(2,1) | Raw `0.829–0.910` | Centered `ApOff 0.437–0.547` | `v7_calibration_fairness_and_aperiodic.json` |
| 4G-Mondrian sex gap | `0.04–1.0 pp` | Down from `7.5 pp` (2G P1) | `v7_calibration_fairness_and_aperiodic.json` |
| AHEPA EC-matched spectral OOD | `0.690–0.703` AUROC | AD `13.9%`, FTD `17.4%`, CN `6.9%` flagged | `v8_track2_ahepa_fixed.json` |
