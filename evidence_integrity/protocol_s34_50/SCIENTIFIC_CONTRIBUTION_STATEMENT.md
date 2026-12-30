# SCIENTIFIC_CONTRIBUTION_STATEMENT — Paper 3 (Section 40)

1. **Pre-scatter online-reference invariance (`methodological / empirical`):** Orthonormal `(C-1)`-D Helmert projection prior to Huber/Tyler scatter removes `312/312` unregularized NaN failures and achieves `<=8.92e-16` swap error (`1.3–4.5x` better unreg. `kappa` than `CAR+drop-last`).
2. **Unified 17-model, 3-arm cross-site benchmark (`evaluative`):** Demonstrates `SpectroHelmert` #1 across 12 frozen UNM cells (`2.79`, `74.5%` BalAcc, `73.5%` matched affine vs `ShallowConvNet` `60.0%`) while disclosing `Helmert-AIRM` arm-avg. lead (`2.00`) and no-transport `BW > damped transport` (`0.768` vs `0.762`).
3. **Raw-waveform tremor & reliability auditing (`empirical`):** 200-surrogate nolte/Wiener tests (`n=75` raw EO; `12/12` non-neg.; Hjorth `n=6 p=0.076`), 1-wk ON/OFF ICC (`0.829–0.910` raw / `0.437–0.547` centered), 4G sex-fairness (`0.0–1.0 pp`), and open-set AD/FTD spectral OOD (`0.690–0.703`).
