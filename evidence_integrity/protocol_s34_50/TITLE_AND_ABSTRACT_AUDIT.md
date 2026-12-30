# TITLE_AND_ABSTRACT_AUDIT — Paper 3 (Sections 34–35)

- **Title–Abstract Alignment:** `Reference-Invariant` (`<=8.92e-16` swap error, `0/312` vs `312/312` Tyler NaNs), `Biophysical Modeling` (`2–45 Hz` log spectra + PARCOR + Helmert-BW), `Raw-Waveform Tremor Partialization` (75 raw UNM EO, 200 surrogates, Hjorth `n=6 p=0.076`), and `Conformal Auditing` (per-fold `88–94%` coverage, `2/7/6` vs `CC-Naive`, `4G-Mondrian`, AHEPA OOD `0.690–0.703`) all trace verbatim to results JSON files.
- **Internal vs. External Separation:** Clearly distinguishes Iowa training (`N=149`, 8-fold OOF `0.819`) from frozen UNM (`N=50`, `75` sessions, 4 arms: `0.760/0.749/0.750/0.814`, `74.5%` BalAcc) and open-set AHEPA (`N=88`, EC-matched `0.690–0.703`).
- **Word Limit Compliance:** IOP *JNE* abstract limit `<= 300` words; Paper 3 uses a clean 4-part structured abstract (`Objective`, `Approach`, `Main results`, `Significance`) fitting *JNE* conventions.
- **Honest Disclaimers Inside Abstract:** Explicitly reports `no-transport Helmert-BW > damped transport (0.768 vs 0.762)`, `2/7/6 wins/ties/losses vs CC-Naive`, `Hjorth p=0.076` (trend, not `p<0.05`), and `ApOff` centered ICC `0.437–0.547`.
