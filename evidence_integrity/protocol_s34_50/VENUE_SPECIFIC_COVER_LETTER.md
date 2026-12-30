# VENUE_SPECIFIC_COVER_LETTER — IOP *Journal of Neural Engineering* (Section 37)

**To:** Editor-in-Chief, *Journal of Neural Engineering* (IOP Publishing)  
**Date:** 2026-12-30  
**Article Type:** Paper  
**Title:** *SpectroHelmert: Reference-Invariant Biophysical Modeling, Raw-Waveform Tremor Partialization, and Conformal Auditing for Cross-Site Parkinson's Resting EEG*  
**Authors:** Sukhpal Singh (Corresponding Author), Husanbir Singh Pannu, and Poonam Saini  

Dear Editor,

Please find enclosed our manuscript, *SpectroHelmert: Reference-Invariant Biophysical Modeling, Raw-Waveform Tremor Partialization, and Conformal Auditing for Cross-Site Parkinson's Resting EEG*, submitted as a Paper to the *Journal of Neural Engineering*.

Resting-state scalp EEG classifiers for Parkinson's disease (PD) frequently fail when transferred across hospitals because recordings use incompatible online references (`Pz`, `CPz`, linked mastoids), mix cortical slowing with peripheral tremor or broadband `1/f` shifts, and lack subject-level uncertainty or open-set dementia specificity audits.

Using three public CC0 OpenNeuro cohorts (`N = 287` unique participants, `312` recordings, zero overlap), we introduce **SpectroHelmert** with a false-positive-monitored conformal safety wrapper (**FP-CSW**) and benchmark 17 models across three standardized preprocessing arms (`P1`–`P3`). Key verified findings include:

1. Projecting zero-reference montages onto an orthonormal `(C-1)`-dimensional Helmert subspace before scatter estimation eliminates all `312/312` unregularized pre-Helmert Tyler NaN failures and keeps swap error at median `<= 8.92e-16` (`1.3–4.5x` lower unregularized condition number than `CAR+drop-last`).
2. Across 12 frozen UNM evaluations, `SpectroHelmert` ranks first (`2.79`, descriptive `p = 4.93e-24`; `74.5%` mean external balanced accuracy; `0.814` EC-OFF AUROC; `73.5%` under matched affine calibration), while `Helmert-AIRM` leads arm-averaged ranking (`2.00`; `0.842`). We report honestly that no-transport `Helmert-BW` exceeded damped transport (`0.768` vs. `0.762`).
3. Raw-waveform Wiener tremor partialization across 75 UNM EO recordings yields `12/12` non-negative AUROC transitions (`p >= 0.059`), with an exploratory contralateral Hjorth M1 trend in unique rest-tremor-positive patients (`n = 6`, `p = 0.076`).
4. True per-fold Mondrian CV+ conformal sets achieve `88–94%` coverage at `alpha = 0.10` (`0` empty sets; `2/7/6` vs. `CC-Naive`), four-group Mondrian closes sex coverage gaps to `0.0–1.0 pp`, raw one-week ON/OFF `1/f` ICC reaches `0.829–0.910` (centered `0.437–0.547`), and EC-matched open-set spectral OOD detects AD/FTD at `0.690–0.703` AUROC (`13.9–17.4%` flagged).

The paper directly complements recent *JNE* work on PD biomarker reliability, shift calibration, Riemannian transfer, and periodic/aperiodic modeling. All code, tests, notebooks, Draw.io sources, and evidence-integrity audits are publicly released under the MIT license at https://github.com/sukhpalsinghresearch/spectrohelmert.

**Declarations (to be verified by all authors prior to ScholarOne upload):**
- Originality: Original work, not published or under consideration elsewhere.
- Ethics: Public CC0 OpenNeuro secondary datasets only; no new human data collected.
- Funding: No external funding received.
- Conflicts of interest: None declared.
- Author approval: All three authors have reviewed and approved the final manuscript.

Sincerely,  
**Sukhpal Singh** (Corresponding Author)  
Department of Computer Science and Engineering  
Thapar Institute of Engineering and Technology, Patiala, India  
E-mail: `ssingh1_phd23@thapar.edu` | ORCID: `0009-0005-5458-1300`
