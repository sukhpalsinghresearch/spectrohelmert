# SpectroHelmert & FP-CSW

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](requirements.txt)
[![Target Venue](https://img.shields.io/badge/Journal-J.%20Neural%20Eng.%20(IOP)-0F4D92.svg)](https://iopscience.iop.org/journal/1741-2552)

**Reference-Invariant Biophysical Modeling, Raw-Waveform Tremor Partialization, and Conformal Auditing for Cross-Site Parkinson's Resting EEG**

**Authors:**  
- **Sukhpal Singh** — Department of Computer Science and Engineering, Thapar Institute of Engineering and Technology, Patiala, India ([ORCID: 0009-0005-5458-1300](https://orcid.org/0009-0005-5458-1300)) · `ssingh1_phd23@thapar.edu`  
- **Husanbir Singh Pannu** — Department of Computer Science and Engineering, Thapar Institute of Engineering and Technology, Patiala, India ([ORCID: 0000-0002-8375-5235](https://orcid.org/0000-0002-8375-5235)) · `hspannu@thapar.edu`  
- **Poonam Saini**\* (Corresponding Author) — Department of Computer Science and Engineering, Punjab Engineering College, Chandigarh, India ([ORCID: 0000-0002-5271-7025](https://orcid.org/0000-0002-5271-7025)) · `poonamsaini@pec.edu.in`

---

## Overview

Resting-state scalp EEG classifiers for Parkinson's disease (PD) frequently degrade across clinical sites due to incompatible online references (`Pz`, `CPz`, linked mastoids `A1–A2`), overlapping window leakage, peripheral tremor/artifact contamination, and uncalibrated predictions under distribution shift. **SpectroHelmert**, paired with a false-positive-monitored conformal safety wrapper (**FP-CSW**), addresses these challenges in a single zero-overlap, reproducible benchmark across three public CC0 OpenNeuro cohorts (`N = 287` unique participants, `312` recordings):

- **Stream 1 (`PartCoh-LogFOOOF`, `fp32`, `TF32=False`):** Differentiable `2–45 Hz` fixed-mode $\log_{10}$-PSD aperiodic parameterization (4-step unrolled Huber-IRLS), scalp-mean-centered offset (`ApOff`), optional training-fold HC age residualization (`ApExp`), and Burg/PARCOR(6) reflection coefficients.
- **Stream 2 (`Helmert-BuresEEG`, `fp64` LAPACK):** Project-first orthonormal $(C-1)$-dimensional Helmert projection **prior to** Huber/Tyler robust covariance estimation across six frequency bands, paired with Bures–Wasserstein (BW) Fréchet barycenter tangent pullback and damped Monge transport (`0` target labels used).
- **Equal-$z$ Fusion & `FP-CSW`:** Temperature-clamped (`T >= 1.0`) zero-degree-of-freedom equal-$z$ fusion feeding true per-fold Mondrian CV+ conformal prediction sets, fold-out-of-fold $d_{\mathrm{BW}}$ outlier gating, paired one-week ON/OFF ICC(2,1) reliability, four-group (`label × sex`) coverage parity, and open-set AD/FTD specificity auditing.
- **Raw-Waveform Tremor Partialization:** Two-bound zero-lag real-part subtraction (Nolte 2004) and full complex Wiener partialization across all 75 raw UNM EO EEG + 3-axis hand-accelerometer recordings with 200 epoch-common-phase surrogates, four-neighbor Hjorth surface-Laplacian M1 derivations, and bin-wise coherency Nolte PSI.

---

## Key Verified Results Summary

| Evaluation | Metric | Verified Value |
|---|---|---|
| **Helmert reference invariance** (`312` real rec.) | Unregularized Tyler NaN failures (pre → post) | `312/312` → `0/312` |
| **Helmert swap error** (Iowa / UNM / AHEPA) | Median relative Frobenius error (`α = 0.05`) | `8.92e-16` / `7.43e-16` / `8.32e-16` |
| **Unregularized conditioning** (`α = 0.0`) | Median `κ` improvement vs. `CAR+drop-last` | `1.3–4.5×` lower (`18.9k/48.6k/452` vs. `70.1k/61.9k/2.02k`) |
| **Cross-site ranking** (12 UNM cells, `k = 17`) | Tie-preserving Friedman mean rank (descriptive) | **#1 (`2.79`, `p = 4.93e-24`)**; arm-avg. top: Helmert-AIRM (`2.00`) |
| **Discrimination** (P1 `SpectroHelmert`) | Iowa OOF / UNM EO-ON / EO-OFF / EC-ON / EC-OFF AUROC | `0.819` / `0.760` / `0.749` / `0.750` / `0.814` |
| **Balanced operating point** (`τ = 0.50`, P1) | Iowa / Mean ext. / EC-OFF balanced accuracy | **`73.8%` / `74.5%` / `82.0%`** (Sn `68–84%`, Sp `72–80%`) |
| **Matched affine calibration** (`a z + b`, Iowa-fit) | Ext. bal. acc. (`SpectroHelmert` vs. `ShallowConvNet`) | `73.5%` vs. `60.0%` (polarity inversion) |
| **True per-fold `FP-CSW`** (`α = 0.10`, P1) | Raw empirical set coverage (`0` empty sets) | `88.0–94.0%` (`2/7/6` wins/ties/losses vs. `CC-Naive`) |
| **Tremor partialization** (`75` raw UNM EO) | `Raw → ZL → WF` EO AUROC transitions | `12/12` non-negative (`p >= 0.059`); unique `n=6` Hjorth `p=0.076` |
| **One-week ON/OFF reliability** (`n = 25` PD) | ICC(2,1): raw `ApOff`/`ApExp` (centered `ApOff`) | `0.829–0.910` (`0.437–0.547`) |
| **Four-group Mondrian sex parity** (Iowa) | Female–male `α = 0.15` coverage gap (`P1–P3`) | `0.0–1.0 pp` (zero AUROC/Brier loss) |
| **Open-set AD/FTD OOD** (AHEPA, `N = 88`) | Post-hoc EC-matched spectral OOD AUROC | `0.690–0.703` (`13.9–17.4%` dementia flagged at `p95`) |

---

## Public Datasets (Not Redistributed)

All experiments use publicly accessible, de-identified **CC0** OpenNeuro cohorts (zero DUAs required). Pre-modeling exclusions enforced programmatically: `ds007020` (100% overlap/privacy hazard), `ds002778` (author anti-ML caution), and `ds006036` (photic stimulation).

| Role | OpenNeuro ID | Version | Subjects (Recordings) | Online Ref | Modality |
|---|---|---|---|---|---|
| **Train (8-fold CV)** | [`ds004584`](https://openneuro.org/datasets/ds004584) (Iowa) | `v1.0.0` | `149` (`100` PD, `49` HC) | `Pz` | 61-ch EO rest, 500 Hz |
| **Frozen External Test** | [`ds003490`](https://openneuro.org/datasets/ds003490) (UNM) | `v1.1.0` | `50` (`75` ses: `25` PD ON/OFF, `25` HC) | `CPz` | 61-ch EO/EC + 3-axis hand accel, 500 Hz |
| **Track-2 Open-Set OOD** | [`ds004504`](https://openneuro.org/datasets/ds004504) (AHEPA) | `v1.0.8` | `88` (`36` AD, `23` FTD, `29` CN) | `A1–A2` | 19-ch EC rest, 500 Hz |

Download via AWS CLI without credentials, e.g.:
```bash
aws s3 sync --no-sign-request s3://openneuro.org/ds004584 ./raw_data/ds004584
aws s3 sync --no-sign-request s3://openneuro.org/ds003490 ./raw_data/ds003490
aws s3 sync --no-sign-request s3://openneuro.org/ds004504 ./raw_data/ds004504
```

---

## Repository Structure

```text
spectrohelmert/
├── src/
│   ├── fpcsw/                        # Shared conformal / QC / DGX utilities
│   └── papers/paper3_pd_eeg/         # PartCoh-LogFOOOF, Helmert-BuresEEG, baselines,
│                                     # tremor partialization, v9/audit/figure scripts
├── notebooks/                        # 01–09 reproducible Colab/DGX notebooks
├── scripts/                          # Standalone reproduction helpers
├── tests/
│   └── test_paper3_pd_eeg.py         # Unit tests verifying algebraic invariants & APIs
├── figures/
│   └── fig1_spectrohelmert_v10.drawio  # Editable Draw.io source for Figure 1
├── results/                          # Compact aggregate JSON outputs (no raw EEG)
├── evidence_integrity/               # Sections 22–33 audit deliverables (manifest,
│                                     # live 48-ref check, 586-record search log, network)
├── CITATION.cff
├── LICENSE                           # MIT License
├── pyproject.toml
└── requirements.txt
```

---

## Installation & Unit Tests

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -q tests/test_paper3_pd_eeg.py
```

The unit tests verify exact `Pz`/`CPz` algebraic Helmert invariance, strictly SPD post-Helmert Huber/Tyler scatter with zero NaNs, fixed-mode `2–45 Hz` `log10`-PSD parameterization, two-bound Nolte vs. Wiener partialization with circular-shift surrogates, and `TF32=False` checks without requiring raw EEG downloads.

---

## Reproducing Key Analyses & Figures

1. **Full pipeline notebooks (`notebooks/01_*.ipynb` – `09_*.ipynb`):** Execute sequentially with Google Colab Pro / DGX GPU or local CUDA environment pointing to your downloaded OpenNeuro folders.
2. **Strengthening controls & per-fold conformal export:**
   ```bash
   python src/papers/paper3_pd_eeg/run_v9_strengthening_experiments.py
   ```
3. **Publication Figures 1–2 (v10 `figures4papers` house style):**
   ```bash
   python src/papers/paper3_pd_eeg/fig1_v10.py
   python src/papers/paper3_pd_eeg/figures_v10.py
   ```
4. **Evidence integrity & live citation verification audit (Sections 22–33):**
   ```bash
   python src/papers/paper3_pd_eeg/run_evidence_integrity_audit.py
   ```

---

## License & Citation

This repository is released under the **MIT License** ([`LICENSE`](LICENSE)). Raw EEG datasets remain under their original CC0-1.0 OpenNeuro licenses. No external funding was received for this work.

```bibtex
@article{Singh2026SpectroHelmert,
  author  = {Singh, Sukhpal and Pannu, Husanbir Singh and Saini, Poonam},
  title   = {SpectroHelmert: Reference-Invariant Biophysical Modeling, Raw-Waveform Tremor Partialization, and Conformal Auditing for Cross-Site {Parkinson's} Resting {EEG}},
  journal = {Journal of Neural Engineering},
  year    = {2026},
  note    = {Submitted manuscript; code at https://github.com/sukhpalsinghresearch/spectrohelmert}
}
```
