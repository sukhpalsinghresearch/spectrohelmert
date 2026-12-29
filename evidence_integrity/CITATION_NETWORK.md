# CITATION_NETWORK — Paper #3 (OpenAlex Directed Citation Graph)

**Audit Date:** 2026-12-29 | **Protocol:** Section 29 (Semantic & Citation-Network Mapping)

> **Exploratory Caveat:** Network sparsity, isolated nodes, or weak cross-stream connections reflect exploratory citation-graph structure and API indexing limits. Absence of an edge MUST NOT automatically be claimed as proof of a research gap.

## 1. Graph Summary
- **Nodes (OpenAlex-resolved v9 refs + top discovered candidates):** `70`
- **Directed internal citation edges (`source cites target`):** `139`
- **Connected components:** `8` (largest component: `63` nodes; isolated: `7`)
- **Cross-stream bridge edges:** `52`
- **Stream counts:** `{'PD_EEG_Clinical_DL_Benchmarks': 36, 'Connectivity_Tremor': 5, 'Spectral_Aperiodic': 16, 'Riemannian_Geometry_Transport': 10, 'Conformal_Reliability': 3}`

## 2. Cross-Stream Connections (Between Research Communities)
| Stream Pair | Directed Citation Edges |
|---|---:|
| `PD_EEG_Clinical_DL_Benchmarks` ↔ `Spectral_Aperiodic` | 40 |
| `PD_EEG_Clinical_DL_Benchmarks` ↔ `Riemannian_Geometry_Transport` | 7 |
| `Connectivity_Tremor` ↔ `PD_EEG_Clinical_DL_Benchmarks` | 2 |
| `Conformal_Reliability` ↔ `PD_EEG_Clinical_DL_Benchmarks` | 2 |
| `Connectivity_Tremor` ↔ `Spectral_Aperiodic` | 1 |

## 3. Top 15 Network Hubs (Internal Degree)
| Label | Role | Stream | Year | Global Cites | In-Deg | Out-Deg |
|---|---|---|---:|---:|---:|---:|
| `T3_43` | `v9_cited_ref` | `Spectral_Aperiodic` | 2020 | 2857 | 24 | 2 |
| `REF_LAWHERN2018` | `v9_cited_ref` | `PD_EEG_Clinical_DL_Benchmarks` | 2018 | 6883 | 11 | 1 |
| `NEW_2022_06304` | `discovered_candidate` | `Spectral_Aperiodic` | 2022 | 250 | 7 | 5 |
| `REF_SCHIRRMEISTER2017` | `v9_cited_ref` | `PD_EEG_Clinical_DL_Benchmarks` | 2017 | 5002 | 10 | 1 |
| `T3_37` | `v9_cited_ref` | `Spectral_Aperiodic` | 2022 | 336 | 6 | 3 |
| `REF_ICLABEL2019` | `v9_cited_ref` | `PD_EEG_Clinical_DL_Benchmarks` | 2019 | 2882 | 9 | 0 |
| `NEW_2019_25994` | `discovered_candidate` | `PD_EEG_Clinical_DL_Benchmarks` | 2019 | 244 | 8 | 1 |
| `NEW_2022_35907` | `discovered_candidate` | `Spectral_Aperiodic` | 2022 | 184 | 8 | 1 |
| `NEW_2026_21743` | `discovered_candidate` | `Spectral_Aperiodic` | 2026 | 5 | 0 | 9 |
| `NEW_2025_03025` | `discovered_candidate` | `Spectral_Aperiodic` | 2025 | 13 | 2 | 6 |
| `NEW_2024_24280` | `discovered_candidate` | `Spectral_Aperiodic` | 2024 | 239 | 6 | 1 |
| `NEW_2023_75836` | `discovered_candidate` | `PD_EEG_Clinical_DL_Benchmarks` | 2023 | 41 | 4 | 3 |
| `NEW_2024_35052` | `discovered_candidate` | `PD_EEG_Clinical_DL_Benchmarks` | 2024 | 26 | 0 | 7 |
| `NEW_2026_86826` | `discovered_candidate` | `Spectral_Aperiodic` | 2026 | 1 | 0 | 7 |
| `NEW_2026_00181` | `discovered_candidate` | `Spectral_Aperiodic` | 2026 | 2 | 0 | 6 |

## 4. Hub Subgraph (Mermaid)
```mermaid
flowchart LR
  T3_37["T3_37"]
  NEW_2019_25994["NEW_2019_25994"]
  T3_37 --> NEW_2019_25994
  T3_43["T3_43"]
  T3_37 --> T3_43
  T3_43 --> NEW_2019_25994
  REF_LAWHERN2018["REF_LAWHERN2018"]
  REF_SCHIRRMEISTER2017["REF_SCHIRRMEISTER2017"]
  REF_LAWHERN2018 --> REF_SCHIRRMEISTER2017
  REF_SCHIRRMEISTER2017 --> REF_LAWHERN2018
  NEW_2022_06304["NEW_2022_06304"]
  REF_ICLABEL2019["REF_ICLABEL2019"]
  NEW_2022_06304 --> REF_ICLABEL2019
  NEW_2022_06304 --> NEW_2019_25994
  NEW_2022_06304 --> T3_43
  NEW_2022_35907["NEW_2022_35907"]
  NEW_2022_06304 --> NEW_2022_35907
  NEW_2019_25994 --> T3_43
  NEW_2024_24280["NEW_2024_24280"]
  NEW_2024_24280 --> T3_43
  NEW_2022_35907 --> T3_43
  NEW_2023_75836["NEW_2023_75836"]
  NEW_2023_75836 --> T3_43
  NEW_2023_75836 --> NEW_2022_06304
  NEW_2023_75836 --> NEW_2022_35907
  NEW_2024_35052["NEW_2024_35052"]
  NEW_2024_35052 --> T3_43
  NEW_2024_35052 --> NEW_2022_06304
  NEW_2024_35052 --> T3_37
  NEW_2024_35052 --> NEW_2022_35907
  NEW_2024_35052 --> NEW_2023_75836
  NEW_2024_35052 --> NEW_2024_24280
  NEW_2025_03025["NEW_2025_03025"]
  NEW_2025_03025 --> REF_ICLABEL2019
  NEW_2025_03025 --> T3_43
  NEW_2025_03025 --> NEW_2022_06304
  NEW_2025_03025 --> NEW_2022_35907
  NEW_2025_03025 --> NEW_2023_75836
  NEW_2025_03025 --> NEW_2024_24280
  NEW_2026_21743["NEW_2026_21743"]
  NEW_2026_21743 --> REF_ICLABEL2019
```

## 5. Isolated Nodes
`REF_TYLER1987`, `REF_BURG1975`, `NEW_2026_63538`, `T3_11`, `T3_04`, `REF_HJORTH1975`, `REF_COLLINS2024`
