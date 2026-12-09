# BRACS CONCH v1.5 data audit

HF revision: `a511289348760870f0bb2ac397fb4134b0b04e52`
Official label SHA256: `9622108cf2bbf05b997e03611587ef35e29a658b13afc22f248240c5eb854edf`
HDF5 files: 547; matched official slides: 547
Feature dimensions: `{768: 547}`; coordinates: `{'present': 547}`
Official patient leakage: `{'67': ['train', 'val']}`
Effective patient leakage: `{}

Three-class mapping: `Benign=N/PB/UDH`; `Atypical=FEA/ADH`; `Malignant=DCIS/IC`.

| statistic | patches |
|---|---:|
| min | 193 |
| median | 12740.0 |
| mean | 13642.862888482632 |
| p75 | 18428.0 |
| p90 | 22010.4 |
| p95 | 24639.099999999995 |
| max | 31554 |
| empty | 0 |

`bracs_manifest.csv` is the formal patient-disjoint manifest; `original_split` preserves the official split.
Problems recorded: 0.
