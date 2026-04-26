# Frequency-Dependent Basket Cell Inhibition in the Dentate Gyrus

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.17597078.svg)](https://doi.org/10.5281/zenodo.17597078)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)

A 1,000-cell network model of the dentate gyrus demonstrating a phase-transition-like emergence of frequency-dependent basket cell inhibition and pattern separation at gamma frequencies.

**Manuscript title:** *Frequency-Dependent Basket Cell Inhibition Optimizes Pattern Separation at Gamma Frequencies in Dentate Gyrus*

**Status:** Under review at *eNeuro* (April 2026).

---

## Overview

This repository contains the simulation code accompanying the manuscript above. The model implements:

- **1,000 granule cells (GCs) + 100 basket cells (BCs)** organized as a feedforward inhibitory network.
- **Three perforant-path inputs** (DD / MD / PD) implemented with the Tsodyks–Markram short-term plasticity model.
- **100 computational replicates** per condition with biologically motivated synaptic-weight noise (lognormal, σ = 0.3) and 1 ms spike-timing jitter.
- **Pure Python** implementation (NumPy, SciPy, matplotlib). No NEURON or NMODL required.

A companion single-cell paper characterizing the perforant-path synaptic dynamics is currently under review at *Hippocampus*; the preprint and code archive are available at Zenodo, DOI: [10.5281/zenodo.19648449](https://doi.org/10.5281/zenodo.19648449).

---

## Key findings (n = 100 computational replicates)

| Frequency | BC-mediated GC reduction (mean ± SD) | Pattern Separation Index (PSI, mean ± SEM) |
|-----------|---------------------------------------|--------------------------------------------|
| 8 Hz (theta)   | −4.5 ± 23.0 %  | 0.000 ± 0.000 |
| 15 Hz (beta)   | −3.1 ± 22.6 %  | 0.001 ± 0.000 |
| 30 Hz (low γ)  |  +4.1 ± 25.8 % | 0.064 ± 0.002 |
| 40 Hz (high γ) | **+55.2 ± 15.0 %** | **0.157 ± 0.003** |

- **Phase transition** in BC inhibition between 30 Hz and 40 Hz.
- **40 Hz produced the maximum PSI in all 16/16 tested conditions** (4 input-overlap levels × 4 lateral-inhibition strengths).
- **One-way ANOVA across frequencies:** F(3, 6396) = 1483, p < 0.001.

See `N100_complete_summary.md` (in the manuscript supplementary materials) for full numerical details.

---

## Repository structure

```
.
├── README.md                        # this file
├── CHANGELOG.md                     # v1 → v2.0.0 changes
├── CITATION.cff                     # GitHub citation metadata
├── LICENSE                          # MIT
├── requirements.txt                 # Python dependencies
├── .gitignore
│
├── main/                            # v2.0.0 scripts (n_trials = 100)
│   ├── 01_resonance_frequency_analysis.py
│   ├── 02_beta_mystery_investigation.py
│   ├── 03_beta_instability_analysis.py
│   ├── 04_bc_resonance_integration.py
│   ├── 05_additional_analysis_20hz.py
│   ├── 06_bc_inhibition_test_robust.py        # Headline result: 55% reduction at 40 Hz
│   ├── 07_network_size_comparison_robust.py
│   ├── 08_bc_parameter_optimization.py
│   ├── 09_pattern_separation_optimization.py  # Headline result: 16/16 conditions, ANOVA F=1483
│   └── run_all.sh                             # convenience script
│
├── legacy_v1/                       # original v1.x scripts (preserved for historical reproducibility)
│   └── ...
│
├── Figures/                         # PNG outputs from v2.0.0 runs
│   ├── 01_resonance_*.png
│   ├── 06_bc_inhibition_*.png
│   ├── 09_pattern_separation_*.png
│   └── ...
│
└── data/                            # CSV statistics outputs
    ├── bc_inhibition_statistics_*.csv
    ├── pattern_separation_raw_corrected_*.csv
    ├── bc_parameter_sweep_stats_final_*.csv
    └── network_size_statistics_*.csv
```

---

## Requirements

- Python ≥ 3.9 (tested on 3.11)
- See `requirements.txt`. Core libraries: NumPy, SciPy, matplotlib, pandas.

The simulations are **pure Python** and have no platform-specific dependencies. They have been verified on macOS (Apple Silicon) and Linux.

---

## How to reproduce the results

```bash
# 1. Clone
git clone https://github.com/tckamijo/dentate-gyrus-frequency-inhibition.git
cd dentate-gyrus-frequency-inhibition

# 2. Set up Python environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 3. Run the headline experiments individually
cd main
python3 06_bc_inhibition_test_robust.py        # ~10 min on Apple Silicon
python3 09_pattern_separation_optimization.py  # ~60–120 min

# 4. Or run all nine scripts in sequence
bash run_all.sh                                # ~6–10 h overnight
```

All scripts default to `n_trials = 100`. Outputs (CSV, PNG, TIFF) are written to the working directory with a timestamped filename and additionally tee'd to a `*_run.log` file when run via `run_all.sh`.

---

## Implementation notes

### Synaptic dynamics
Each pathway is modeled with the Tsodyks–Markram framework using parameters fit to in-vitro recordings (see companion paper, Zenodo DOI: 10.5281/zenodo.19648449):

| Pathway | τ_rec (ms) | τ_facil (ms) | U |
|---------|-----------|--------------|---|
| DD (lateral perforant path) | 248  | 133 | 0.20 |
| MD (medial perforant path)  | 3977 | 27  | 0.30 |
| PD (decomposed: SuM)        | 350  | 45  | 0.28 |
| PD (decomposed: MS)         | 180  | 85  | 0.18 |
| PD (decomposed: MC)         | 480  | 25  | 0.38 |

The three PD components are combined with frequency-dependent weights (Gaussian for SuM, sigmoid for MS, linear-saturating for MC). See the companion paper Methods for derivation.

### Noise model
- **Synaptic weights:** lognormal distribution, σ = 0.3 (effective CV ≈ 0.31) for DD/MD/PD; σ = 0.2 (CV ≈ 0.20) for PP→BC.
- **Spike timing:** additive Gaussian jitter, σ = 1 ms.
- **Initial conditions:** V(0) = V_rest, x(0) = 1 (deterministic).
- **Replicate generation:** each of the 100 replicates uses an independently re-instantiated network with newly drawn weights and jittered inputs.

### Numerical integration
Forward Euler, Δt = 0.1 ms.

---

## Citation

If you use this code, please cite both this repository and the manuscript:

```bibtex
@software{kamijo_2026_derivative1_code,
  author       = {Kamijo, Tadanobu Chuyo and Nakajima, Naoki and Aihara, Takeshi},
  title        = {{Frequency-Dependent Basket Cell Inhibition in the
                   Dentate Gyrus: simulation code (v2.0.0)}},
  year         = 2026,
  publisher    = {Zenodo},
  version      = {v2.0.0},
  doi          = {10.5281/zenodo.17597078},
  url          = {https://github.com/tckamijo/dentate-gyrus-frequency-inhibition}
}

@article{kamijo_2026_derivative1_manuscript,
  author  = {Kamijo, Tadanobu Chuyo and Nakajima, Naoki and Aihara, Takeshi},
  title   = {{Frequency-Dependent Basket Cell Inhibition Optimizes
              Pattern Separation at Gamma Frequencies in Dentate Gyrus}},
  journal = {eNeuro},
  year    = {2026},
  note    = {Under review}
}
```

The Zenodo DOI above will be updated to the v2.0.0 version DOI once this release is published.

A `CITATION.cff` file is also provided for GitHub's "Cite this repository" feature.

---

## Funding

This work was supported by:

- **JSPS KAKENHI** grants 23K10504 and 26K14169
- **Toho University School of Medicine Project Research Grant**

---

## Contact

**Tadanobu Chuyo Kamijo, MD, PhD**
Department of Systems Physiology, Graduate School of Medicine, University of the Ryukyus
1076 Kiyuna, Ginowan, Okinawa 901-2720, Japan
E-mail: tadanobu@cs.u-ryukyu.ac.jp
ORCID: [0000-0001-6587-7231](https://orcid.org/0000-0001-6587-7231)

---

## License

MIT License — see `LICENSE`.
