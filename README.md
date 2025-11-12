# Frequency-Dependent Basket Cell Inhibition in Hippocampal Dentate Gyrus

Computational analysis code accompanying the manuscript:

**"Frequency-Dependent Basket Cell Inhibition Optimizes Pattern Separation at Gamma Frequencies in Dentate Gyrus"**  
Kamijo TC, Nakajima N, Aihara T. (2024)

---

## Overview

This repository contains the complete analysis pipeline for investigating frequency-dependent basket cell inhibition and pattern separation in a computational model of the hippocampal dentate gyrus network (1000 granule cells, 100 basket cells).

**Key findings reproduced by this code:**
- Four network resonance frequencies: 2.1 Hz (Delta), 4.8 Hz (Theta), 12.75 Hz (Beta), 40 Hz (Gamma)
- Frequency-dependent inhibition: 4% (low freq) → 70% (Gamma)
- Optimal pattern separation at 40 Hz (Gamma)
- Different BC connectivity strategies for different frequency bands

---

## Repository Structure

```
.
├── main/                  # Analysis scripts (01-09)
├── data/                  # Generated CSV data files
├── Figures/               # Generated figures (PNG and TIFF)
├── README.md             # This file
├── LICENSE               # MIT License
└── requirements.txt      # Python dependencies
```

---

## Requirements

- Python 3.8 or higher
- Required packages:
  ```
  numpy>=1.20.0
  matplotlib>=3.3.0
  pandas>=1.2.0
  scipy>=1.6.0
  ```

---

## Installation

1. Clone this repository:
```bash
git clone https://github.com/tckamijo/hippocampus-three-pathway-model.git
cd hippocampus-three-pathway-model
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

---

## Usage

### Running Individual Analyses

Navigate to the `main/` directory and run scripts in order:

```bash
cd main
python 01_resonance_frequency_analysis.py
```

Each script generates:
- Corresponding figure(s) in `../Figures/`
- CSV data files in `../data/`

### Analysis Pipeline

**Main analyses (Figures 1-7):**

| Script | Output | Description | Runtime |
|--------|--------|-------------|---------|
| `01_resonance_frequency_analysis.py` | Figure 1 | Network resonance frequencies | ~15 min |
| `02_beta_mystery_investigation.py` | Figure 2 | Beta band analysis | ~10 min |
| `03_beta_instability_analysis.py` | Supp Fig 1 | Beta instability details | ~12 min |
| `04_bc_resonance_integration.py` | Figure 3 | BC-resonance integration | ~18 min |
| `05_additional_analysis_20hz.py` | Figure 4 | PD pathway 20 Hz transition | ~8 min |
| `06_bc_inhibition_test_robust.py` | Supp Fig 2 | BC inhibition (n=30 trials) | ~25 min |
| `07_network_size_comparison_robust.py` | Supp Fig 3 | Network size validation (n=30) | ~30 min |
| `08_bc_parameter_optimization.py` | Figure 5 | BC parameter sweep | ~45 min |
| `09_pattern_separation_optimization.py` | Figures 6-7 | Pattern separation analysis | ~20 min |

**Note:** Runtime estimates are for a standard desktop computer (2023).

### Running All Analyses

To reproduce all figures:

```bash
cd main
for script in 0{1..9}_*.py; do
    echo "Running $script..."
    python "$script"
done
```

Total runtime: ~3 hours

---

## Output Files

### Figures

Generated in `Figures/` directory:
- PNG format (for viewing)
- TIFF format (publication quality)

**Main Figures:**
- `Figure1_Resonance_Frequency_Analysis.*` - Network resonances
- `Figure2_BC_Inhibition_Effects.*` - Frequency-dependent BC inhibition
- `Figure3_BC_Optimal_Parameters.*` - Optimal BC connectivity
- `Figure4_BC_Parameter_Heatmaps.*` - Parameter space exploration
- `Figure5_BC_Resonance_Integration.*` - BC-resonance interactions
- `Figure6_Beta_Instability_Analysis.*` - Beta band instability
- `Figure7_Pattern_Separation_Optimization.*` - Pattern separation results

**Supplementary Figures:**
- `FigureS1_Beta_Mystery_Investigation.*`
- `FigureS2_Network_Size_Comparison.*`
- `FigureS3_Additional_20Hz_Analysis.*`

### Data Files

Generated in `data/` directory as CSV files:

| File | Description |
|------|-------------|
| `bc_inhibition_raw_data_*.csv` | Raw BC inhibition measurements |
| `bc_inhibition_statistics_*.csv` | Statistical summaries |
| `bc_parameter_sweep_raw_*.csv` | Parameter optimization results |
| `network_size_raw_data_*.csv` | Network size comparison data |
| `network_size_statistics_*.csv` | Size comparison statistics |
| `pattern_separation_raw_*.csv` | Pattern separation metrics |

All CSV files include:
- Headers describing each column
- Timestamp in filename for version tracking
- Standard format compatible with pandas

---

## Model Parameters

The computational model implements:

**Network:**
- 1000 granule cells
- 100 basket cells
- 10% BC-to-GC connectivity (sparse, biologically realistic)
- Lognormal weight distributions

**Synaptic Dynamics (Tsodyks-Markram model):**

| Pathway | Type | τ_rec | U | Resonance |
|---------|------|-------|---|-----------|
| DD (Distal) | Facilitation | 248 ms | 0.20 | 2.1 Hz |
| MD (Middle) | Depression | 3977 ms | 0.30 | 4.8 Hz |
| PD (Proximal) | Freq-dependent | 460/184 ms | 0.32/0.21 | 20 Hz transition |

For complete model specifications, see the Methods section of the manuscript.

---

## Reproducibility Notes

- **Random seeds:** Scripts use fixed random seeds where applicable for reproducibility
- **Trial numbers:** Main analyses use n=10 trials; validation scripts (06-07) use n=30
- **Statistical robustness:** Increasing from n=10 to n=30 reduces SEM by ~42%
- **Platform independence:** Code tested on macOS, Linux, and Windows

**Expected minor variations:**
- Exact numerical values may vary slightly across platforms due to floating-point differences
- Overall patterns and statistical significance remain consistent

---

## Citation

If you use this code in your research, please cite:

```bibtex
@article{kamijo2024frequency,
  title={Frequency-Dependent Basket Cell Inhibition Optimizes Pattern Separation at Gamma Frequencies in Dentate Gyrus},
  author={Kamijo, Tadanobu C and Nakajima, Naoki and Aihara, Takeshi},
  journal={Cognitive Neurodynamics},
  year={2024},
  note={In press}
}
```

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## Contact

**Tadanobu C. Kamijo**  
Department of Systems Physiology, University of the Ryukyus  
Email: [your-email]  
ORCID: [0000-0001-6587-7231](https://orcid.org/0000-0001-6587-7231)

---

## Acknowledgments

This work was supported by [funding information].

We thank [collaborators/lab members] for helpful discussions.

---

## Related Publications

1. Kamijo TC, et al. (in press). Three-pathway synaptic integration in hippocampal dentate gyrus. *Cognitive Neurodynamics*.
2. Nakajima N, Kamijo T, et al. (2024). Modification of temporal pattern sensitivity. *Cognitive Neurodynamics*, 18, 1047-1059.
3. Kamijo TC, et al. (2014). Input integration around dendritic branches. *Cognitive Neurodynamics*, 8, 267-276.

---

*Last updated: November 2024*
