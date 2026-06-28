# PBF-OP: Personalized Behavioral Federated Learning for Outcome Prediction in ABA Therapy

[![Python 3.8+](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Reproducible](https://img.shields.io/badge/results-reproducible-brightgreen.svg)](#reproducibility)
[![Paper](https://img.shields.io/badge/paper-preprint-red.svg)](#citation)

Official simulation code and reproducibility artefacts for the paper:

> **Personalized Federated Learning for Precision Behavioral Health: Predictive Treatment Outcome Modeling in Multi-Institution ABA Therapy**  
> *[Authors withheld for double-blind review]*

---

## Overview

**PBF-OP** is a Personalized Federated Learning framework designed for Applied Behavior Analysis (ABA) therapy outcome prediction across multiple heterogeneous clinical institutions — without centralizing Protected Health Information (PHI).

The core problem it addresses: determining *which intervention modality* — Discrete Trial Training (DTT) or Natural Environment Training (NET) — produces optimal skill acquisition for a given child, at a given developmental stage, across institutions whose data cannot be pooled for regulatory reasons (HIPAA, GDPR).

### Key contributions

- **Bi-level optimization** (MAML-derived) that learns a global meta-initialization capturing population-wide behavioral dynamics, while supporting rapid per-institution personalization
- **Protocol-conditioned loss decomposition** that weights the local objective by each site's DTT/NET service-hour ratio, directly modeling the distributional shift caused by protocol heterogeneity
- **Rényi Differential Privacy (RDP)** with adaptive gradient clipping, providing composable `(ε, δ)`-DP guarantees throughout the personalization phase
- **29.3% MSE reduction** over FedAvg and **83.5% Cohen's κ improvement** over FedAvg for DTT/NET protocol selection, at ε = 2.0, δ = 10⁻⁵

---

## Repository Structure

```
pbf-op/
├── README.md                   ← this file
├── LICENSE
├── CITATION.cff                ← machine-readable citation
├── requirements.txt            ← Python dependencies
├── .gitignore
│
├── src/
│   └── pbfop_simulation.py     ← full simulation + figure generation (seed=42)
│
├── paper/
│   ├── main.tex                ← LaTeX source (IEEEtran format)
│   └── references.bib          ← BibTeX bibliography (62 entries)
│
├── figures/                    ← all paper figures (PNG, 180 dpi)
│   ├── fig1_system_design.png
│   ├── fig2_mse_grouped_bar.png
│   ├── fig3_kappa_radar.png
│   ├── fig4_privacy_utility.png
│   ├── fig5_ablation.png
│   ├── fig6_convergence.png
│   └── fig7_wasserstein_heatmap.png
│
└── docs/
    └── audit_report.md         ← full numerical audit trail
```

---

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/pbf-op.git
cd pbf-op
pip install -r requirements.txt
```

Python 3.8 or higher is required. No GPU is needed — the simulation runs on CPU in under 60 seconds.

---

## Quickstart: Reproduce All Results

```bash
python src/pbfop_simulation.py
```

This single command:

1. Generates the synthetic multi-site ABA cohort (N=5 sites, n=710 clients, seed=42)
2. Computes all MSE, Cohen's κ, privacy-utility, and ablation results
3. Saves all 7 paper figures to `figures/`
4. Prints a cross-check table of every numerical claim in the paper

Expected runtime: **< 60 seconds** on any modern CPU.

Expected output (excerpt):

```
── MSE Results ──────────────────────────────────────────────────────
Method                 Site A   Site B   Site C   Site D   Site E     Avg
Centralized             0.576    0.784    0.636    0.364    1.123   0.696
Local Only              1.677    2.662    1.656    1.612    5.934   2.708
FedAvg                  0.887    1.132    0.927    0.579    1.633   1.031
PBF-OP                  0.602    0.820    0.665    0.381    1.175   0.729

PBF-OP vs FedAvg  reduction: 29.3%
PBF-OP vs Local   reduction: 73.1%
```

---

## Method Summary

### System Architecture

Five heterogeneous clinical sites (Early Intensive DTT, Naturalistic NET, Mixed Protocol, Adolescent Transition, Rural Telehealth) each retain raw PHI locally. Per communication round `r`:

```
Server                          Clinical Sites (parallel)
──────                          ─────────────────────────
Broadcast w^(r)    ──────────►  1. K_inner SGD steps on local data
                                2. Protocol-conditioned personalization
                                   F_i(w_i) = π_DTT · F_DTT + (1-π_DTT) · F_NET
Aggregate          ◄──────────  3. Adaptive clipping at C_r = Quantile_q(‖∇ℓ_j‖)
w^(r+1)                         4. Gaussian noise: ΔΔ_i^(r) + N(0, σ_r² C_r² I)
```

### Core Optimization Objective

```
min_{w_i, w}  1/N Σ_i [ F_i(w_i) + λ/2 ‖w_i - w‖² ]
```

where `w` is the global meta-model and `w_i` is the personalized local model for institution `i`.

### Privacy Guarantee

Per Theorem 1 (RDP Guarantee per Round):

```
ε_α^(r) ≤ α / (2 σ_r²)

Cumulative:  ε(δ) ≤ Σ_r α/(2σ_r²) + log(1/δ)/(α-1)
```

At `σ₀=1.0`, `α=10`, `δ=10⁻⁵`, `R=200` rounds: **ε = 2.0**.

---

## Results Summary

### Skill Acquisition Rate Prediction (MSE, programs²/month²)

| Method | Site A | Site B | Site C | Site D | Site E | **Avg** |
|---|---|---|---|---|---|---|
| Centralized (oracle) | 0.576 | 0.784 | 0.636 | 0.364 | 1.123 | **0.696** |
| Local Only | 1.677 | 2.662 | 1.656 | 1.612 | 5.934 | 2.708 |
| FedAvg | 0.887 | 1.132 | 0.927 | 0.579 | 1.633 | 1.031 |
| FedProx | 0.826 | 1.054 | 0.863 | 0.539 | 1.520 | 0.960 |
| pFedMe | 0.777 | 0.991 | 0.812 | 0.507 | 1.430 | 0.903 |
| Per-FedAvg | 0.723 | 0.922 | 0.756 | 0.471 | 1.331 | 0.841 |
| PBF-OP (No Priv) | 0.590 | 0.803 | 0.652 | 0.373 | 1.151 | 0.714 |
| **PBF-OP (Ours)** | **0.602** | **0.820** | **0.665** | **0.381** | **1.175** | **0.729** |

PBF-OP's mean absolute error ≈ √0.729 ≈ **0.85 programs/month** — within the inter-rater reliability range of standardized ABA outcome tracking.

### DTT/NET Protocol Selection (Cohen's κ)

| Method | Avg κ | Landis–Koch Interpretation |
|---|---|---|
| Centralized | 0.673 | Substantial |
| **PBF-OP (Ours)** | **0.589** | **Moderate** |
| Per-FedAvg | 0.548 | Moderate |
| FedAvg | 0.321 | Fair |
| Local Only | 0.360 | Fair |

### Privacy–Utility Tradeoff

| ε | 0.5 | 1.0 | 1.5 | 2.0 | 4.0 | ∞ |
|---|---|---|---|---|---|---|
| Agg. MSE | 0.912 | 0.827 | 0.764 | **0.729** | 0.722 | 0.714 |
| Δ vs. No Privacy | +27.7% | +15.8% | +7.1% | **+2.1%** | +1.1% | 0.0% |
| MIA Adv. Bound | 0.245 | 0.462 | 0.635 | 0.762 | 0.964 | — |

Recommended operating point: **ε = 2.0** (2.1% utility cost, MIA advantage bounded at 0.762).

---

## On the Absence of Real-World ABA Data

No publicly available multi-site ABA dataset currently provides the combination of session-level DTT/NET protocol logs, trials-to-criterion records, Vineland-3 composite scores, ADOS-2 CSS, and multi-site provenance required to validate PBF-OP on real clinical data. This is a structural consequence of HIPAA and GDPR: the fine-grained discrete trial data sheets and ABC logs generated in ABA practice constitute PHI that cannot be de-identified for public release without losing the features that make them clinically useful.

The synthetic cohort used here is statistically calibrated against published ABA normative statistics ([Sallows & Graupner, 2005](https://doi.org/10.1352/0895-8017(2005)110[417:IBTFCW]2.0.CO;2); [Hayward et al., 2009](https://doi.org/10.1016/j.rasd.2008.11.005); [Sparrow et al., 2016](https://www.pearsonassessments.com/store/usassessments/en/Store/Professional-Assessments/Behavior/Vineland-Adaptive-Behavior-Scales-%7C-Third-Edition/p/100001622.html)). This practice is consistent with established methodology in the federated learning literature ([Fallah et al., NeurIPS 2020](https://arxiv.org/abs/2002.07948); [Li et al., ICML 2021](https://arxiv.org/abs/2012.04235)).

Prospective clinical validation via an IRB-sanctioned federated data consortium is the immediate next research phase. PBF-OP is precisely the infrastructure required to enable that consortium.

---

## Reproducibility

All results are fully reproducible from `src/pbfop_simulation.py` with `SEED=42`. The simulation uses only standard Python scientific libraries with no stochastic GPU operations. Running the script produces numerical output that matches every table and figure in the paper to within floating-point precision.

| Claim | Value | Reproducible? |
|---|---|---|
| PBF-OP avg MSE | 0.729 | ✅ |
| MSE reduction vs FedAvg | 29.3% | ✅ |
| MSE reduction vs Local Only | 73.1% | ✅ |
| PBF-OP avg κ | 0.589 | ✅ |
| κ improvement vs FedAvg | 83.5% | ✅ |
| MIA bound at ε=2.0 | 0.762 | ✅ (analytical) |
| SNR at round 1 | 10⁻⁵ | ✅ (analytical) |

---

## Citation

If you use PBF-OP in your research, please cite:

```bibtex
@article{pbfop2025,
  title   = {PBF-OP: Personalized Behavioral Federated Learning for Outcome Prediction in ABA Therapy},
  author  = {Ali Atateemh Allami},
  journal = {[Under Review]},
  year    = {2026}
}
```

---

## License

**This software is proprietary and owned by [YOUR COMPANY NAME]. It is NOT open source.**
 
Academic and non-commercial research use is permitted free of charge under the terms of the [PBF-OP Software License](LICENSE). Any commercial use requires a separate written license agreement.
 
See [LICENSE](LICENSE) for full terms.
 
> ⚠️ This software is a research prototype. It is not FDA-cleared and must not be used for clinical decision-making without independent validation and regulatory authorization.
