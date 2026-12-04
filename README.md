# PBFL-OP: Personalized Behavioral Federated Learning for Outcome Prediction in ABA Therapy

[![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-see%20LICENSE-lightgrey.svg)](LICENSE)
[![Paper](https://img.shields.io/badge/paper-under%20review-red.svg)](#citation)

---

## Overview

PBFL-OP is a personalized federated learning system for predicting outcomes in Applied Behavior Analysis (ABA) therapy across several clinics, without moving any client records off site.

Clinics that run ABA programs collect useful data, but each one is too small to learn much on its own, and privacy laws (HIPAA, GDPR) stop them from pooling records. PBFL-OP lets them train together while the data stays where it is. For every client it predicts two things:

- the skill acquisition rate (programs mastered per month)
- whether the client is in a Discrete Trial Training (DTT) or Natural Environment Training (NET) program

### What the method does

- **Keeps the encoder at home.** Each clinic has its own temporal encoder that never leaves the site. Only the three small prediction heads are shared, which is about 1.6% of the model (12,483 of 791,875 parameters).
- **Meta-learns the shared heads.** The shared heads are trained with a first-order (Reptile-style) meta-learning update, so each clinic can adapt them to its own population.
- **Personalizes locally.** After every round, each clinic fine-tunes its own model with a proximal term that keeps its heads close to the shared ones.
- **Adds differential privacy.** Every head update is clipped and has Gaussian noise added before it leaves the clinic. The privacy cost is tracked with Rényi differential privacy (RDP).

---

## Installation

```bash
git clone https://github.com/aaallami/PBFL-OP.git
cd PBFL-OP
pip install -r requirements.txt
```

We used Python 3.13. You don't need a GPU; everything runs on CPU.

---

## Quickstart

To train one method:

```bash
python train_pbflop.py --seed 42
python train_fedavg.py --seed 7
```

Each script prints the MSE and Cohen's kappa for every site and saves a JSON file in `results/`.

To run everything from the paper (all methods on seeds 42, 7 and 123, plus the privacy sweep):

```bash
python run_all.py
```

Then build the tables and figures:

```bash
python compute_heterogeneity.py
python make_tables.py
python make_figures.py
```

A single method takes between half a minute and five minutes on a normal CPU. The full run takes about an hour and a half.

Other useful options:

```bash
python run_all.py --seeds 42                              # one seed only
python run_all.py --methods FedAvg PBFL_OP --skip-sweep   # selected methods, no sweep
```

---

## Repository Layout

```
common.py                  shared code: cohort generation, model, loss, federated and DP helpers, evaluation
train_centralized.py       centralized training on pooled data
train_local_only.py        each site trains on its own data
train_fedavg.py            FedAvg
train_fedprox.py           FedProx
train_pfedme.py            pFedMe
train_per_fedavg.py        Per-FedAvg
train_fedavg_pidtt.py      FedAvg with DTT-weighted loss
train_pbflop_nopriv.py     PBFL-OP without differential privacy
train_pbflop.py            PBFL-OP
run_privacy_sweep.py       PBFL-OP at several privacy budgets
compute_heterogeneity.py   cohort statistics and Wasserstein distances between sites
make_tables.py             prints the tables from the saved results
make_figures.py            draws the figures from the saved results
run_all.py                 runs everything
results/                   our saved outputs
figures/                   our figures
```

All settings (rounds, learning rates, privacy parameters, seeds) are at the top of `common.py`.

---

## Method Summary

### One communication round

Five sites (Early Intensive DTT, Naturalistic NET, Mixed Protocol, Adolescent Transition, Rural Telehealth) keep their records locally. In each round `r`:

```
Server                              Clinical sites (in parallel)
------                              ----------------------------
Send shared heads phi^(r)  ------>  1. Load phi^(r) next to the local encoder theta_i
                                    2. Run K_inner SGD steps on local data
                                    3. Head update: Delta_i = phi^(r) - phi_i
                                    4. Clip Delta_i to norm C_r, add N(0, sigma^2 C_r^2 I)
Average the noisy updates  <------  5. Send the noisy head update
phi^(r+1)
                                    6. Personalize the full local model (never sent)
```

### Objective

```
min over {theta_i, phi_i}, phi :   1/N  sum_i [ F_i(theta_i, phi_i) + lambda/2 * ||phi_i - phi||^2 ]
```

Here `theta_i` is the encoder of site `i` (it stays on site), `phi_i` are that site's prediction heads, and `phi` are the shared heads.

### Privacy

Each round costs at most `q^2 * alpha / (2 sigma^2)` in RDP. After `R` rounds:

```
epsilon(delta) <= R * q^2 * alpha / (2 sigma^2) + log(1/delta) / (alpha - 1)
```

The default settings are `sigma = 1.0`, `q = 0.025`, `alpha = 10`, `delta = 1e-5` and `R = 50` rounds.

---

## Citation

If you use this code, please cite:

```bibtex
@article{allami2026pbflop,
  title   = {PBFL-OP: Personalized Behavioral Federated Learning for Outcome Prediction in ABA Therapy},
  author  = {Allami, Ali Ataeemh and Mnati, Mustafa N. and Al-Khaleefa, Ahmed Salih and Alsaedi, Faisal and Abdulla, Shahab},
  journal = {Under review},
  year    = {2026}
}
```

---

## Contact

For questions about the code or the paper, or for licensing, email Ali Ataeemh Allami at ali_ataeemh@uomisan.edu.iq.

---

## License

**This software is proprietary and owned by Ali Ataeemh Allami. It is NOT open source.**

Academic and non-commercial research use is free under the terms in [LICENSE](LICENSE). Commercial use needs a separate written license agreement; contact ali_ataeemh@uomisan.edu.iq.

> ⚠️ This is a research prototype. It is not FDA-cleared, and you should not use it for clinical decisions without independent validation and regulatory approval.
