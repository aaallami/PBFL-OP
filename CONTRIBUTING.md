# Contributing to PBFL-OP

Thank you for your interest in contributing. This project is a research
codebase accompanying a peer-reviewed paper submission. Contributions
that improve reproducibility, extend the framework, or add real-world
clinical validation are particularly welcome.

---

## How to Contribute

### Bug Reports

Open a GitHub issue with:
- A minimal reproducible example
- Your Python version and OS
- The full traceback

### Numerical Discrepancies

If you find a result that does not match the paper:

1. Run `python run_all.py --seeds 42 --skip-sweep --skip-sanity`
2. Compare with `results/tables_output.txt`
3. Open an issue with the discrepancy and your environment details (Python, torch and numpy versions, CPU count)

### Extensions

Planned extensions where contributions are welcome:

- **Asynchronous FL:** Adapting the protocol to asynchronous round
  scheduling (relevant for telehealth sites with irregular connectivity)
- **Gradient compression:** Integrating Deep Gradient Compression
  (Lin et al., ICLR 2018) to reduce per-round communication cost
- **Fairness regularization:** Adding federated fairness constraints
  (Du et al., SDM 2021) for rare phenotypic subgroups
- **Real data integration:** If you have access to IRB-approved ABA
  multi-site data and wish to run a real validation study, please
  open an issue to discuss collaboration

---

## Code Style

- Follow PEP 8
- Docstrings for all functions
- Numerical constants must be documented with their clinical or
  mathematical source (see existing code for examples)
- Seed any stochastic operations and document the seed

---

## Ethical Considerations

This code generates synthetic ABA therapy data. Any extension that
processes real client data must:

1. Have IRB / ethics board approval before data collection
2. Ensure all data are de-identified per HIPAA Safe Harbor or Expert
   Determination method
3. Not commit any real clinical data (even de-identified) to this repository
4. Follow your institution's data governance policies

---

## Pull Request Process

1. Fork the repository and create a branch from `main`
2. Make your changes with clear, well-documented commits
3. Run `python run_all.py --seeds 42` and confirm results are unchanged
   (or document what changed and why)
4. Open a pull request with a clear description of the change
