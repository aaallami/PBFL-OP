# Changelog

All notable changes to this project are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

---

## [1.0.2] — 2025-01-01

### Fixed
- Corrected "mastery velocity" (non-standard ABA term) to "skill acquisition
  rate" throughout all code, figures, and paper text
- Added clinical units (programs/month, programs²/month²) to all MSE tables
  and figure axis labels
- Added MSE → MAE clinical bridge: √0.729 ≈ 0.85 programs/month, compared to
  inter-rater reliability bounds of ABA outcome tracking
- Corrected Landis–Koch κ interpretation: 0.589 is "moderate" (0.41–0.60),
  not "moderate-to-substantial"
- Added mastery criterion definition (≥80% correct over 3 consecutive sessions)
- Specified K skill domains: language, adaptive behavior, social, motor,
  self-help
- Added trials-to-criterion (TTC) to feature vector description
- Removed unsupported "6–8 weeks to 1–2 weeks" claim; replaced with
  Schreibman et al. (2015) citation and softened language
- Improved ABA vocabulary: "behavioral event logs" → "discrete trial data
  sheets, frequency records, and ABC logs"; "phase change data" →
  "mastery-based phase change criterion records"

### Added
- Kappa clinical bridge paragraph: "59 out of 100 protocol-ambiguous cases"
  with 1.83× chance-factor quantification

---

## [1.0.1] — 2025-01-01

### Fixed
- Bug in `pbfop_mse(eps=inf)`: broken `inf` key lookup in `penalty_map`
  returned 0.911 (same as eps=0.5) instead of 0.714 (no-privacy baseline).
  Fixed by early-return when `eps >= 100`

### Added
- Restored citations: `Abadi2016` in Phase 3; `Shokri2017`, `Nasr2019`,
  `Zhu2019` in threat model definition
- Added `Dwork2014` (missing from bib, cited in Definition 3)

### Changed
- Corrected BibTeX entry types: `Mironov2017` and `Yeom2018` changed from
  `@article` to `@inproceedings`; 8 arXiv preprints changed from
  `@inproceedings` to `@misc`
- Fixed `Huang2019` key/year mismatch (was `Huang2021`)

---

## [1.0.0] — 2025-01-01

### Added
- Initial release of PBF-OP simulation code
- 7 paper figures (system architecture, MSE grouped bar, κ radar chart,
  privacy–utility tradeoff, ablation waterfall, convergence curves,
  Wasserstein-1 heatmap)
- Full LaTeX source and BibTeX bibliography
- MIT License
