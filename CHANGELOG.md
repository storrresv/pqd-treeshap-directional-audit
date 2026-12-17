# Changelog

All notable changes to this reproducibility repository are documented in this file.

Note on versioning: **Repository Release `v1.0.0`** archives the final **Frozen Experimental Protocol `v2.0.0`** (`protocol_config.json`, canonical JSON SHA-256 prefix `51ab5436904ebe9c`; raw file SHA-256 prefix `ecb0954797aa9c49`).

## [v1.0.0] - 2026-12-17

### Added
- Complete deterministic Python pipeline (`01_generate_dataset.py`, `02_train_evaluate.py`, `03_treeshap_directional_audit.py`, `03b_audit_addendum.py`, `04_make_figures_tables.py`) implementing frozen experimental protocol `v2.0.0`.
- Frozen CSV/JSON outputs in `results/`, publication-grade vector figures in `figures/` (`fig1.pdf`--`fig3.pdf`, 1:1 `sn-jnl` layout with Okabe--Ito colourblind-safe palette, corresponding to Figs. 2--4 in the manuscript), LaTeX table fragments and auto-generated macros in `tables_latex/numbers.tex`.
- Pinned nine-package core lockfile (`requirements.txt`), full environment snapshot (`requirements_freeze.txt`), SHA-256 integrity manifest (`SHA256SUMS.txt`), and Zenodo/GitHub citation metadata (`.zenodo.json`, `CITATION.cff`).

### Protocol Notes (`v1` exploratory runs -> frozen `v2.0.0`)
- Locked primary directional audit contrast family (`m = 28`: `Transient`, `Sag`, `Swell`, `Harmonics_Reg` across 40--10 dB AWGN) separately from the post-pilot secondary harmonic contrast (`Harmonics_Exp`, `m = 7`).
- Added `mixed_snr_matched_n` (N = 2,160) cyclic SNR control regime to separate noise diversity from the sevenfold training-size expansion of `mixed_snr`.
- Added `03b_audit_addendum.py` covering the closed list of post-hoc/exploratory analyses outside the primary Holm family: Plane-2 margin-sensitive permutation losses, cross-learner RF vs. XGBoost contrasts, SNR* threshold sweeps, Sag 10 dB HF3 sign-inversion test, and the 40 dB diagnostic error profile.
- Documented fixed `pandas` integer seed (`42`) for the shared 100-waveform interventional TreeSHAP background (`N_bg = 100` per SNR slice), while all other stochastic draws derive from NumPy `SeedSequence(11592026)`.
