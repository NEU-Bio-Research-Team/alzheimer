# Cai et al. (2026) — multidimensional EEG reproduction

This folder implements an auditable reproduction of *Multi-dimensional EEG
analysis reveals distinct neurophysiological patterns in Alzheimer's and
frontotemporal dementia*, with emphasis on subject-level AD/FTD classification.

## Paper targets

The main comparison is graph features + LASSO + Gaussian Naive Bayes: accuracy
`0.8136`, ROC-AUC `0.866`. Other machine-readable targets are in `config.yaml`.
Every locally generated result includes a `local - paper` difference when the
paper reports the corresponding value.

## Reproduction modes

- `audited`: scaler, SMOTE, candidate filtering, LASSO/PCA and classifier are fit
  only on the 58 outer-training subjects. This is the primary result.
- `paper_style`: the initial group-derived feature filter uses all subjects before
  LOOCV, matching the article's described ordering but leaking test information.
  It is reported separately and must not be called leakage-free.

FTD is the fixed positive class. Each of the 59 AD/FTD subjects receives exactly
one out-of-fold probability.

## Data

The article names OpenNeuro `ds004504` but no version. The local input is locked
to v1.0.9 (`10.18112/openneuro.ds004504.v1.0.9`) and uses the provider's cleaned
derivatives. All 88 SHA-256 hashes are stored in `manifests/`. The date in the
config is the verification date, not an invented original download date.

The paper says epochs are 2 seconds. The reproduction brief supplies totals
5,445/3,182/3,182, but those values do not occur in the article full text or
Supplementary Material 1 and are consistent with 5-second segmentation.
`audit` retains them as external targets and reports the discrepancy without
truncating observations.

## Implemented analysis

- Welch PSD: 2-second Hamming window, 50% overlap, FFT 1024, five paper bands;
- permutation entropy and global Omega effective rank;
- ordinary WPLI between all 19 electrodes;
- proportional thresholds 0.10–0.40, degree-preserving random graphs, normalized
  nodal clustering/efficiency and threshold AUC;
- mixed-design Group × Electrode ANOVA, Bonferroni post-hoc and 5,000-permutation
  spatial cluster tests;
- LOOCV with spectral, nonlinear, graph and combined feature groups; LASSO/PCA;
  GNB, RBF-SVM and XGBoost;
- traceable fold manifests, OOF probabilities, selection frequency, ROC and
  confusion figures, PCA dimensionality plots and locally generated feature
  topographies.

See `ASSUMPTIONS.md` before interpreting results. Supplementary Material 1 was
read and archived, but contains figures rather than missing method parameters.

## Install and run

```bash
cd cai2026
python -m venv .venv
.venv/bin/pip install -e .

.venv/bin/cai2026 --config config.yaml verify

# Fast end-to-end extraction check, isolated from the main cache.
.venv/bin/cai2026 --config config.yaml extract \
  --subject-limit-per-class 1 --smoke-surrogates 3

# Header-only full-cohort epoch count (no feature extraction).
.venv/bin/cai2026 --config config.yaml audit --scan-derivatives

# Absolute power is primary; relative power is an isolated sensitivity cache.
.venv/bin/cai2026 --config config.yaml extract --spectral-mode relative

# Full pipeline.
./run_all_verbose.sh

# Tests.
PYTHONPATH=src .venv/bin/pytest
```

Individual stages can be rerun with `extract`, `audit`, `statistics`, `ml`,
`plot-features`, `plot` and `interpret`. Paths are resolved relative to
`config.yaml`; source files need no edits.

## Outputs

- `cache/subject_features.npz`, `cache/subject_manifest.csv`;
- `results/mixed_anova.csv`, `electrode_posthoc.csv`,
  `cluster_permutation.csv`, `derivative_epoch_manifest.csv`,
  `epoch_count_audit.csv`;
- `results/{audited,paper_style}_oof_predictions.csv`;
- corresponding fold metrics, selected features and summary metrics;
- group topographies, ROC/confusion, LASSO-selection, PCA-component and
  exploratory full-data SHAP figures. SHAP is explicitly interpretive and is
  not used to estimate classification performance.

No standard deviation is manufactured for a single deterministic LOOCV run.
Repeated/sensitivity runs should be stored separately and summarized only after
they have actually been executed.

## Sources

- Article: https://doi.org/10.1186/s12984-026-01897-9
- PMC full text: https://pmc.ncbi.nlm.nih.gov/articles/PMC12947498/
- Dataset: https://openneuro.org/datasets/ds004504

