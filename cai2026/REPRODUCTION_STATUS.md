d

# Reproduction status

## Existing repository audit

- `configs/reproduction_gap/cai_2026.yaml` was a gap inventory, not an executable
  reproduction.
- Existing Phase 1 graph features use regional debiased-squared WPLI over four
  bands. Cai et al. use ordinary WPLI, five bands, 19 electrodes, threshold AUC
  and surrogate normalization; the old cache is therefore not reused as Cai
  features.
- Existing ds004504 derivatives are available for all 88 subjects.

## Implemented in this folder

- version/checksum-locked data loader and subject/epoch audit;
- spectral, permutation entropy, global Omega complexity and WPLI graph features;
- normalized nodal clustering/efficiency across seven thresholds;
- mixed-design ANOVA decomposition, Bonferroni post-hoc and cluster permutation;
- subject-level AD/FTD LOOCV for four feature groups, LASSO/PCA and three models;
- separate `paper_style` and leakage-free `audited` outputs;
- fold manifests, OOF probabilities, selected features and plotting commands.
- group feature topographies plus ROC, confusion, LASSO-frequency and PCA plots;
- exploratory full-data SHAP explicitly separated from performance estimation.

## Verification completed

- all 88 derivative SHA-256 entries and the archived supplement checksum pass;
- a real-data smoke extraction (one AD, one FTD and one HC) completed with finite
  spectral, PE, Omega, clustering and efficiency outputs;
- a header-only scan of all derivatives produced 14,550 AD, 8,285 FTD and
  12,041 HC non-overlapping 2-second epochs; the brief-supplied comparison
  totals are absent from the paper and are not forced;
- the absolute- and relative-power smoke caches produced 299 AD, 274 FTD and
  388 HC epochs for their selected subjects;
- all 11 unit/compatibility tests pass and cover the feature definitions, graph degree
  preservation, mixed ANOVA, LOOCV isolation, Delaunay adjacency, LASSO/PCA and
  all three classifiers.

## Full run completed (2026-11-14)

The full feature, statistics, ML, plot and exploratory SHAP pipeline completed in
tmux session `cai2026`. Each protocol contains 24 model combinations x 59 unique
OOF subjects (1,416 prediction rows). The final analysis fingerprint is
`2f53f3dc906a754c09caf176c141da45af85a5c205f3303edf663560bfea140a`.

For graph + true L1 LASSO + GNB:

- leakage-free `audited`: accuracy 0.711864, AUC 0.653382, F1(FTD) 0.604651,
  confusion matrix `[[29, 7], [10, 13]]`;
- `paper_style`: accuracy 0.694915, AUC 0.692029, F1(FTD) 0.550000,
  confusion matrix `[[30, 6], [12, 11]]`;
- paper target: accuracy 0.8136, AUC 0.866.

An initial run exposed two compatibility/correctness defects: Matplotlib 3.8
requires `labels` for boxplots, and scikit-learn 1.4.2 ignored `l1_ratio=1` while
using the default L2 penalty. The final run explicitly configures `penalty=l1`,
`solver=saga`; all invalid intermediate ML CSVs and figures were overwritten.

## Known blockers to paper-exact reproduction

PE parameters, electrode-wise Omega definition, ASR/ICA/ICLabel settings, graph
threshold semantics, surrogate settings, LASSO/PCA and classifier parameters are
not reported in either the main article or Supplementary Material 1. Full
paper-exact reproduction must not be claimed.

## Verification commands

```bash
PYTHONPATH=src pytest
PYTHONPATH=src python -m cai2026.cli --config config.yaml verify
PYTHONPATH=src python -m cai2026.cli --config config.yaml extract --subject-limit-per-class 1
PYTHONPATH=src python -m cai2026.cli --config config.yaml audit --scan-derivatives
```
