# AD / FTD / HC EEG Research

Reproducible subject-level EEG classification on two OpenNeuro cohorts.

- `ds004504` contains 36 participants with AD, 23 with FTD and 29 healthy
  controls. Labels are `AD=0`, `FTD=1` and `HC=2`.
- `ds004584` provides the locked Parkinson case–control cohort of 116
  participants used in the feature-extraction analyses.

## Current status

### P1.1 — Audit & Reproducibility: complete

- Audited all 88 subjects, labels, participant metadata, and raw EEG sidecars.
- Verified the complete raw dataset against its locked SHA-256 manifest: 267/267 files passed.
- Documented acquisition/preprocessing provenance and limitations.
- Restored the historical split and exactly reproduced:
  - spectral baseline: BA `0.4793944738`;
  - spectral + connectivity baseline: BA `0.4145796590`.
- Confirmed that the historical `0.415` result was not an SPD fusion result; the optional SPD branch was gated off.
- Materialized fixed repeated subject-disjoint outer splits and inner CV.
- Exported subject-level predictions, fold metrics, confusion matrices, and per-class recall.
- Rebuilt spectral and connectivity caches from raw EEG and matched the archived caches numerically.

Run:

```bash
python scripts/run_phase1_p1_1.py --config config/phase1_p1_1.yaml
```

### P1.2 — Spectral Improvement: complete

- Added regional delta/theta/alpha/beta power for frontal, temporal, central,
  parietal, and occipital regions.
- Added regional theta/alpha ratio, frontal/posterior contrasts, and peak-alpha-frequency features.
- Compared absolute, relative, and log-relative power with Logistic Regression,
  Linear SVM, and RBF-SVM under the fixed nested CV protocol.
- Best observed configuration was relative E1 + RBF-SVM:
  BA `0.4989`, macro-F1 `0.4848`, FTD recall `0.2917`.
- The paired E1 improvement was not stable; it reduced FTD recall, so E1 is not locked as the proposed branch.

Run:

```bash
python scripts/run_phase1_p1_2.py --config config/phase1_p1_2.yaml
```

### P1.3 — Graph Connectivity: complete; branch dropped

- Implemented band-wise debiased squared-wPLI regional graphs with explicit handling
  of invalid and negative finite-sample estimates.
- Added weighted global efficiency, weighted clustering, and regional node strength.
- Split-half graph-feature reliability passed: median Spearman `0.6812`,
  `96.59%` of subject correlations positive.
- Under identical subject splits:
  - Spectral-only BA: `0.4871`;
  - Graph-only BA: `0.4043`;
  - Spectral+Graph BA: `0.4184`.
- Fusion decreased BA by `0.0687` versus Spectral-only; the graph branch is therefore dropped.

Run:

```bash
python scripts/run_phase1_p1_3.py --config config/phase1_p1_3.yaml
```

### P1.4 — Riemannian & Hierarchical: complete

- Compared 760D full covariance with 212D regional Ledoit–Wolf covariance in
  train-only affine-invariant tangent spaces.
- Compared Tangent-SVM with FgMDM on the same full and regional covariance blocks.
- Evaluated a soft hierarchy (`HC vs Disease` then `AD vs FTD`) and exported
  subject-level AD/FTD/HC probabilities and error-propagation diagnostics.
- Full Tangent-SVM was the strongest single branch: BA `0.5455`, macro-F1 `0.5004`.
- Full FgMDM reduced BA to `0.5238` but improved FTD recall from `0.1012` to `0.3651`.
- Inner-CV-selected late fusion reached BA `0.5414`, macro-F1 `0.5033`, and FTD recall `0.2163`.
- Regional covariance and the hierarchical classifier did not improve BA; they are not retained.

Run in the `phase1` tmux session:

```bash
tmux attach -t phase1
PYTHONPATH=. python scripts/run_phase1_p1_4.py --reuse-covariances
```

### Feature extraction and related-method benchmarks

| Phase | Scope | Report | Results |
|---|---|---|---|
| FE-P0 | Baseline representations, estimators, quantity and reproduction audit | [Report](reports/fe_p0/tong_hop.md) | [Manifest](results/fe_p0/manifest.json) |
| FE-P1 | Regularization grid, spectral sensitivity and LOSO diagnostics | [Report](reports/fe_p1/tong_hop.md) | [Manifest](results/fe_p1/manifest.json) |
| FE-P2 | Inner selection metric and preprocessing harmonization | [Report](reports/fe_p2/tong_hop.md) | [Manifest](results/fe_p2/manifest.json) |
| P2.5 | Common-split AD/FTD benchmark | [Report](reports/p2_5/tong_hop.md) | [Manifest](results/p2_5/manifest.json) |
| FE-P3 | Nested shrinkage, three-class nested FE and reference-coordinate diagnostics | [Report](reports/fe_p3/tong_hop.md) | [Manifest](results/fe_p3/manifest.json) |

See the [FE claim ledger](reports/fe_p3/so_claim.md) for paired estimates and
their inferential scope. The [FE-P3 environment lock](reports/fe_p3/requirements-resolved.lock)
records Python dependencies used for the final FE analyses.

## Reproducibility assets

- Configurations: `config/phase1_p1_*.yaml`
- Fixed manifests: `manifests/`
- Executable pipelines: `scripts/run_phase1_p1_*.py`
- Feature implementations: `src/phase1_*.py`
- Unit and leakage tests: `tests/`
- Generated reports: `reports/`
- Generated fold metrics and predictions: `results/`

Fetch or verify the 267 raw files locked for ds004504. The Parkinson evaluations
use separate locked subject folds and inputs.

```bash
python scripts/reproduce_caches.py fetch --dataset ds004504
python scripts/reproduce_caches.py verify
```

Legacy E0.6/E2, compact-CNN, Parkinson Phase 5/6, and prototype experiment
implementations were removed after P1.4 because they are not part of the
current comparison protocol.

Generated reports, model outputs, plots, and caches are intentionally ignored by Git.
Raw EEG data are never committed.
