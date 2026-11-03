# alzheimer
This project focuses on developing a robust EEG preprocessing pipeline for DL-based classification of AD and FTD using the ds004505 dataset. The primary objective is to construct a preprocessing framework that preserves neural information while minimizing physiological artifacts, recording noise, and potential data leakage.

## Parkinson external-task pilot

The ds007526 resting-state pilot is configured in
[`config/phase5_parkinson.yaml`](config/phase5_parkinson.yaml). It uses
subject-level splits and fold-local feature references/scaling. The dataset
audit and preprocessing decisions are documented in
[`reports/05_parkinson_dataset_audit.md`](reports/05_parkinson_dataset_audit.md).

Run the balanced preprocessing check before the benchmark:

```bash
python scripts/run_phase5_parkinson.py --smoke
python scripts/run_phase5_parkinson.py --prepare-only
python scripts/run_phase5_parkinson.py --reuse-features
```

The benchmark performs nested development CV, then evaluates the fixed holdout
once. Use `--reuse-features` after `--prepare-only` to avoid preprocessing the
raw recordings a second time. SVM probabilities use fold-local
`CalibratedClassifierCV` calibration. If training and holdout outputs exist but
figure generation needs to be repeated, `--finalize-only` regenerates the
confusion figure and run metadata without retraining.

The generated benchmark report is
[`reports/05_parkinson_benchmark.md`](reports/05_parkinson_benchmark.md).
Raw OpenNeuro data are stored under the ignored `data/` directory and are not
included in Git.

## Parkinson threshold and calibration analysis

Phase 6 evaluates inner-fold threshold selection and calibration using only the
development subjects; it does not load or tune against the previously exposed
holdout:

```bash
python scripts/run_phase6_threshold_calibration.py
```

See [`reports/06_threshold_calibration_analysis.md`](reports/06_threshold_calibration_analysis.md)
and the generated `results/06_*` and `figures/06_*` artifacts.

## E0.6 decision-head ablation

The unified classifier comparison uses frozen subject-level PSD, AIRM, and
Log-Euclidean features on ds004504 and ds007526:

```bash
python scripts/run_e0_6_decision_head.py
```

See [`reports/E0_6_decision_head_ablation.md`](reports/E0_6_decision_head_ablation.md)
and the generated `results/E0_6_*` and
[`figures/E0_6_classification_comparison.png`](figures/E0_6_classification_comparison.png).

## E2 epoch-aggregation ablation

The E2 pipeline preprocesses both tasks with a shared 250 Hz sampling rate,
1-40 Hz broadband filter, four common frequency bands, non-overlapping
five-second epochs, Ledoit-Wolf per-epoch covariances, and an explicitly
harmonized 18-channel montage. It compares early covariance pooling,
epoch-wise geometric feature means, mean-plus-standard-deviation features,
and subject-balanced epoch-level prediction. Geometry references, scaling,
calibration, and binary thresholds are fitted inside nested subject-level CV.
The existing Parkinson holdout is excluded.

```bash
python scripts/run_e2_epoch_aggregation.py --prepare-only
python scripts/run_e2_epoch_aggregation.py --reuse-cache
```

The frozen preprocessing and evaluation settings are in
[`config/e2_epoch_aggregation.yaml`](config/e2_epoch_aggregation.yaml).
Results and the scientific decision are documented in
[`reports/E2_epoch_aggregation.md`](reports/E2_epoch_aggregation.md).
