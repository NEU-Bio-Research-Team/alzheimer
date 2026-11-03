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

## Reproducing the subject manifests and caches

`data/` and `results/` are not tracked, except for the two subject split
manifests. The Phase 5, E2, and compact-CNN runs need the raw EEG plus the
feature, epoch-covariance, and EEG-window archives. All of them are pinned in
[`manifests/cache_lock.json`](manifests/cache_lock.json): 990 raw files
(5.1 GB of ds004504 v1.0.9 `eyesclosed` and ds007526 v1.0.2 `rest` recordings)
and 20 derived artifacts (about 3.3 GB).

```bash
python scripts/reproduce_caches.py fetch    # download raw files from OpenNeuro, hash-checked
python scripts/reproduce_caches.py build    # rebuild missing/mismatching caches; --force for all
python scripts/reproduce_caches.py verify   # --raw also re-hashes every raw file
```

The experiments can then run with `--reuse-cache` or `--reuse-features`. If
the caches are obtained by other means, `fetch --metadata-only` downloads only
the participant and dataset description files the runners still read.

`fetch` uses OpenNeuro's public S3 bucket, which serves the latest snapshot.
If a file no longer matches the lock, get the locked tag with DataLad instead,
e.g. `datalad install -s https://github.com/OpenNeuroDatasets/ds004504.git
data/01_raw/ds004504`, `git -C data/01_raw/ds004504 checkout 1.0.9`, and
`datalad get` on the subject folders.

Archives are locked per array. `[ ok ]` means bit-identical, and `[~ok ]` means
equal within 1e-6 relative tolerance (block sums), which is the expected
outcome on a different NumPy/SciPy/BLAS build. The caches were built with the
package versions recorded under `environment` in the lock, which are newer than
the pins in `requirements.txt`. After an intentional preprocessing change,
rebuild with `build --force` and run `python scripts/reproduce_caches.py lock`.
Results and the scientific decision are documented in
[`reports/E2_epoch_aggregation.md`](reports/E2_epoch_aggregation.md).
