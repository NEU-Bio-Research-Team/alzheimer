from __future__ import annotations

import argparse
from pathlib import Path

from .config import load_config


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="cai2026", description="Cai et al. 2026 EEG reproduction")
    root.add_argument("--config", default="config.yaml")
    commands = root.add_subparsers(dest="command", required=True)
    commands.add_parser("verify", help="Verify dataset and supplementary checksums")
    extract = commands.add_parser("extract", help="Extract subject-level multidimensional features")
    extract.add_argument("--subject-limit-per-class", type=int)
    extract.add_argument("--smoke-surrogates", type=int, help="Use only for a smoke cache")
    extract.add_argument("--spectral-mode", choices=("absolute", "relative"))
    audit = commands.add_parser("audit", help="Compare epoch counts with the reported values")
    audit.add_argument("--manifest", help="Optional smoke subject_manifest.csv")
    audit.add_argument("--scan-derivatives", action="store_true", help="Count all subjects from derivative headers")
    commands.add_parser("statistics", help="Run mixed ANOVA, post-hoc and cluster permutation")
    ml = commands.add_parser("ml", help="Run subject-level AD/FTD LOOCV")
    ml.add_argument("--protocol", choices=("audited", "paper_style"), default="audited")
    plot = commands.add_parser("plot", help="Create ROC/confusion and selection figures")
    plot.add_argument("--protocol", choices=("audited", "paper_style"), default="audited")
    commands.add_parser("plot-features", help="Create local AD/FTD/HC feature topographies")
    interpret = commands.add_parser("interpret", help="Exploratory full-data SHAP (not performance)")
    interpret.add_argument("--feature-group", choices=("spectral", "nonlinear", "graph", "combined"), default="combined")
    interpret.add_argument("--strategy", choices=("lasso", "pca"), default="lasso")
    interpret.add_argument("--classifier", choices=("gnb", "svm_rbf", "xgboost"), default="gnb")
    return root


def main() -> None:
    args = parser().parse_args()
    config = load_config(args.config)
    if args.command == "verify":
        from .data import sha256_file, verify_dataset

        problems = verify_dataset(config)
        supplement = Path(config["paths"]["references_dir"]) / "Supplementary_Material_1.docx"
        if not supplement.is_file():
            problems.append(f"MISSING {supplement}")
        elif sha256_file(supplement) != config["paper"]["supplementary_sha256"]:
            problems.append("SUPPLEMENT_CHECKSUM_MISMATCH")
        for problem in problems:
            print(problem)
        if problems:
            raise SystemExit(f"{len(problems)} verification problems")
        print("OK: 88 derivatives and Supplementary Material 1 match their SHA-256 locks")
    elif args.command == "extract":
        from .features import build_feature_cache

        build_feature_cache(
            config,
            subject_limit_per_class=args.subject_limit_per_class,
            smoke_surrogates=args.smoke_surrogates,
            spectral_mode=args.spectral_mode,
        )
    elif args.command == "audit":
        import pandas as pd

        if args.scan_derivatives:
            from .data import scan_derivative_epochs

            frame = scan_derivative_epochs(config)
            results = Path(config["paths"]["results_dir"])
            results.mkdir(parents=True, exist_ok=True)
            frame.to_csv(results / "derivative_epoch_manifest.csv", index=False)
        else:
            manifest = Path(args.manifest) if args.manifest else Path(config["paths"]["cache_dir"]) / "subject_manifest.csv"
            frame = pd.read_csv(manifest)
        targets = config["audit_targets"]["supplied_epoch_counts"]
        actual = frame.groupby("group").n_epochs.sum()
        output = pd.DataFrame(
            [
                {
                    "group": group,
                    "actual_2s_epochs": int(actual.get(group, 0)),
                    "brief_supplied_count": int(targets[group]),
                    "difference": int(actual.get(group, 0) - targets[group]),
                    "note": "Counts are not forced; these brief-supplied values are absent from Cai full text and incompatible with 2s epoching",
                }
                for group in ("A", "F", "C")
            ]
        )
        results = Path(config["paths"]["results_dir"])
        results.mkdir(parents=True, exist_ok=True)
        output.to_csv(results / "epoch_count_audit.csv", index=False)
        print(output.to_string(index=False))
    elif args.command == "statistics":
        from .statistics import run_statistics

        frames = run_statistics(config)
        print(f"wrote statistics: {[len(frame) for frame in frames]}")
    elif args.command == "ml":
        from .ml import run_ml

        metrics, _ = run_ml(config, args.protocol)
        print(metrics.to_string(index=False))
    elif args.command == "plot":
        from .plots import plot_ml_results

        for output in plot_ml_results(config, args.protocol):
            print(output)
    elif args.command == "plot-features":
        from .plots import plot_feature_topographies

        for output in plot_feature_topographies(config):
            print(output)
    elif args.command == "interpret":
        from .interpret import run_shap

        for output in run_shap(config, args.feature_group, args.strategy, args.classifier):
            print(output)


if __name__ == "__main__":
    main()

