from __future__ import annotations

import argparse
from pathlib import Path

from .config import load_config


def _csv(value: str | None) -> list[str] | None:
    return None if value is None else [item.strip() for item in value.split(",") if item.strip()]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mlinaric2026",
        description="Mlinaric et al. (2026) functional-connectivity reproduction for AD versus FTD",
    )
    parser.add_argument("--config", default="config.yaml", help="YAML configuration path")
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("download", help="Download the 88 checksum-locked derivatives")
    download.add_argument("--workers", type=int, default=4)
    commands.add_parser("verify", help="Verify all 88 derivative SHA-256 values")
    extract = commands.add_parser("extract", help="Create per-subject connectivity caches")
    extract.add_argument("--subject-limit-per-class", type=int)
    extract.add_argument("--bands", help="Comma-separated subset, e.g. delta,alpha")
    extract.add_argument("--metrics", help="Comma-separated subset")
    extract.add_argument(
        "--disable-autoreject",
        action="store_true",
        help="Sensitivity/smoke run only; deviates from the article",
    )
    audit = commands.add_parser("audit", help="Compare retained epoch counts with the article")
    audit.add_argument("--cache-dir", help="Optional smoke-cache directory")
    base = commands.add_parser("base", help="Run subject-level LOSOCV for base FgMDM models")
    base.add_argument("--bands", help="Comma-separated subset")
    base.add_argument("--metrics", help="Comma-separated subset")
    base.add_argument("--distances", help="Comma-separated subset of riemann,logeuclid,euclid")
    commands.add_parser("stack", help="Run nested subject-safe AD/FTD stacked ensemble")
    return parser


def main() -> None:
    args = _parser().parse_args()
    config = load_config(args.config)
    if args.command == "download":
        from .data import download_derivatives

        download_derivatives(config, args.workers)
    elif args.command == "verify":
        from .data import verify_derivatives

        problems = verify_derivatives(config)
        for problem in problems:
            print(problem)
        if problems:
            raise SystemExit(f"{len(problems)} derivative files failed verification")
        print("OK: all 88 v1.0.5 derivative SHA-256 values match")
    elif args.command == "extract":
        from .cache import build_feature_cache

        if args.disable_autoreject:
            config["autoreject"]["enabled"] = False
        build_feature_cache(
            config,
            subject_limit_per_class=args.subject_limit_per_class,
            bands=_csv(args.bands),
            metrics=_csv(args.metrics),
        )
    elif args.command == "audit":
        from .cache import audit_epoch_counts

        frame = audit_epoch_counts(config, Path(args.cache_dir).resolve() if args.cache_dir else None)
        print(frame.to_string(index=False))
    elif args.command == "base":
        from .evaluation import run_base_models

        summary, _ = run_base_models(
            config, bands=_csv(args.bands), metrics=_csv(args.metrics), distances=_csv(args.distances)
        )
        print(summary.sort_values("roc_auc", ascending=False).to_string(index=False))
    elif args.command == "stack":
        from .evaluation import run_stacking

        metrics, _ = run_stacking(config)
        print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()

