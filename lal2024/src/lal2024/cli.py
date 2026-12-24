from __future__ import annotations

import argparse
from pathlib import Path

from .config import load_config


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lal2024", description="Leakage-safe Lal et al. (2024) AD/FTD reproduction"
    )
    parser.add_argument("--config", default="config.yaml", help="YAML configuration path")
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("download", help="Download the 88 locked derivative .set files")
    download.add_argument("--workers", type=int, default=4)
    commands.add_parser("verify", help="SHA-256 verify all derivative files")
    extract = commands.add_parser("extract", help="Build feature caches for both overlaps")
    extract.add_argument(
        "--subject-limit-per-class",
        type=int,
        help="Smoke-test only: process the first N subjects from each class",
    )
    commands.add_parser("run", help="Run CV and held-out tests for all configurations")
    commands.add_parser("plot", help="Plot channel-importance topomaps from completed results")
    return parser


def main() -> None:
    args = _parser().parse_args()
    config = load_config(args.config)
    if args.command == "download":
        from .data import download_derivatives

        download_derivatives(
            config["dataset"]["root"], config["dataset"]["checksum_manifest"], args.workers
        )
    elif args.command == "verify":
        from .data import verify_derivatives

        problems = verify_derivatives(
            config["dataset"]["root"], config["dataset"]["checksum_manifest"]
        )
        for problem in problems:
            print(problem)
        if problems:
            raise SystemExit(f"{len(problems)} derivative files failed verification")
        print("OK: all 88 ds004504 v1.0.9 derivatives match SHA-256")
    elif args.command == "extract":
        from .features import build_feature_caches

        build_feature_caches(config, args.subject_limit_per_class)
    elif args.command == "run":
        from .evaluation import run_experiments

        run_experiments(config)
    elif args.command == "plot":
        from .plots import plot_channel_importance

        plot_channel_importance(config)


if __name__ == "__main__":
    main()

