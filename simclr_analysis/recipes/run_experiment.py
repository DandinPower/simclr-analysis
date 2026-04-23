from __future__ import annotations

import argparse

from simclr_analysis.recipes.full_analysis import build_base_config, parse_batch_size_grid
from simclr_analysis.recipes.suite import build_manifest, run_experiment


def build_parser() -> argparse.ArgumentParser:
    from simclr_analysis.recipes.full_analysis import build_parser as build_full_parser

    parser = build_full_parser()
    parser.description = "Run one named experiment from the SimCLR analysis suite."
    parser.add_argument("--experiment", required=True)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    batch_size_grid = parse_batch_size_grid(args.batch_size_grid)
    base_config = build_base_config(args)
    manifest = build_manifest(
        base_config,
        output_root=args.output_root,
        batch_size_grid=batch_size_grid,
    )
    run_experiment(args.experiment, manifest, force_rerun=args.force_rerun)


if __name__ == "__main__":
    main()
