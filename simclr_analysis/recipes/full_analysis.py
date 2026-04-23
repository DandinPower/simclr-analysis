from __future__ import annotations

import argparse

from simclr_analysis.config import (
    DataConfig,
    LinearProbeConfig,
    RecipeConfig,
    ReportConfig,
    RuntimeConfig,
    SSLConfig,
    SupervisedConfig,
    TransferConfig,
)
from simclr_analysis.recipes.suite import probe_batch_size, run_full_suite


def build_parser() -> argparse.ArgumentParser:
    defaults = RecipeConfig()
    parser = argparse.ArgumentParser(description="Run the full SimCLR analysis suite.")
    parser.add_argument("--output-root", default="outputs/full_analysis")
    parser.add_argument("--data-dir", default=defaults.data.data_dir)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=defaults.runtime.seed)
    parser.add_argument("--num-workers", type=int, default=defaults.data.num_workers)
    parser.add_argument("--batch-size-grid", default="512,256,128,64,32")
    parser.add_argument("--ssl-epochs", type=int, default=defaults.ssl.epochs)
    parser.add_argument("--linear-probe-epochs", type=int, default=defaults.linear_probe.epochs)
    parser.add_argument("--supervised-epochs", type=int, default=defaults.supervised.epochs)
    parser.add_argument("--knn-every", type=int, default=defaults.ssl.knn_every)
    parser.add_argument(
        "--download",
        action=argparse.BooleanOptionalAction,
        default=defaults.data.download,
    )
    parser.add_argument("--force-rerun", action="store_true")
    parser.add_argument("--probe-batch-size", type=int)
    return parser


def parse_batch_size_grid(raw_value: str) -> list[int]:
    return [int(chunk.strip()) for chunk in raw_value.split(",") if chunk.strip()]


def build_base_config(args: argparse.Namespace) -> RecipeConfig:
    batch_grid = parse_batch_size_grid(args.batch_size_grid)
    baseline_batch = batch_grid[0]
    return RecipeConfig(
        data=DataConfig(
            dataset_name="cifar10",
            data_dir=args.data_dir,
            batch_size=baseline_batch,
            num_workers=args.num_workers,
            download=args.download,
        ),
        ssl=SSLConfig(
            epochs=args.ssl_epochs,
            knn_every=args.knn_every,
        ),
        linear_probe=LinearProbeConfig(
            epochs=args.linear_probe_epochs,
            representation_source="encoder",
        ),
        supervised=SupervisedConfig(
            epochs=args.supervised_epochs,
        ),
        transfer=TransferConfig(
            dataset_name="stl10",
            data_dir=args.data_dir,
            batch_size=baseline_batch,
            num_workers=args.num_workers,
            download=args.download,
        ),
        report=ReportConfig(),
        runtime=RuntimeConfig(
            output_dir=args.output_root,
            device=args.device,
            seed=args.seed,
        ),
    )


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.probe_batch_size is not None:
        supported = probe_batch_size(args.probe_batch_size, args.device)
        raise SystemExit(0 if supported else 1)

    batch_size_grid = parse_batch_size_grid(args.batch_size_grid)
    base_config = build_base_config(args)
    run_full_suite(
        base_config,
        output_root=args.output_root,
        batch_size_grid=batch_size_grid,
        force_rerun=args.force_rerun,
    )


if __name__ == "__main__":
    main()
