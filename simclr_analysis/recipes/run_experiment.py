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
from simclr_analysis.recipes.suite import build_manifest, manifest_order, probe_batch_size, run_experiment


def parse_batch_size_grid(raw_value: str) -> list[int]:
    batch_sizes = []
    for chunk in raw_value.split(","):
        value = chunk.strip()
        if not value:
            continue
        try:
            batch_size = int(value)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"invalid batch size: {value}") from exc
        if batch_size <= 0:
            raise argparse.ArgumentTypeError("batch sizes must be positive integers")
        batch_sizes.append(batch_size)
    if not batch_sizes:
        raise argparse.ArgumentTypeError("batch-size grid must contain at least one value")
    return batch_sizes


def build_base_config(args: argparse.Namespace, batch_size_grid: list[int]) -> RecipeConfig:
    baseline_batch_size = batch_size_grid[0]
    return RecipeConfig(
        data=DataConfig(
            dataset_name="cifar10",
            data_dir=args.data_dir,
            batch_size=baseline_batch_size,
            num_workers=args.num_workers,
            download=args.download,
        ),
        ssl=SSLConfig(
            epochs=args.ssl_epochs,
            learning_rate=args.ssl_learning_rate,
            weight_decay=args.weight_decay,
            temperature=args.temperature,
            knn_k=args.knn_k,
            knn_every=args.knn_every,
        ),
        linear_probe=LinearProbeConfig(
            epochs=args.linear_probe_epochs,
            learning_rate=args.linear_probe_learning_rate,
            weight_decay=args.weight_decay,
            batch_size=args.linear_probe_batch_size,
            representation_source=args.representation_source,
        ),
        supervised=SupervisedConfig(
            epochs=args.supervised_epochs,
            learning_rate=args.ssl_learning_rate,
            weight_decay=args.weight_decay,
        ),
        transfer=TransferConfig(
            dataset_name=args.transfer_dataset,
            data_dir=args.data_dir,
            batch_size=baseline_batch_size,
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


def build_parser() -> argparse.ArgumentParser:
    defaults = RecipeConfig()
    parser = argparse.ArgumentParser(description="Run one named experiment from the SimCLR analysis suite.")
    parser.add_argument("--experiment", help="Experiment name to run, for example: ssl_baseline")
    parser.add_argument("--list-experiments", action="store_true", help="List available experiments and exit.")
    parser.add_argument("--output-root", default="outputs/full_analysis")
    parser.add_argument("--data-dir", default=defaults.data.data_dir)
    parser.add_argument("--transfer-dataset", default=defaults.transfer.dataset_name)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=defaults.runtime.seed)
    parser.add_argument("--num-workers", type=int, default=defaults.data.num_workers)
    parser.add_argument("--batch-size-grid", default="512,256,128,64,32")
    parser.add_argument("--ssl-epochs", type=int, default=defaults.ssl.epochs)
    parser.add_argument("--linear-probe-epochs", type=int, default=defaults.linear_probe.epochs)
    parser.add_argument("--linear-probe-batch-size", type=int, default=defaults.linear_probe.batch_size)
    parser.add_argument("--supervised-epochs", type=int, default=defaults.supervised.epochs)
    parser.add_argument("--ssl-learning-rate", type=float, default=defaults.ssl.learning_rate)
    parser.add_argument("--linear-probe-learning-rate", type=float, default=defaults.linear_probe.learning_rate)
    parser.add_argument("--weight-decay", type=float, default=defaults.ssl.weight_decay)
    parser.add_argument("--temperature", type=float, default=defaults.ssl.temperature)
    parser.add_argument("--knn-k", type=int, default=defaults.ssl.knn_k)
    parser.add_argument("--knn-every", type=int, default=defaults.ssl.knn_every)
    parser.add_argument(
        "--representation-source",
        choices=("encoder", "projector"),
        default=defaults.linear_probe.representation_source,
    )
    parser.add_argument(
        "--download",
        action=argparse.BooleanOptionalAction,
        default=defaults.data.download,
    )
    parser.add_argument("--force-rerun", action="store_true")
    parser.add_argument("--probe-batch-size", type=int)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.probe_batch_size is not None:
        supported = probe_batch_size(args.probe_batch_size, args.device)
        raise SystemExit(0 if supported else 1)

    try:
        batch_size_grid = parse_batch_size_grid(args.batch_size_grid)
    except argparse.ArgumentTypeError as exc:
        parser.error(str(exc))
    base_config = build_base_config(args, batch_size_grid)
    manifest = build_manifest(
        base_config,
        output_root=args.output_root,
        batch_size_grid=batch_size_grid,
    )

    if args.list_experiments:
        for experiment_name in manifest_order(manifest):
            print(experiment_name)
        raise SystemExit(0)

    if args.experiment is None:
        parser.error("--experiment is required unless --list-experiments or --probe-batch-size is used")

    run_experiment(args.experiment, manifest, force_rerun=args.force_rerun)


if __name__ == "__main__":
    main()
