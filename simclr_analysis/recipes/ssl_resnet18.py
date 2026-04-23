from __future__ import annotations

import argparse

from simclr_analysis.config import (
    AugmentationConfig,
    DataConfig,
    LinearProbeConfig,
    RecipeConfig,
    RuntimeConfig,
    SSLConfig,
)
from simclr_analysis.data import build_cifar10_dataloaders
from simclr_analysis.evaluation import train_linear_probe
from simclr_analysis.models import CIFARResNet18Encoder, SimCLRModel
from simclr_analysis.trainers import train_ssl
from simclr_analysis.utils import ensure_directory, resolve_device, write_csv, write_json
from simclr_analysis.utils.repro import set_seed


def build_parser() -> argparse.ArgumentParser:
    defaults = RecipeConfig()
    parser = argparse.ArgumentParser(
        description="Train the SimCLR SSL baseline with a ResNet-18 encoder on CIFAR-10.",
    )
    parser.add_argument("--data-dir", default=defaults.data.data_dir)
    parser.add_argument("--output-dir", default=defaults.runtime.output_dir)
    parser.add_argument("--device", default=defaults.runtime.device)
    parser.add_argument("--seed", type=int, default=defaults.runtime.seed)
    parser.add_argument("--batch-size", type=int, default=defaults.data.batch_size)
    parser.add_argument("--num-workers", type=int, default=defaults.data.num_workers)
    parser.add_argument("--epochs", type=int, default=defaults.ssl.epochs)
    parser.add_argument("--linear-probe-epochs", type=int, default=defaults.linear_probe.epochs)
    parser.add_argument("--learning-rate", type=float, default=defaults.ssl.learning_rate)
    parser.add_argument(
        "--linear-probe-learning-rate",
        type=float,
        default=defaults.linear_probe.learning_rate,
    )
    parser.add_argument("--weight-decay", type=float, default=defaults.ssl.weight_decay)
    parser.add_argument(
        "--linear-probe-weight-decay",
        type=float,
        default=defaults.linear_probe.weight_decay,
    )
    parser.add_argument("--temperature", type=float, default=defaults.ssl.temperature)
    parser.add_argument("--projection-dim", type=int, default=defaults.ssl.projection_dim)
    parser.add_argument(
        "--projector-hidden-dim",
        type=int,
        default=defaults.ssl.projector_hidden_dim,
    )
    parser.add_argument("--knn-k", type=int, default=defaults.ssl.knn_k)
    parser.add_argument("--knn-every", type=int, default=defaults.ssl.knn_every)
    parser.add_argument(
        "--crop-min-scale",
        type=float,
        default=defaults.data.augmentation.crop_min_scale,
    )
    parser.add_argument(
        "--download",
        action=argparse.BooleanOptionalAction,
        default=defaults.data.download,
    )
    parser.add_argument("--skip-linear-probe", action="store_true")
    return parser


def recipe_config_from_args(args: argparse.Namespace) -> RecipeConfig:
    return RecipeConfig(
        data=DataConfig(
            dataset_name="cifar10",
            data_dir=args.data_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            download=args.download,
            augmentation=AugmentationConfig(crop_min_scale=args.crop_min_scale),
        ),
        ssl=SSLConfig(
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            temperature=args.temperature,
            projector_hidden_dim=args.projector_hidden_dim,
            projection_dim=args.projection_dim,
            knn_k=args.knn_k,
            knn_every=args.knn_every,
        ),
        linear_probe=LinearProbeConfig(
            epochs=args.linear_probe_epochs,
            learning_rate=args.linear_probe_learning_rate,
            weight_decay=args.linear_probe_weight_decay,
            representation_source="encoder",
        ),
        runtime=RuntimeConfig(
            output_dir=args.output_dir,
            device=args.device,
            seed=args.seed,
        ),
    )


def main() -> None:
    args = build_parser().parse_args()
    config = recipe_config_from_args(args)

    set_seed(config.runtime.seed)
    device = resolve_device(config.runtime.device)
    output_dir = ensure_directory(config.runtime.output_dir)
    checkpoints_dir = ensure_directory(output_dir / "checkpoints")
    ssl_metrics_path = output_dir / "ssl_metrics.csv"
    ssl_batch_losses_path = output_dir / "ssl_batch_losses.csv"
    ssl_knn_metrics_path = output_dir / "ssl_knn_metrics.csv"
    config.save(output_dir / "config.json")

    for metrics_path in (ssl_metrics_path, ssl_batch_losses_path, ssl_knn_metrics_path):
        if metrics_path.exists():
            metrics_path.unlink()

    dataloaders = build_cifar10_dataloaders(
        config.data,
        seed=config.runtime.seed,
        device_type=device.type,
    )
    model = SimCLRModel(
        encoder=CIFARResNet18Encoder(),
        hidden_dim=config.ssl.projector_hidden_dim,
        projection_dim=config.ssl.projection_dim,
    ).to(device)

    ssl_history, ssl_summary = train_ssl(
        model=model,
        train_loader=dataloaders.ssl_train,
        train_eval_loader=dataloaders.train_eval,
        test_eval_loader=dataloaders.test_eval,
        config=config.ssl,
        device=device,
        checkpoints_dir=checkpoints_dir,
        metrics_path=ssl_metrics_path,
        batch_loss_path=ssl_batch_losses_path,
        knn_metrics_path=ssl_knn_metrics_path,
    )
    write_csv(ssl_metrics_path, ssl_history)

    linear_probe_summary = None
    if not args.skip_linear_probe:
        linear_probe_history, linear_probe_summary, _ = train_linear_probe(
            model.encoder,
            train_loader=dataloaders.train_eval,
            test_loader=dataloaders.test_eval,
            config=config.linear_probe,
            batch_size=config.data.batch_size,
            device=device,
            checkpoints_dir=checkpoints_dir,
            class_names=dataloaders.class_names,
        )
        write_csv(output_dir / "linear_probe_metrics.csv", linear_probe_history)

    write_json(
        output_dir / "summary.json",
        {
            "recipe": "ssl_resnet18",
            "device": str(device),
            "ssl": ssl_summary,
            "linear_probe": linear_probe_summary,
        },
    )


if __name__ == "__main__":
    main()
