from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from dataclasses import replace
import platform
from pathlib import Path
import shutil
import sys
import time

import torch
from torchvision import datasets
import torchvision

from simclr_analysis.config import (
    AugmentationConfig,
    DataConfig,
    ExperimentSpec,
    LinearProbeConfig,
    RecipeConfig,
    ReportConfig,
    RuntimeConfig,
    SSLConfig,
    SupervisedConfig,
    TransferConfig,
)
from simclr_analysis.data import (
    CIFAR10_CLASS_NAMES,
    CIFAR10_MEAN,
    CIFAR10_STD,
    build_cifar10_dataloaders,
    build_cifar10_supervised_dataloaders,
    build_ssl_transform,
    build_transfer_dataloaders,
    transfer_dataset_key,
)
from simclr_analysis.evaluation import compute_knn_accuracy, extract_features, train_linear_probe
from simclr_analysis.losses import NTXentLoss
from simclr_analysis.models import CIFARResNet18Encoder, SimCLRModel, SupervisedClassifier
from simclr_analysis.reporting import (
    save_augmentation_preview,
    save_bar_chart,
    save_confusion_matrix_plot,
    save_embedding_projection_plot,
    save_line_plot,
    write_experiment_report,
    write_suite_report,
)
from simclr_analysis.trainers import train_ssl, train_supervised
from simclr_analysis.utils import (
    ensure_directory,
    read_json,
    resolve_device,
    set_seed,
    write_csv,
    write_json,
)


def build_manifest(
    base_config: RecipeConfig,
    *,
    output_root: str | Path,
    batch_size_grid: list[int],
) -> dict[str, ExperimentSpec]:
    output_root_path = Path(output_root)
    batch_grid = sorted(set(batch_size_grid), reverse=True)
    if not batch_grid:
        raise ValueError("batch_size_grid must contain at least one value.")

    baseline_batch_size = batch_grid[0]
    base = deepcopy(base_config)
    base.data.batch_size = baseline_batch_size
    base.transfer.batch_size = baseline_batch_size
    manifest: dict[str, ExperimentSpec] = {}

    ssl_baseline = _make_spec(
        base,
        output_root_path,
        name="ssl_baseline",
        experiment_type="ssl",
        description="Baseline SimCLR training on CIFAR-10 with the default projector head.",
        objective="Train the baseline SimCLR model and measure loss, kNN, and linear-probe performance.",
        comparison_targets=("sl_baseline", "random_frozen_backbone"),
    )
    manifest[ssl_baseline.name] = ssl_baseline

    sl_baseline = _make_spec(
        base,
        output_root_path,
        name="sl_baseline",
        experiment_type="supervised",
        description="Supervised CIFAR-10 baseline with the same CIFAR-adjusted ResNet-18 backbone.",
        objective="Train the supervised baseline from scratch and compare its classifier accuracy with SSL linear probing.",
        comparison_targets=("ssl_baseline", "random_frozen_backbone"),
    )
    manifest[sl_baseline.name] = sl_baseline

    random_baseline = _make_spec(
        base,
        output_root_path,
        name="random_frozen_backbone",
        experiment_type="random_probe",
        description="Randomly initialized frozen backbone with a linear probe lower bound.",
        objective="Measure the linear-probe lower bound from a randomly initialized frozen encoder.",
        comparison_targets=("ssl_baseline", "sl_baseline"),
    )
    manifest[random_baseline.name] = random_baseline

    weak_color = deepcopy(base)
    weak_color.data.augmentation = replace(
        weak_color.data.augmentation,
        color_jitter_brightness=0.4,
        color_jitter_contrast=0.4,
        color_jitter_saturation=0.4,
        color_jitter_hue=0.1,
    )
    manifest["ssl_aug_weak_color"] = _make_spec(
        weak_color,
        output_root_path,
        name="ssl_aug_weak_color",
        experiment_type="ssl",
        description="SimCLR with half-strength color jitter.",
        objective="Measure how reducing color-jitter strength affects SSL learning curves and final probe accuracy.",
        comparison_targets=("ssl_baseline",),
    )

    no_blur = deepcopy(base)
    no_blur.data.augmentation = replace(no_blur.data.augmentation, use_gaussian_blur=False)
    manifest["ssl_aug_no_blur"] = _make_spec(
        no_blur,
        output_root_path,
        name="ssl_aug_no_blur",
        experiment_type="ssl",
        description="SimCLR without Gaussian blur in the SSL augmentation pipeline.",
        objective="Measure how removing Gaussian blur affects SSL learning curves and final probe accuracy.",
        comparison_targets=("ssl_baseline",),
    )

    crop_flip_only = deepcopy(base)
    crop_flip_only.data.augmentation = replace(
        crop_flip_only.data.augmentation,
        use_color_jitter=False,
        use_grayscale=False,
        use_gaussian_blur=False,
    )
    manifest["ssl_aug_crop_flip_only"] = _make_spec(
        crop_flip_only,
        output_root_path,
        name="ssl_aug_crop_flip_only",
        experiment_type="ssl",
        description="SimCLR with only crop and horizontal flip augmentations.",
        objective="Measure how removing color and blur augmentations affects SSL learning curves and final probe accuracy.",
        comparison_targets=("ssl_baseline",),
    )

    for temperature in (0.1, 5.0):
        temp_config = deepcopy(base)
        temp_config.ssl.temperature = temperature
        key = f"ssl_temp_{str(temperature).replace('.', '_')}"
        manifest[key] = _make_spec(
            temp_config,
            output_root_path,
            name=key,
            experiment_type="ssl",
            description=f"SimCLR temperature ablation with temperature={temperature}.",
            objective=f"Measure how temperature={temperature} changes SSL loss, kNN behavior, and linear-probe performance.",
            comparison_targets=("ssl_baseline",),
        )

    for batch_size in batch_grid:
        if batch_size == baseline_batch_size:
            continue
        batch_config = deepcopy(base)
        batch_config.data.batch_size = batch_size
        batch_config.transfer.batch_size = batch_size
        key = f"ssl_batch_{batch_size}"
        manifest[key] = _make_spec(
            batch_config,
            output_root_path,
            name=key,
            experiment_type="ssl",
            description=f"SimCLR batch-size ablation with batch size {batch_size}.",
            objective=f"Measure how batch size {batch_size} changes SSL learning curves and final probe accuracy.",
            comparison_targets=("ssl_baseline",),
        )

    no_projector = deepcopy(base)
    no_projector.ssl.use_projector = False
    no_projector.linear_probe.representation_source = "encoder"
    manifest["ssl_no_projector"] = _make_spec(
        no_projector,
        output_root_path,
        name="ssl_no_projector",
        experiment_type="ssl",
        description="SimCLR without a projector head, using encoder outputs directly in NT-Xent.",
        objective="Measure how removing the projector head changes SSL training and downstream probe performance.",
        comparison_targets=("ssl_baseline",),
    )

    projector_eval = deepcopy(base)
    projector_eval.linear_probe = replace(projector_eval.linear_probe, representation_source="projector")
    manifest["ssl_projector_rep_eval"] = _make_spec(
        projector_eval,
        output_root_path,
        name="ssl_projector_rep_eval",
        experiment_type="ssl_eval",
        description="Evaluate the baseline SimCLR model using projector outputs as representations.",
        objective="Measure the downstream behavior of using projector outputs instead of encoder outputs for evaluation.",
        dependencies=("ssl_baseline",),
        comparison_targets=("ssl_baseline",),
        pretrained_experiment="ssl_baseline",
        pretrained_checkpoint="ssl_last.pt",
        evaluation_representation_source="projector",
    )

    transfer_key = transfer_dataset_key(base.transfer.dataset_name)
    transfer_ssl_name = f"transfer_{transfer_key}_ssl"
    transfer_sl_name = f"transfer_{transfer_key}_sl"
    transfer_random_name = f"transfer_{transfer_key}_random"

    transfer_ssl = deepcopy(base)
    manifest[transfer_ssl_name] = _make_spec(
        transfer_ssl,
        output_root_path,
        name=transfer_ssl_name,
        experiment_type="transfer_probe",
        description=f"Transfer linear probe on {transfer_key} using the SSL-pretrained encoder.",
        objective=f"Measure transfer performance on {transfer_key} using the frozen SSL encoder.",
        dependencies=("ssl_baseline",),
        comparison_targets=(transfer_sl_name, transfer_random_name),
        pretrained_experiment="ssl_baseline",
        pretrained_checkpoint="ssl_last.pt",
    )

    transfer_sl = deepcopy(base)
    manifest[transfer_sl_name] = _make_spec(
        transfer_sl,
        output_root_path,
        name=transfer_sl_name,
        experiment_type="transfer_probe",
        description=f"Transfer linear probe on {transfer_key} using the supervised encoder.",
        objective=f"Measure transfer performance on {transfer_key} using the frozen supervised encoder.",
        dependencies=("sl_baseline",),
        comparison_targets=(transfer_ssl_name, transfer_random_name),
        pretrained_experiment="sl_baseline",
        pretrained_checkpoint="supervised_best.pt",
    )

    transfer_random = deepcopy(base)
    manifest[transfer_random_name] = _make_spec(
        transfer_random,
        output_root_path,
        name=transfer_random_name,
        experiment_type="transfer_probe",
        description=f"Transfer linear probe on {transfer_key} using the random frozen encoder.",
        objective=f"Measure transfer performance on {transfer_key} using the random frozen encoder lower bound.",
        dependencies=("random_frozen_backbone",),
        comparison_targets=(transfer_ssl_name, transfer_sl_name),
        pretrained_experiment="random_frozen_backbone",
        pretrained_checkpoint="random_encoder.pt",
    )

    return manifest


def _make_spec(
    config: RecipeConfig,
    output_root: Path,
    *,
    name: str,
    experiment_type: str,
    description: str,
    objective: str,
    dependencies: tuple[str, ...] = (),
    comparison_targets: tuple[str, ...] = (),
    pretrained_experiment: str | None = None,
    pretrained_checkpoint: str | None = None,
    evaluation_representation_source: str = "encoder",
) -> ExperimentSpec:
    runtime = replace(config.runtime, output_dir=str(output_root / name))
    return ExperimentSpec(
        name=name,
        experiment_type=experiment_type,
        description=description,
        objective=objective,
        data=deepcopy(config.data),
        ssl=deepcopy(config.ssl),
        linear_probe=deepcopy(config.linear_probe),
        supervised=deepcopy(config.supervised),
        transfer=deepcopy(config.transfer),
        report=deepcopy(config.report),
        runtime=runtime,
        dependencies=dependencies,
        comparison_targets=comparison_targets,
        pretrained_experiment=pretrained_experiment,
        pretrained_checkpoint=pretrained_checkpoint,
        evaluation_representation_source=evaluation_representation_source,
    )


def manifest_order(manifest: dict[str, ExperimentSpec]) -> list[str]:
    return list(manifest.keys())


def run_full_suite(
    base_config: RecipeConfig,
    *,
    output_root: str | Path,
    batch_size_grid: list[int],
    force_rerun: bool = False,
) -> dict[str, dict[str, object]]:
    manifest = build_manifest(base_config, output_root=output_root, batch_size_grid=batch_size_grid)
    summaries: dict[str, dict[str, object]] = {}
    for experiment_name in manifest_order(manifest):
        summaries[experiment_name] = run_experiment(
            experiment_name,
            manifest,
            force_rerun=force_rerun,
        )
    generate_suite_reports(Path(output_root), manifest, summaries)
    return summaries


def run_experiment(
    experiment_name: str,
    manifest: dict[str, ExperimentSpec],
    *,
    force_rerun: bool = False,
) -> dict[str, object]:
    if experiment_name not in manifest:
        available = ", ".join(manifest_order(manifest))
        raise KeyError(f"Unknown experiment '{experiment_name}'. Available experiments: {available}")
    spec = manifest[experiment_name]
    for dependency_name in spec.dependencies:
        run_experiment(dependency_name, manifest, force_rerun=force_rerun)

    experiment_dir = Path(spec.runtime.output_dir)
    summary_path = experiment_dir / "summary.json"
    metadata_path = experiment_dir / "run_metadata.json"
    if not force_rerun and summary_path.exists() and (experiment_dir / "report.md").exists():
        return read_json(summary_path)

    if experiment_dir.exists():
        shutil.rmtree(experiment_dir)

    checkpoints_dir = ensure_directory(experiment_dir / "checkpoints")
    artifacts_dir = ensure_directory(experiment_dir / "artifacts")
    logs_dir = ensure_directory(experiment_dir / "logs")
    log_path = logs_dir / "run.log"
    spec.save(experiment_dir / "config.json")

    device = resolve_device(spec.runtime.device)
    dependency_info = [_dependency_metadata(manifest[name]) for name in spec.dependencies]
    metadata = {
        "experiment_name": spec.name,
        "experiment_type": spec.experiment_type,
        "device": str(device),
        "seed": spec.runtime.seed,
        "command": " ".join(sys.argv),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "dependencies": dependency_info,
        "status": "running",
        "started_at_unix": time.time(),
    }
    write_json(metadata_path, metadata)

    try:
        with log_path.open("w") as log_handle, redirect_stdout(log_handle), redirect_stderr(log_handle):
            print(f"Running experiment: {spec.name}")
            print(f"Description: {spec.description}")
            print(f"Objective: {spec.objective}")
            summary, report_payload = _execute_experiment(spec, manifest, device, checkpoints_dir, artifacts_dir)
        metadata["status"] = "completed"
    except Exception as exc:
        metadata["status"] = "failed"
        metadata["error"] = str(exc)
        metadata["ended_at_unix"] = time.time()
        metadata["duration_seconds"] = metadata["ended_at_unix"] - metadata["started_at_unix"]
        write_json(metadata_path, metadata)
        raise

    summary_path = experiment_dir / "summary.json"
    write_json(summary_path, summary)
    _write_experiment_report(spec, manifest, artifacts_dir, report_payload)
    metadata["ended_at_unix"] = time.time()
    metadata["duration_seconds"] = metadata["ended_at_unix"] - metadata["started_at_unix"]
    write_json(metadata_path, metadata)
    return summary


def _dependency_metadata(spec: ExperimentSpec) -> dict[str, object]:
    return {
        "experiment_name": spec.name,
        "output_dir": spec.runtime.output_dir,
        "checkpoint": spec.pretrained_checkpoint,
    }


def _execute_experiment(
    spec: ExperimentSpec,
    manifest: dict[str, ExperimentSpec],
    device: torch.device,
    checkpoints_dir: Path,
    artifacts_dir: Path,
) -> tuple[dict[str, object], dict[str, object]]:
    set_seed(spec.runtime.seed)

    if spec.experiment_type == "ssl":
        return _run_ssl_experiment(spec, device, checkpoints_dir, artifacts_dir)
    if spec.experiment_type == "supervised":
        return _run_supervised_experiment(spec, device, checkpoints_dir, artifacts_dir)
    if spec.experiment_type == "random_probe":
        return _run_random_probe_experiment(spec, device, checkpoints_dir, artifacts_dir)
    if spec.experiment_type == "ssl_eval":
        return _run_ssl_eval_experiment(spec, manifest, device, checkpoints_dir, artifacts_dir)
    if spec.experiment_type == "transfer_probe":
        return _run_transfer_probe_experiment(spec, manifest, device, checkpoints_dir, artifacts_dir)
    raise ValueError(f"Unsupported experiment_type: {spec.experiment_type}")


def _run_ssl_experiment(
    spec: ExperimentSpec,
    device: torch.device,
    checkpoints_dir: Path,
    artifacts_dir: Path,
) -> tuple[dict[str, object], dict[str, object]]:
    dataloaders = build_cifar10_dataloaders(spec.data, seed=spec.runtime.seed, device_type=device.type)
    model = SimCLRModel(
        encoder=CIFARResNet18Encoder(),
        hidden_dim=spec.ssl.projector_hidden_dim,
        projection_dim=spec.ssl.projection_dim,
        use_projector=spec.ssl.use_projector,
    ).to(device)

    experiment_dir = Path(spec.runtime.output_dir)
    ssl_history, ssl_summary = train_ssl(
        model=model,
        train_loader=dataloaders.ssl_train,
        train_eval_loader=dataloaders.train_eval,
        test_eval_loader=dataloaders.test_eval,
        config=spec.ssl,
        device=device,
        checkpoints_dir=checkpoints_dir,
        metrics_path=experiment_dir / "ssl_metrics.csv",
        batch_loss_path=experiment_dir / "ssl_batch_losses.csv",
        knn_metrics_path=experiment_dir / "ssl_knn_metrics.csv",
    )
    linear_probe_history, linear_probe_summary, evaluation_details = train_linear_probe(
        model,
        train_loader=dataloaders.train_eval,
        test_loader=dataloaders.test_eval,
        config=spec.linear_probe,
        device=device,
        checkpoints_dir=checkpoints_dir,
        metrics_path=experiment_dir / "linear_probe_metrics.csv",
        batch_loss_path=experiment_dir / "linear_probe_batch_losses.csv",
        class_names=dataloaders.class_names,
    )
    write_csv(experiment_dir / "ssl_metrics.csv", ssl_history)
    write_csv(experiment_dir / "linear_probe_metrics.csv", linear_probe_history)

    summary = {
        "experiment_name": spec.name,
        "experiment_type": spec.experiment_type,
        "description": spec.description,
        "objective": spec.objective,
        "dataset": spec.data.dataset_name,
        "dependencies": list(spec.dependencies),
        "comparison_targets": list(spec.comparison_targets),
        "metrics": {
            "batch_size": spec.data.batch_size,
            "linear_probe_batch_size": spec.linear_probe.batch_size,
            "temperature": spec.ssl.temperature,
            "use_projector": spec.ssl.use_projector,
            "ssl_best_knn_accuracy": ssl_summary["best_knn_accuracy"],
            "ssl_best_knn_epoch": ssl_summary["best_knn_epoch"],
            "linear_probe_best_test_accuracy": linear_probe_summary["best_test_accuracy"],
            "linear_probe_best_epoch": linear_probe_summary["best_epoch"],
            "linear_probe_representation_source": spec.linear_probe.representation_source,
        },
    }

    augmentation_preview_path = _maybe_generate_augmentation_preview(spec, artifacts_dir)
    report_payload = {
        "summary": summary,
        "ssl_history": ssl_history,
        "linear_probe_history": linear_probe_history,
        "evaluation_details": evaluation_details,
        "class_names": dataloaders.class_names,
        "augmentation_preview_path": augmentation_preview_path,
    }
    return summary, report_payload


def _run_supervised_experiment(
    spec: ExperimentSpec,
    device: torch.device,
    checkpoints_dir: Path,
    artifacts_dir: Path,
) -> tuple[dict[str, object], dict[str, object]]:
    del artifacts_dir
    dataloaders = build_cifar10_supervised_dataloaders(
        spec.data,
        seed=spec.runtime.seed,
        device_type=device.type,
    )
    model = SupervisedClassifier(
        encoder=CIFARResNet18Encoder(),
        num_classes=dataloaders.num_classes,
    ).to(device)

    experiment_dir = Path(spec.runtime.output_dir)
    history, supervised_summary, evaluation_details = train_supervised(
        model=model,
        train_loader=dataloaders.train,
        test_loader=dataloaders.test,
        config=spec.supervised,
        device=device,
        checkpoints_dir=checkpoints_dir,
        metrics_path=experiment_dir / "supervised_metrics.csv",
        batch_loss_path=experiment_dir / "supervised_batch_losses.csv",
        class_names=dataloaders.class_names,
    )
    write_csv(experiment_dir / "supervised_metrics.csv", history)
    test_features, test_labels = extract_features(
        model.encoder,
        dataloaders.test,
        device,
        normalize=False,
        description="Extract supervised test features",
        representation_source="encoder",
    )
    evaluation_details["test_features"] = test_features
    evaluation_details["test_labels"] = test_labels

    summary = {
        "experiment_name": spec.name,
        "experiment_type": spec.experiment_type,
        "description": spec.description,
        "objective": spec.objective,
        "dataset": spec.data.dataset_name,
        "dependencies": list(spec.dependencies),
        "comparison_targets": list(spec.comparison_targets),
        "metrics": {
            "batch_size": spec.data.batch_size,
            "supervised_best_test_accuracy": supervised_summary["best_test_accuracy"],
            "supervised_best_epoch": supervised_summary["best_epoch"],
            "supervised_test_loss": supervised_summary["test_loss"],
        },
    }
    report_payload = {
        "summary": summary,
        "supervised_history": history,
        "evaluation_details": evaluation_details,
        "class_names": dataloaders.class_names,
    }
    return summary, report_payload


def _run_random_probe_experiment(
    spec: ExperimentSpec,
    device: torch.device,
    checkpoints_dir: Path,
    artifacts_dir: Path,
) -> tuple[dict[str, object], dict[str, object]]:
    del artifacts_dir
    dataloaders = build_cifar10_dataloaders(spec.data, seed=spec.runtime.seed, device_type=device.type)
    encoder = CIFARResNet18Encoder().to(device)
    torch.save(
        {"encoder_state_dict": encoder.state_dict(), "seed": spec.runtime.seed},
        checkpoints_dir / "random_encoder.pt",
    )

    experiment_dir = Path(spec.runtime.output_dir)
    history, linear_probe_summary, evaluation_details = train_linear_probe(
        encoder,
        train_loader=dataloaders.train_eval,
        test_loader=dataloaders.test_eval,
        config=spec.linear_probe,
        device=device,
        checkpoints_dir=checkpoints_dir,
        metrics_path=experiment_dir / "linear_probe_metrics.csv",
        batch_loss_path=experiment_dir / "linear_probe_batch_losses.csv",
        class_names=dataloaders.class_names,
    )
    write_csv(experiment_dir / "linear_probe_metrics.csv", history)

    summary = {
        "experiment_name": spec.name,
        "experiment_type": spec.experiment_type,
        "description": spec.description,
        "objective": spec.objective,
        "dataset": spec.data.dataset_name,
        "dependencies": list(spec.dependencies),
        "comparison_targets": list(spec.comparison_targets),
        "metrics": {
            "batch_size": spec.data.batch_size,
            "linear_probe_batch_size": spec.linear_probe.batch_size,
            "linear_probe_best_test_accuracy": linear_probe_summary["best_test_accuracy"],
            "linear_probe_best_epoch": linear_probe_summary["best_epoch"],
            "linear_probe_representation_source": spec.linear_probe.representation_source,
        },
    }
    report_payload = {
        "summary": summary,
        "linear_probe_history": history,
        "evaluation_details": evaluation_details,
        "class_names": dataloaders.class_names,
    }
    return summary, report_payload


def _run_ssl_eval_experiment(
    spec: ExperimentSpec,
    manifest: dict[str, ExperimentSpec],
    device: torch.device,
    checkpoints_dir: Path,
    artifacts_dir: Path,
) -> tuple[dict[str, object], dict[str, object]]:
    del artifacts_dir
    pretrained_spec = manifest[_require_pretrained_experiment(spec)]
    dataloaders = build_cifar10_dataloaders(spec.data, seed=spec.runtime.seed, device_type=device.type)
    model = _load_ssl_model(pretrained_spec, spec.pretrained_checkpoint or "ssl_last.pt", device)
    experiment_dir = Path(spec.runtime.output_dir)
    knn_accuracy = compute_knn_accuracy(
        model,
        dataloaders.train_eval,
        dataloaders.test_eval,
        device,
        k=spec.ssl.knn_k,
        representation_source=spec.evaluation_representation_source,
    )
    write_csv(
        experiment_dir / "projector_knn_metrics.csv",
        [{"epoch": "final", "knn_accuracy": knn_accuracy}],
    )
    history, linear_probe_summary, evaluation_details = train_linear_probe(
        model,
        train_loader=dataloaders.train_eval,
        test_loader=dataloaders.test_eval,
        config=replace(spec.linear_probe, representation_source=spec.evaluation_representation_source),
        device=device,
        checkpoints_dir=checkpoints_dir,
        metrics_path=experiment_dir / "linear_probe_metrics.csv",
        batch_loss_path=experiment_dir / "linear_probe_batch_losses.csv",
        class_names=dataloaders.class_names,
    )
    write_csv(experiment_dir / "linear_probe_metrics.csv", history)

    summary = {
        "experiment_name": spec.name,
        "experiment_type": spec.experiment_type,
        "description": spec.description,
        "objective": spec.objective,
        "dataset": spec.data.dataset_name,
        "dependencies": list(spec.dependencies),
        "comparison_targets": list(spec.comparison_targets),
        "metrics": {
            "batch_size": spec.data.batch_size,
            "linear_probe_batch_size": spec.linear_probe.batch_size,
            "projector_knn_accuracy": knn_accuracy,
            "linear_probe_best_test_accuracy": linear_probe_summary["best_test_accuracy"],
            "linear_probe_best_epoch": linear_probe_summary["best_epoch"],
            "linear_probe_representation_source": spec.evaluation_representation_source,
        },
    }
    report_payload = {
        "summary": summary,
        "linear_probe_history": history,
        "evaluation_details": evaluation_details,
        "class_names": dataloaders.class_names,
    }
    return summary, report_payload


def _run_transfer_probe_experiment(
    spec: ExperimentSpec,
    manifest: dict[str, ExperimentSpec],
    device: torch.device,
    checkpoints_dir: Path,
    artifacts_dir: Path,
) -> tuple[dict[str, object], dict[str, object]]:
    del artifacts_dir
    transfer_loaders = build_transfer_dataloaders(spec.transfer, device_type=device.type)
    pretrained_name = _require_pretrained_experiment(spec)
    pretrained_spec = manifest[pretrained_name]
    model_or_encoder = _load_pretrained_backbone(spec, pretrained_spec, device)
    experiment_dir = Path(spec.runtime.output_dir)
    history, linear_probe_summary, evaluation_details = train_linear_probe(
        model_or_encoder,
        train_loader=transfer_loaders.train,
        test_loader=transfer_loaders.test,
        config=replace(spec.linear_probe, representation_source="encoder"),
        device=device,
        checkpoints_dir=checkpoints_dir,
        metrics_path=experiment_dir / "linear_probe_metrics.csv",
        batch_loss_path=experiment_dir / "linear_probe_batch_losses.csv",
        class_names=transfer_loaders.class_names,
    )
    write_csv(experiment_dir / "linear_probe_metrics.csv", history)

    summary = {
        "experiment_name": spec.name,
        "experiment_type": spec.experiment_type,
        "description": spec.description,
        "objective": spec.objective,
        "dataset": spec.transfer.dataset_name,
        "dependencies": list(spec.dependencies),
        "comparison_targets": list(spec.comparison_targets),
        "metrics": {
            "batch_size": spec.transfer.batch_size,
            "linear_probe_batch_size": spec.linear_probe.batch_size,
            "linear_probe_best_test_accuracy": linear_probe_summary["best_test_accuracy"],
            "linear_probe_best_epoch": linear_probe_summary["best_epoch"],
            "linear_probe_representation_source": "encoder",
        },
    }
    report_payload = {
        "summary": summary,
        "linear_probe_history": history,
        "evaluation_details": evaluation_details,
        "class_names": transfer_loaders.class_names,
    }
    return summary, report_payload


def _require_pretrained_experiment(spec: ExperimentSpec) -> str:
    if spec.pretrained_experiment is None:
        raise ValueError(f"{spec.name} requires pretrained_experiment to be set.")
    return spec.pretrained_experiment


def _load_ssl_model(spec: ExperimentSpec, checkpoint_name: str, device: torch.device) -> SimCLRModel:
    model = SimCLRModel(
        encoder=CIFARResNet18Encoder(),
        hidden_dim=spec.ssl.projector_hidden_dim,
        projection_dim=spec.ssl.projection_dim,
        use_projector=spec.ssl.use_projector,
    ).to(device)
    checkpoint_path = Path(spec.runtime.output_dir) / "checkpoints" / checkpoint_name
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model


def _load_pretrained_backbone(
    request_spec: ExperimentSpec,
    pretrained_spec: ExperimentSpec,
    device: torch.device,
):
    checkpoint_name = request_spec.pretrained_checkpoint
    if checkpoint_name is None:
        raise ValueError(f"{request_spec.name} requires pretrained_checkpoint to be set.")
    checkpoint_path = Path(pretrained_spec.runtime.output_dir) / "checkpoints" / checkpoint_name
    checkpoint = torch.load(checkpoint_path, map_location=device)

    if pretrained_spec.experiment_type == "ssl":
        model = SimCLRModel(
            encoder=CIFARResNet18Encoder(),
            hidden_dim=pretrained_spec.ssl.projector_hidden_dim,
            projection_dim=pretrained_spec.ssl.projection_dim,
            use_projector=pretrained_spec.ssl.use_projector,
        ).to(device)
        model.load_state_dict(checkpoint["model_state_dict"])
        return model
    if pretrained_spec.experiment_type == "supervised":
        encoder = CIFARResNet18Encoder().to(device)
        encoder.load_state_dict(checkpoint["encoder_state_dict"])
        return encoder
    if pretrained_spec.experiment_type == "random_probe":
        encoder = CIFARResNet18Encoder().to(device)
        encoder.load_state_dict(checkpoint["encoder_state_dict"])
        return encoder
    raise ValueError(f"Unsupported pretrained experiment type: {pretrained_spec.experiment_type}")


def _maybe_generate_augmentation_preview(spec: ExperimentSpec, artifacts_dir: Path) -> str | None:
    if spec.experiment_type != "ssl":
        return None
    raw_dataset = datasets.CIFAR10(
        root=spec.data.data_dir,
        train=True,
        transform=None,
        download=spec.data.download,
    )
    transform = build_ssl_transform(spec.data.image_size, spec.data.augmentation)
    preview_path = save_augmentation_preview(
        raw_dataset,
        transform,
        artifacts_dir / "augmentation_preview.png",
        title="SSL augmentation preview",
        mean=CIFAR10_MEAN,
        std=CIFAR10_STD,
        num_samples=spec.report.augmentation_preview_samples,
    )
    return _relative_artifact_path(Path(spec.runtime.output_dir), preview_path)


def _write_experiment_report(
    spec: ExperimentSpec,
    manifest: dict[str, ExperimentSpec],
    artifacts_dir: Path,
    report_payload: dict[str, object],
) -> None:
    experiment_dir = Path(spec.runtime.output_dir)
    summary = report_payload["summary"]
    evaluation_details = report_payload.get("evaluation_details")
    class_names = tuple(report_payload.get("class_names", ()))
    figure_entries: list[dict[str, str]] = []

    config_table = _experiment_config_rows(spec)
    write_csv(artifacts_dir / "configuration_table.csv", config_table)
    summary_table = _summary_rows(summary)
    write_csv(artifacts_dir / "summary_table.csv", summary_table)
    comparison_table = _comparison_rows(summary, manifest, spec.comparison_targets)
    write_csv(artifacts_dir / "comparison_table.csv", comparison_table)

    if "ssl_history" in report_payload:
        ssl_history = report_payload["ssl_history"]
        loss_path = save_line_plot(
            ssl_history,
            "epoch",
            [("ssl_loss", "SSL loss")],
            artifacts_dir / "ssl_loss_curve.png",
            title="SSL loss curve",
            ylabel="NT-Xent loss",
        )
        figure_entries.append(
            _figure_entry(experiment_dir, loss_path, "Figure 1", "SSL loss curve")
        )
        knn_path = save_line_plot(
            ssl_history,
            "epoch",
            [("knn_accuracy", "kNN accuracy")],
            artifacts_dir / "ssl_knn_curve.png",
            title="kNN monitor curve",
            ylabel="Accuracy (%)",
        )
        figure_entries.append(
            _figure_entry(experiment_dir, knn_path, "Figure 2", "kNN monitor curve")
        )

    if "supervised_history" in report_payload:
        supervised_history = report_payload["supervised_history"]
        loss_path = save_line_plot(
            supervised_history,
            "epoch",
            [("train_loss", "Train loss"), ("test_loss", "Test loss")],
            artifacts_dir / "supervised_loss_curve.png",
            title="Supervised loss curves",
            ylabel="Cross-entropy loss",
        )
        figure_entries.append(
            _figure_entry(experiment_dir, loss_path, "Figure 1", "Supervised loss curves")
        )
        accuracy_path = save_line_plot(
            supervised_history,
            "epoch",
            [("train_accuracy", "Train accuracy"), ("test_accuracy", "Test accuracy")],
            artifacts_dir / "supervised_accuracy_curve.png",
            title="Supervised accuracy curves",
            ylabel="Accuracy (%)",
        )
        figure_entries.append(
            _figure_entry(experiment_dir, accuracy_path, "Figure 2", "Supervised accuracy curves")
        )

    if "linear_probe_history" in report_payload:
        linear_probe_history = report_payload["linear_probe_history"]
        start_index = len(figure_entries) + 1
        loss_path = save_line_plot(
            linear_probe_history,
            "epoch",
            [("linear_probe_loss", "Train loss"), ("linear_probe_test_loss", "Test loss")],
            artifacts_dir / "linear_probe_loss_curve.png",
            title="Linear probe loss curves",
            ylabel="Cross-entropy loss",
        )
        figure_entries.append(
            _figure_entry(
                experiment_dir,
                loss_path,
                f"Figure {start_index}",
                "Linear probe loss curves",
            )
        )
        accuracy_path = save_line_plot(
            linear_probe_history,
            "epoch",
            [("linear_probe_test_accuracy", "Test accuracy")],
            artifacts_dir / "linear_probe_accuracy_curve.png",
            title="Linear probe accuracy curve",
            ylabel="Accuracy (%)",
        )
        figure_entries.append(
            _figure_entry(
                experiment_dir,
                accuracy_path,
                f"Figure {start_index + 1}",
                "Linear probe accuracy curve",
            )
        )

    if evaluation_details is not None:
        _write_evaluation_tables(artifacts_dir, evaluation_details, class_names)
        confusion_path = save_confusion_matrix_plot(
            evaluation_details["confusion_matrix"],
            class_names,
            artifacts_dir / "confusion_matrix.png",
            title="Confusion matrix",
        )
        figure_entries.append(
            _figure_entry(
                experiment_dir,
                confusion_path,
                f"Figure {len(figure_entries) + 1}",
                "Confusion matrix",
            )
        )
        per_class_path = save_bar_chart(
            [row["class_name"] for row in evaluation_details["per_class_metrics"]],
            [row["accuracy"] for row in evaluation_details["per_class_metrics"]],
            artifacts_dir / "per_class_accuracy.png",
            title="Per-class accuracy",
            ylabel="Accuracy (%)",
            rotation=45,
        )
        figure_entries.append(
            _figure_entry(
                experiment_dir,
                per_class_path,
                f"Figure {len(figure_entries) + 1}",
                "Per-class accuracy",
            )
        )
        if "test_features" in evaluation_details and "test_labels" in evaluation_details:
            projection_path = save_embedding_projection_plot(
                evaluation_details["test_features"],
                evaluation_details["test_labels"],
                class_names,
                artifacts_dir / "feature_projection.png",
                title="Feature projection",
                max_examples=spec.report.embedding_max_samples,
                seed=spec.report.embedding_seed,
            )
            figure_entries.append(
                _figure_entry(
                    experiment_dir,
                    projection_path,
                    f"Figure {len(figure_entries) + 1}",
                    "Feature projection",
                )
            )

    preview_path = report_payload.get("augmentation_preview_path")
    if preview_path:
        figure_entries.append(
            {
                "label": f"Figure {len(figure_entries) + 1}",
                "caption": "Augmentation preview",
                "path": str(preview_path),
            }
        )

    discussion_prompts = [
        "Which figures best explain the performance gap relative to the comparison targets?",
        "Do the learning curves and final metrics tell a consistent story for this experiment?",
        "What result here was expected, and what result needs more explanation in the final write-up?",
    ]

    write_json(
        artifacts_dir / "report_context.json",
        {
            "figure_entries": figure_entries,
            "discussion_prompts": discussion_prompts,
        },
    )

    write_experiment_report(
        experiment_dir / "report.md",
        title=spec.name,
        objective=spec.objective,
        dependencies=spec.dependencies,
        config_table=config_table,
        summary_table=summary_table,
        comparison_table=comparison_table,
        figure_entries=figure_entries,
        discussion_prompts=discussion_prompts,
    )


def _write_evaluation_tables(
    artifacts_dir: Path,
    evaluation_details: dict[str, object],
    class_names: tuple[str, ...],
) -> None:
    predictions = evaluation_details["predictions"].tolist()
    targets = evaluation_details["targets"].tolist()
    prediction_rows = []
    for index, (prediction, target) in enumerate(zip(predictions, targets, strict=True)):
        prediction_rows.append(
            {
                "index": index,
                "target": target,
                "target_name": class_names[target],
                "prediction": prediction,
                "prediction_name": class_names[prediction],
            }
        )
    write_csv(artifacts_dir / "predictions.csv", prediction_rows)

    confusion = evaluation_details["confusion_matrix"]
    confusion_rows = []
    for row_index, class_name in enumerate(class_names):
        row = {"class_name": class_name}
        for column_index, predicted_name in enumerate(class_names):
            row[predicted_name] = int(confusion[row_index, column_index].item())
        confusion_rows.append(row)
    write_csv(artifacts_dir / "confusion_matrix.csv", confusion_rows)
    write_csv(artifacts_dir / "per_class_metrics.csv", evaluation_details["per_class_metrics"])

    if "test_features" in evaluation_details and "test_labels" in evaluation_details:
        projection = _feature_projection_rows(
            evaluation_details["test_features"],
            evaluation_details["test_labels"],
            class_names,
        )
        write_csv(artifacts_dir / "feature_projection.csv", projection)


def _feature_projection_rows(
    features: torch.Tensor,
    labels: torch.Tensor,
    class_names: tuple[str, ...],
) -> list[dict[str, object]]:
    from simclr_analysis.evaluation import project_features_to_2d

    projected = project_features_to_2d(features)
    rows = []
    for index in range(int(projected.size(0))):
        label = int(labels[index].item())
        rows.append(
            {
                "index": index,
                "x": float(projected[index, 0].item()),
                "y": float(projected[index, 1].item()),
                "label": label,
                "class_name": class_names[label],
            }
        )
    return rows


def _figure_entry(experiment_dir: Path, path: Path, label: str, caption: str) -> dict[str, str]:
    return {
        "label": label,
        "caption": caption,
        "path": _relative_artifact_path(experiment_dir, path),
    }


def _relative_artifact_path(experiment_dir: Path, path: Path) -> str:
    return path.relative_to(experiment_dir).as_posix()


def _experiment_config_rows(spec: ExperimentSpec) -> list[dict[str, object]]:
    rows = [
        {"parameter": "dataset", "value": spec.data.dataset_name},
        {"parameter": "batch_size", "value": spec.data.batch_size},
        {"parameter": "ssl_epochs", "value": spec.ssl.epochs},
        {"parameter": "linear_probe_epochs", "value": spec.linear_probe.epochs},
        {"parameter": "linear_probe_batch_size", "value": spec.linear_probe.batch_size},
        {"parameter": "supervised_epochs", "value": spec.supervised.epochs},
        {"parameter": "temperature", "value": spec.ssl.temperature},
        {"parameter": "use_projector", "value": spec.ssl.use_projector},
        {"parameter": "representation_source", "value": spec.linear_probe.representation_source},
        {"parameter": "transfer_dataset", "value": spec.transfer.dataset_name},
        {"parameter": "transfer_batch_size", "value": spec.transfer.batch_size},
    ]
    if spec.experiment_type == "ssl":
        augmentation = spec.data.augmentation
        rows.extend(
            [
                {"parameter": "crop_min_scale", "value": augmentation.crop_min_scale},
                {"parameter": "use_color_jitter", "value": augmentation.use_color_jitter},
                {"parameter": "use_grayscale", "value": augmentation.use_grayscale},
                {"parameter": "use_gaussian_blur", "value": augmentation.use_gaussian_blur},
                {"parameter": "color_jitter_brightness", "value": augmentation.color_jitter_brightness},
                {"parameter": "color_jitter_contrast", "value": augmentation.color_jitter_contrast},
                {"parameter": "color_jitter_saturation", "value": augmentation.color_jitter_saturation},
                {"parameter": "color_jitter_hue", "value": augmentation.color_jitter_hue},
            ]
        )
    return rows


def _summary_rows(summary: dict[str, object]) -> list[dict[str, object]]:
    return [{"metric": key, "value": value} for key, value in summary["metrics"].items()]


def _comparison_rows(
    summary: dict[str, object],
    manifest: dict[str, ExperimentSpec],
    comparison_targets: tuple[str, ...],
) -> list[dict[str, object]]:
    rows = [_comparison_row_from_summary(summary)]
    for target in comparison_targets:
        target_summary_path = Path(manifest[target].runtime.output_dir) / "summary.json"
        if not target_summary_path.exists():
            continue
        rows.append(_comparison_row_from_summary(read_json(target_summary_path)))
    return rows


def _comparison_row_from_summary(summary: dict[str, object]) -> dict[str, object]:
    metrics = summary["metrics"]
    return {
        "experiment": summary["experiment_name"],
        "primary_metric": _primary_metric(metrics),
        "secondary_metric": _secondary_metric(metrics),
        "dataset": summary["dataset"],
    }


def _primary_metric(metrics: dict[str, object]) -> float | object:
    for key in (
        "linear_probe_best_test_accuracy",
        "supervised_best_test_accuracy",
        "ssl_best_knn_accuracy",
    ):
        if key in metrics:
            return metrics[key]
    return ""


def _secondary_metric(metrics: dict[str, object]) -> float | object:
    for key in (
        "ssl_best_knn_accuracy",
        "projector_knn_accuracy",
        "supervised_test_loss",
    ):
        if key in metrics:
            return metrics[key]
    return ""


def generate_suite_reports(
    output_root: Path,
    manifest: dict[str, ExperimentSpec],
    summaries: dict[str, dict[str, object]],
) -> None:
    _refresh_experiment_reports(output_root, manifest, summaries)
    artifacts_dir = ensure_directory(output_root / "artifacts")
    summary_rows = []
    experiment_links = []
    for experiment_name in manifest_order(manifest):
        summary = summaries[experiment_name]
        summary_rows.append(
            {
                "experiment": experiment_name,
                "primary_metric": _primary_metric(summary["metrics"]),
                "secondary_metric": _secondary_metric(summary["metrics"]),
                "dataset": summary["dataset"],
            }
        )
        experiment_links.append(
            {
                "label": experiment_name,
                "path": f"{experiment_name}/report.md",
            }
        )
    write_csv(output_root / "suite_summary.csv", summary_rows)

    figure_entries = []
    overall_bar = save_bar_chart(
        [row["experiment"] for row in summary_rows],
        [float(row["primary_metric"]) for row in summary_rows],
        artifacts_dir / "overall_primary_metric.png",
        title="Primary metric by experiment",
        ylabel="Accuracy (%)",
        rotation=75,
    )
    figure_entries.append(
        {
            "label": "Figure 1",
            "caption": "Primary metric by experiment",
            "path": _relative_artifact_path(output_root, overall_bar),
        }
    )

    grouped_entries = [
        ("augmentation_comparison.png", ["ssl_baseline", "ssl_aug_weak_color", "ssl_aug_no_blur", "ssl_aug_crop_flip_only"], "Augmentation comparison"),
        ("temperature_comparison.png", ["ssl_baseline", "ssl_temp_0_1", "ssl_temp_5_0"], "Temperature comparison"),
        ("batch_size_comparison.png", [name for name in manifest if name == "ssl_baseline" or name.startswith("ssl_batch_")], "Batch-size comparison"),
        (
            "transfer_comparison.png",
            [name for name in manifest if name.startswith("transfer_")],
            "Transfer comparison",
        ),
    ]
    for index, (filename, names, title) in enumerate(grouped_entries, start=2):
        rows = [summaries[name] for name in names if name in summaries]
        if not rows:
            continue
        chart_path = save_bar_chart(
            [row["experiment_name"] for row in rows],
            [float(_primary_metric(row["metrics"])) for row in rows],
            artifacts_dir / filename,
            title=title,
            ylabel="Accuracy (%)",
            rotation=45,
        )
        figure_entries.append(
            {
                "label": f"Figure {index}",
                "caption": title,
                "path": _relative_artifact_path(output_root, chart_path),
            }
        )

    write_suite_report(
        output_root / "index.md",
        title="Full Analysis Suite",
        summary_table=summary_rows,
        figure_entries=figure_entries,
        experiment_links=experiment_links,
    )


def _refresh_experiment_reports(
    output_root: Path,
    manifest: dict[str, ExperimentSpec],
    summaries: dict[str, dict[str, object]],
) -> None:
    del output_root
    for experiment_name, spec in manifest.items():
        experiment_dir = Path(spec.runtime.output_dir)
        summary_path = experiment_dir / "summary.json"
        context_path = experiment_dir / "artifacts" / "report_context.json"
        if not summary_path.exists() or not context_path.exists():
            continue
        summary = summaries.get(experiment_name, read_json(summary_path))
        context = read_json(context_path)
        config_table = _experiment_config_rows(spec)
        summary_table = _summary_rows(summary)
        comparison_table = _comparison_rows(summary, manifest, spec.comparison_targets)
        write_csv(experiment_dir / "artifacts" / "comparison_table.csv", comparison_table)
        write_experiment_report(
            experiment_dir / "report.md",
            title=spec.name,
            objective=spec.objective,
            dependencies=spec.dependencies,
            config_table=config_table,
            summary_table=summary_table,
            comparison_table=comparison_table,
            figure_entries=context.get("figure_entries", []),
            discussion_prompts=context.get("discussion_prompts", []),
        )


def probe_batch_size(batch_size: int, device_name: str) -> bool:
    device = resolve_device(device_name)
    try:
        model = SimCLRModel(
            encoder=CIFARResNet18Encoder(),
            hidden_dim=512,
            projection_dim=128,
            use_projector=True,
        ).to(device)
        criterion = NTXentLoss(temperature=0.5)
        inputs_a = torch.randn(batch_size, 3, 32, 32, device=device)
        inputs_b = torch.randn(batch_size, 3, 32, 32, device=device)
        _, projections_a = model(inputs_a)
        _, projections_b = model(inputs_b)
        loss = criterion(projections_a, projections_b)
        loss.backward()
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        return True
    except RuntimeError as exc:
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if "out of memory" in str(exc).lower():
            return False
        raise
