from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm

from simclr_analysis.config import LinearProbeConfig
from simclr_analysis.evaluation.classification import (
    compute_confusion_matrix,
    compute_per_class_metrics,
    evaluate_classifier,
)
from simclr_analysis.evaluation.features import extract_features, infer_representation_dim
from simclr_analysis.utils import append_csv_row, save_checkpoint


def train_linear_probe(
    model_or_encoder,
    train_loader,
    test_loader,
    config: LinearProbeConfig,
    device: torch.device,
    checkpoints_dir: Path,
    *,
    metrics_path: Path | None = None,
    batch_loss_path: Path | None = None,
    class_names: tuple[str, ...] | None = None,
):
    train_features, train_labels = extract_features(
        model_or_encoder,
        train_loader,
        device,
        normalize=False,
        description="Cache probe train features",
        representation_source=config.representation_source,
    )
    test_features, test_labels = extract_features(
        model_or_encoder,
        test_loader,
        device,
        normalize=False,
        description="Cache probe test features",
        representation_source=config.representation_source,
    )

    train_dataset = TensorDataset(train_features, train_labels)
    test_dataset = TensorDataset(test_features, test_labels)

    train_feature_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
    test_feature_loader = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False)

    classifier = nn.Linear(
        infer_representation_dim(model_or_encoder, config.representation_source),
        int(train_labels.max().item() + 1),
    ).to(device)
    optimizer = torch.optim.Adam(
        classifier.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    criterion = nn.CrossEntropyLoss()

    history = []
    best_accuracy = -1.0
    best_epoch = 0
    best_state_dict = None
    global_step = 0
    for epoch in range(1, config.epochs + 1):
        classifier.train()
        total_loss = 0.0
        total_examples = 0

        progress_bar = tqdm(
            train_feature_loader,
            desc=f"Linear probe epoch {epoch}/{config.epochs}",
            leave=False,
        )
        for batch_index, (features, targets) in enumerate(progress_bar, start=1):
            features = features.to(device, non_blocking=device.type == "cuda")
            targets = targets.to(device, non_blocking=device.type == "cuda")

            optimizer.zero_grad(set_to_none=True)
            logits = classifier(features)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            batch_size_current = int(targets.size(0))
            total_loss += float(loss.item()) * batch_size_current
            total_examples += batch_size_current
            global_step += 1
            progress_bar.set_postfix(loss=f"{loss.item():.4f}")

            if batch_loss_path is not None:
                append_csv_row(
                    batch_loss_path,
                    {
                        "epoch": epoch,
                        "batch": batch_index,
                        "global_step": global_step,
                        "loss": float(loss.item()),
                    },
                    fieldnames=["epoch", "batch", "global_step", "loss"],
                )

        evaluation = evaluate_classifier(
            classifier,
            test_feature_loader,
            device,
            criterion=criterion,
        )
        average_loss = total_loss / total_examples
        test_accuracy = float(evaluation["accuracy"])
        row = {
            "epoch": epoch,
            "linear_probe_loss": average_loss,
            "linear_probe_test_loss": evaluation["average_loss"],
            "linear_probe_test_accuracy": test_accuracy,
        }
        history.append(row)
        if metrics_path is not None:
            append_csv_row(
                metrics_path,
                row,
                fieldnames=list(row.keys()),
            )

        if test_accuracy > best_accuracy:
            best_accuracy = test_accuracy
            best_epoch = epoch
            best_state_dict = {key: value.detach().cpu() for key, value in classifier.state_dict().items()}
            checkpoint_payload = {
                "epoch": epoch,
                "classifier_state_dict": best_state_dict,
                "metrics": row,
                "representation_source": config.representation_source,
            }
            if hasattr(model_or_encoder, "state_dict"):
                checkpoint_payload["encoder_state_dict"] = model_or_encoder.state_dict()
            save_checkpoint(
                checkpoints_dir / "linear_probe_best.pt",
                checkpoint_payload,
            )

    if best_state_dict is None:
        raise RuntimeError("linear probe training did not produce a best checkpoint")
    classifier.load_state_dict(best_state_dict)
    final_evaluation = evaluate_classifier(classifier, test_feature_loader, device, criterion=criterion)
    predictions = final_evaluation["predictions"]
    targets = final_evaluation["targets"]
    num_classes = classifier.out_features
    default_class_names = tuple(str(index) for index in range(num_classes))
    resolved_class_names = class_names or default_class_names
    confusion_matrix = compute_confusion_matrix(predictions, targets, num_classes)
    per_class_metrics = compute_per_class_metrics(confusion_matrix, resolved_class_names)

    summary = {
        "best_test_accuracy": best_accuracy,
        "best_epoch": best_epoch,
        "representation_source": config.representation_source,
        "batch_size": config.batch_size,
        "feature_dim": classifier.in_features,
        "test_loss": final_evaluation["average_loss"],
        "per_class_metrics": per_class_metrics,
    }
    evaluation_details = {
        "predictions": predictions,
        "targets": targets,
        "confusion_matrix": confusion_matrix,
        "per_class_metrics": per_class_metrics,
        "train_features": train_features,
        "train_labels": train_labels,
        "test_features": test_features,
        "test_labels": test_labels,
    }
    return history, summary, evaluation_details
