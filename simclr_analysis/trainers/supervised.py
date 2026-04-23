from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from tqdm.auto import tqdm

from simclr_analysis.config import SupervisedConfig
from simclr_analysis.evaluation.classification import (
    compute_confusion_matrix,
    compute_per_class_metrics,
    evaluate_classifier,
)
from simclr_analysis.utils import append_csv_row, save_checkpoint


def train_supervised(
    model,
    train_loader,
    test_loader,
    config: SupervisedConfig,
    device: torch.device,
    checkpoints_dir: Path,
    *,
    metrics_path: Path | None = None,
    batch_loss_path: Path | None = None,
    class_names: tuple[str, ...] | None = None,
):
    optimizer = torch.optim.Adam(
        model.parameters(),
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
        model.train()
        total_loss = 0.0
        total_correct = 0
        total_examples = 0
        progress_bar = tqdm(
            train_loader,
            desc=f"Supervised epoch {epoch}/{config.epochs}",
            leave=False,
        )

        for batch_index, (images, targets) in enumerate(progress_bar, start=1):
            images = images.to(device, non_blocking=device.type == "cuda")
            targets = targets.to(device, non_blocking=device.type == "cuda")

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            predictions = logits.argmax(dim=1)
            batch_size = int(targets.size(0))
            total_loss += float(loss.item()) * batch_size
            total_correct += int((predictions == targets).sum().item())
            total_examples += batch_size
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

        evaluation = evaluate_classifier(model, test_loader, device, criterion=criterion)
        row = {
            "epoch": epoch,
            "train_loss": total_loss / total_examples,
            "train_accuracy": 100.0 * total_correct / total_examples,
            "test_loss": evaluation["average_loss"],
            "test_accuracy": float(evaluation["accuracy"]),
        }
        history.append(row)
        if metrics_path is not None:
            append_csv_row(
                metrics_path,
                row,
                fieldnames=list(row.keys()),
            )

        if row["test_accuracy"] > best_accuracy:
            best_accuracy = row["test_accuracy"]
            best_epoch = epoch
            best_state_dict = {key: value.detach().cpu() for key, value in model.state_dict().items()}
            save_checkpoint(
                checkpoints_dir / "supervised_best.pt",
                {
                    "epoch": epoch,
                    "model_state_dict": best_state_dict,
                    "encoder_state_dict": model.encoder.state_dict(),
                    "metrics": row,
                },
            )

    if best_state_dict is None:
        raise RuntimeError("supervised training did not produce a best checkpoint")
    model.load_state_dict(best_state_dict)
    final_evaluation = evaluate_classifier(model, test_loader, device, criterion=criterion)
    predictions = final_evaluation["predictions"]
    targets = final_evaluation["targets"]
    num_classes = model.classifier.out_features
    default_class_names = tuple(str(index) for index in range(num_classes))
    resolved_class_names = class_names or default_class_names
    confusion_matrix = compute_confusion_matrix(predictions, targets, num_classes)
    per_class_metrics = compute_per_class_metrics(confusion_matrix, resolved_class_names)

    summary = {
        "best_test_accuracy": best_accuracy,
        "best_epoch": best_epoch,
        "test_loss": final_evaluation["average_loss"],
        "per_class_metrics": per_class_metrics,
    }
    evaluation_details = {
        "predictions": predictions,
        "targets": targets,
        "confusion_matrix": confusion_matrix,
        "per_class_metrics": per_class_metrics,
    }
    save_checkpoint(
        checkpoints_dir / "supervised_last.pt",
        {
            "epoch": config.epochs,
            "model_state_dict": model.state_dict(),
            "encoder_state_dict": model.encoder.state_dict(),
            "metrics": history[-1],
        },
    )
    return history, summary, evaluation_details
