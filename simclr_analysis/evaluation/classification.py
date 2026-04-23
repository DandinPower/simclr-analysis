from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import DataLoader


@torch.no_grad()
def evaluate_classifier(
    classifier: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    criterion: nn.Module | None = None,
) -> dict[str, object]:
    classifier.eval()
    total_correct = 0
    total_examples = 0
    total_loss = 0.0
    all_predictions = []
    all_targets = []

    for features, targets in loader:
        features = features.to(device, non_blocking=device.type == "cuda")
        targets = targets.to(device, non_blocking=device.type == "cuda")
        logits = classifier(features)
        if criterion is not None:
            total_loss += float(criterion(logits, targets).item()) * int(targets.size(0))
        predictions = logits.argmax(dim=1)
        total_correct += int((predictions == targets).sum().item())
        total_examples += int(targets.size(0))
        all_predictions.append(predictions.cpu())
        all_targets.append(targets.cpu())

    average_loss = None
    if criterion is not None and total_examples:
        average_loss = total_loss / total_examples
    return {
        "accuracy": 100.0 * total_correct / total_examples,
        "average_loss": average_loss,
        "predictions": torch.cat(all_predictions, dim=0),
        "targets": torch.cat(all_targets, dim=0),
    }


def compute_confusion_matrix(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
) -> torch.Tensor:
    confusion = torch.zeros(num_classes, num_classes, dtype=torch.int64)
    for predicted, target in zip(predictions.tolist(), targets.tolist(), strict=True):
        confusion[target, predicted] += 1
    return confusion


def compute_per_class_metrics(
    confusion_matrix: torch.Tensor,
    class_names: tuple[str, ...],
) -> list[dict[str, object]]:
    rows = []
    for class_index, class_name in enumerate(class_names):
        true_positives = int(confusion_matrix[class_index, class_index].item())
        total_examples = int(confusion_matrix[class_index].sum().item())
        accuracy = 0.0 if total_examples == 0 else 100.0 * true_positives / total_examples
        rows.append(
            {
                "class_index": class_index,
                "class_name": class_name,
                "correct": true_positives,
                "total": total_examples,
                "accuracy": accuracy,
            }
        )
    return rows
