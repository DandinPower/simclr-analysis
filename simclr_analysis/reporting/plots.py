from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision import datasets

from simclr_analysis.evaluation import project_features_to_2d, sample_feature_indices
from simclr_analysis.utils import ensure_directory


def save_line_plot(
    rows: list[dict[str, object]],
    x_key: str,
    series: list[tuple[str, str]],
    path: str | Path,
    *,
    title: str,
    ylabel: str,
) -> Path:
    destination = Path(path)
    ensure_directory(destination.parent)
    fig, axis = plt.subplots(figsize=(8, 4.5))
    x_values = [row[x_key] for row in rows]
    for key, label in series:
        y_values = [row[key] for row in rows if row.get(key) is not None]
        valid_x = [row[x_key] for row in rows if row.get(key) is not None]
        if not y_values:
            continue
        axis.plot(valid_x, y_values, marker="o", linewidth=2, label=label)
    axis.set_title(title)
    axis.set_xlabel(x_key.replace("_", " ").title())
    axis.set_ylabel(ylabel)
    axis.grid(True, alpha=0.3)
    if len(series) > 1:
        axis.legend()
    fig.tight_layout()
    fig.savefig(destination, dpi=180)
    plt.close(fig)
    return destination


def save_confusion_matrix_plot(
    confusion_matrix: torch.Tensor,
    class_names: tuple[str, ...],
    path: str | Path,
    *,
    title: str,
) -> Path:
    destination = Path(path)
    ensure_directory(destination.parent)
    matrix = confusion_matrix.numpy()
    fig, axis = plt.subplots(figsize=(8, 6))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set_title(title)
    axis.set_xlabel("Predicted class")
    axis.set_ylabel("True class")
    axis.set_xticks(range(len(class_names)))
    axis.set_yticks(range(len(class_names)))
    axis.set_xticklabels(class_names, rotation=45, ha="right")
    axis.set_yticklabels(class_names)
    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            axis.text(
                column_index,
                row_index,
                str(matrix[row_index, column_index]),
                ha="center",
                va="center",
                color="black",
                fontsize=8,
            )
    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(destination, dpi=180)
    plt.close(fig)
    return destination


def save_bar_chart(
    labels: list[str],
    values: list[float],
    path: str | Path,
    *,
    title: str,
    ylabel: str,
    rotation: int = 30,
) -> Path:
    destination = Path(path)
    ensure_directory(destination.parent)
    fig, axis = plt.subplots(figsize=(8, 4.5))
    positions = list(range(len(labels)))
    axis.bar(positions, values, color="#3B82F6")
    axis.set_title(title)
    axis.set_ylabel(ylabel)
    axis.set_xticks(positions)
    axis.set_xticklabels(labels, rotation=rotation, ha="right")
    axis.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(destination, dpi=180)
    plt.close(fig)
    return destination


def save_embedding_projection_plot(
    features: torch.Tensor,
    labels: torch.Tensor,
    class_names: tuple[str, ...],
    path: str | Path,
    *,
    title: str,
    max_examples: int,
    seed: int,
) -> Path:
    destination = Path(path)
    ensure_directory(destination.parent)
    indices = sample_feature_indices(int(features.size(0)), max_examples=max_examples, seed=seed)
    sampled_features = features[indices]
    sampled_labels = labels[indices]
    projected = project_features_to_2d(sampled_features).numpy()

    fig, axis = plt.subplots(figsize=(7, 5.5))
    for class_index, class_name in enumerate(class_names):
        mask = sampled_labels.numpy() == class_index
        if not np.any(mask):
            continue
        axis.scatter(
            projected[mask, 0],
            projected[mask, 1],
            s=12,
            alpha=0.65,
            label=class_name,
        )
    axis.set_title(title)
    axis.set_xlabel("PC1")
    axis.set_ylabel("PC2")
    axis.grid(True, alpha=0.2)
    axis.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(destination, dpi=180)
    plt.close(fig)
    return destination


def save_augmentation_preview(
    dataset: datasets.VisionDataset,
    transform,
    path: str | Path,
    *,
    title: str,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
    num_samples: int,
) -> Path:
    destination = Path(path)
    ensure_directory(destination.parent)
    fig, axes = plt.subplots(2, max(1, num_samples // 2), figsize=(10, 4))
    axes_array = np.atleast_1d(axes).reshape(2, -1)
    for axis in axes_array.flat:
        axis.axis("off")

    for index in range(min(num_samples, len(dataset), axes_array.size)):
        image, _ = dataset[index]
        augmented = transform(image)
        augmented = augmented.permute(1, 2, 0).numpy()
        augmented = np.clip((augmented * np.array(std)) + np.array(mean), 0.0, 1.0)
        axis = axes_array.flat[index]
        axis.imshow(augmented)
        axis.set_title(f"Sample {index + 1}", fontsize=9)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(destination, dpi=180)
    plt.close(fig)
    return destination
