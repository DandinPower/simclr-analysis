from __future__ import annotations

import torch
from tqdm.auto import tqdm

from simclr_analysis.evaluation.features import extract_features


@torch.no_grad()
def compute_knn_accuracy(
    model_or_encoder,
    train_loader,
    test_loader,
    device: torch.device,
    k: int,
    *,
    chunk_size: int = 1024,
    representation_source: str = "encoder",
) -> float:
    train_features, train_labels = extract_features(
        model_or_encoder,
        train_loader,
        device,
        normalize=True,
        description="Extract train features",
        representation_source=representation_source,
    )
    test_features, test_labels = extract_features(
        model_or_encoder,
        test_loader,
        device,
        normalize=True,
        description="Extract test features",
        representation_source=representation_source,
    )

    train_features = train_features.to(device)
    train_labels = train_labels.to(device)
    effective_k = min(k, train_features.size(0))
    num_classes = int(train_labels.max().item() + 1)

    total_correct = 0
    total_examples = int(test_labels.size(0))
    for start_index in tqdm(
        range(0, total_examples, chunk_size),
        desc="kNN evaluation",
        leave=False,
    ):
        end_index = min(start_index + chunk_size, total_examples)
        batch_features = test_features[start_index:end_index].to(device)
        batch_labels = test_labels[start_index:end_index].to(device)

        similarities = torch.matmul(batch_features, train_features.T)
        neighbor_similarities, neighbor_indices = similarities.topk(effective_k, dim=1)
        neighbor_labels = train_labels[neighbor_indices]

        votes = torch.zeros(batch_features.size(0), num_classes, device=device)
        votes.scatter_add_(
            1,
            neighbor_labels,
            torch.ones_like(neighbor_labels, dtype=votes.dtype),
        )

        similarity_tiebreaker = torch.zeros_like(votes)
        similarity_tiebreaker.scatter_add_(1, neighbor_labels, neighbor_similarities)
        predictions = (votes * (effective_k + 1.0) + similarity_tiebreaker).argmax(dim=1)
        total_correct += int((predictions == batch_labels).sum().item())

    return 100.0 * total_correct / total_examples
