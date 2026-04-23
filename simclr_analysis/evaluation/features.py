from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import nn
from torch.nn import functional as F
from tqdm.auto import tqdm

from simclr_analysis.config import validate_representation_source


class RepresentationExtractor(nn.Module):
    def __init__(self, model_or_encoder, representation_source: str) -> None:
        super().__init__()
        self.model_or_encoder = model_or_encoder
        self.representation_source = validate_representation_source(representation_source)

    def forward(self, images):
        model = self.model_or_encoder
        if hasattr(model, "get_representations"):
            return model.get_representations(images, source=self.representation_source)
        if self.representation_source != "encoder":
            raise ValueError(
                "projector representations require a model that exposes get_representations()."
            )
        if hasattr(model, "encoder") and not _is_encoder_like(model):
            return model.encoder(images)
        return model(images)


def _is_encoder_like(module) -> bool:
    return hasattr(module, "output_dim") and not hasattr(module, "classifier")


def infer_representation_dim(model_or_encoder, representation_source: str) -> int:
    source = validate_representation_source(representation_source)
    if source == "encoder":
        if hasattr(model_or_encoder, "feature_dim"):
            return int(model_or_encoder.feature_dim)
        if hasattr(model_or_encoder, "output_dim"):
            return int(model_or_encoder.output_dim)
        if hasattr(model_or_encoder, "encoder") and hasattr(model_or_encoder.encoder, "output_dim"):
            return int(model_or_encoder.encoder.output_dim)
    if source == "projector":
        if hasattr(model_or_encoder, "projection_dim"):
            return int(model_or_encoder.projection_dim)
        raise ValueError("projector representations require projection_dim on the model.")
    raise ValueError("Unable to infer representation dimensionality.")


@torch.no_grad()
def extract_features(
    model_or_encoder,
    loader,
    device: torch.device,
    *,
    normalize: bool,
    description: str,
    representation_source: str = "encoder",
):
    extractor = RepresentationExtractor(model_or_encoder, representation_source).to(device)
    extractor.eval()
    features = []
    labels = []

    for images, targets in tqdm(loader, desc=description, leave=False):
        images = images.to(device, non_blocking=device.type == "cuda")
        embeddings = extractor(images)
        if normalize:
            embeddings = F.normalize(embeddings, dim=1)
        features.append(embeddings.cpu())
        labels.append(targets.cpu())

    return torch.cat(features, dim=0), torch.cat(labels, dim=0)


def sample_feature_indices(num_examples: int, max_examples: int, seed: int) -> torch.Tensor:
    if num_examples <= max_examples:
        return torch.arange(num_examples)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return torch.randperm(num_examples, generator=generator)[:max_examples]


def project_features_to_2d(features: torch.Tensor) -> torch.Tensor:
    if features.ndim != 2:
        raise ValueError("features must be a 2D tensor.")
    centered = features - features.mean(dim=0, keepdim=True)
    if centered.size(0) == 1:
        return torch.zeros(centered.size(0), 2, dtype=centered.dtype)
    _, _, vh = torch.linalg.svd(centered, full_matrices=False)
    components = vh[:2]
    projected = centered @ components.T
    if projected.size(1) == 1:
        zeros = torch.zeros(projected.size(0), 1, dtype=projected.dtype)
        projected = torch.cat([projected, zeros], dim=1)
    return projected[:, :2]
