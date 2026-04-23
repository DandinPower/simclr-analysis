from __future__ import annotations

from torch import nn

from simclr_analysis.config import validate_representation_source


class ProjectionHead(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, representations):
        return self.layers(representations)


class SimCLRModel(nn.Module):
    def __init__(
        self,
        encoder: nn.Module,
        hidden_dim: int,
        projection_dim: int,
        *,
        use_projector: bool = True,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.feature_dim = int(getattr(encoder, "output_dim"))
        self.projector = None
        self.projection_dim = self.feature_dim
        if use_projector:
            self.projector = ProjectionHead(self.feature_dim, hidden_dim, projection_dim)
            self.projection_dim = projection_dim

    def encode(self, images):
        return self.encoder(images)

    def project(self, representations):
        if self.projector is None:
            return representations
        return self.projector(representations)

    def get_representations(self, images, source: str = "encoder"):
        validate_representation_source(source)
        representations = self.encode(images)
        if source == "encoder":
            return representations
        if self.projector is None:
            raise ValueError("projector representations were requested, but the model has no projector.")
        return self.project(representations)

    def forward(self, images):
        representations = self.encode(images)
        projections = self.project(representations)
        return representations, projections
