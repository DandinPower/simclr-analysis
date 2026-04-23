from __future__ import annotations

from torch import nn


class SupervisedClassifier(nn.Module):
    def __init__(self, encoder: nn.Module, num_classes: int) -> None:
        super().__init__()
        self.encoder = encoder
        self.feature_dim = int(getattr(encoder, "output_dim"))
        self.classifier = nn.Linear(self.feature_dim, num_classes)

    def forward(self, images):
        representations = self.encoder(images)
        logits = self.classifier(representations)
        return logits
