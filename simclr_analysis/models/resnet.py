from __future__ import annotations

from torch import nn
from torchvision.models import resnet18


class CIFARResNet18Encoder(nn.Module):
    output_dim = 512

    def __init__(self) -> None:
        super().__init__()
        backbone = resnet18(weights=None)
        backbone.conv1 = nn.Conv2d(
            in_channels=3,
            out_channels=64,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        backbone.maxpool = nn.Identity()
        backbone.fc = nn.Identity()
        self.backbone = backbone

    def forward(self, images):
        return self.backbone(images)
