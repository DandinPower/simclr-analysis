from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class NTXentLoss(nn.Module):
    def __init__(self, temperature: float) -> None:
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.temperature = temperature

    def forward(self, projections_a: torch.Tensor, projections_b: torch.Tensor) -> torch.Tensor:
        if projections_a.shape != projections_b.shape:
            raise ValueError("Both projection batches must have the same shape.")
        if projections_a.size(0) < 2:
            raise ValueError("NT-Xent loss requires a batch size of at least 2.")

        batch_size = projections_a.size(0)
        normalized_a = F.normalize(projections_a, dim=1)
        normalized_b = F.normalize(projections_b, dim=1)
        normalized = torch.cat([normalized_a, normalized_b], dim=0)

        logits = torch.matmul(normalized, normalized.T) / self.temperature
        logits = logits.masked_fill(
            torch.eye(2 * batch_size, device=logits.device, dtype=torch.bool),
            float("-inf"),
        )

        targets = torch.cat(
            [
                torch.arange(batch_size, 2 * batch_size, device=logits.device),
                torch.arange(0, batch_size, device=logits.device),
            ]
        )
        return F.cross_entropy(logits, targets)
