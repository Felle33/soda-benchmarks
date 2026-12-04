"""A small residual network: two convolutions, a shortcut, pooling and a classifier.

It uses every engine of the reusable mode (convolution, addition, GEMM) and the
CPU operations, in a few seconds of compilation.
"""

from __future__ import annotations

import torch
from torch import nn


class Residual(nn.Module):
    def __init__(self, **dims: int) -> None:
        super().__init__()
        torch.manual_seed(19)
        self.first = nn.Conv2d(3, 4, 3, padding=1)
        self.second = nn.Conv2d(4, 4, 3, padding=1)
        self.shortcut = nn.Conv2d(3, 4, 1)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(4, 7)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.second(torch.relu(self.first(x)))
        y = torch.relu(y + self.shortcut(x))
        return self.classifier(self.pool(y).flatten(1))


def init_array(batch: int, height: int, width: int, dtype: torch.dtype = torch.float32) -> tuple[torch.Tensor]:
    """Return the input image, seeded."""
    generator = torch.Generator().manual_seed(1)
    return (torch.randn(batch, 3, height, width, generator=generator, dtype=dtype),)
