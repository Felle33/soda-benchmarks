"""torchvision's squeezenet1_1 with seeded random weights, in inference mode.

The weights are random but fixed, so the generated hardware, the parameters and
the reference output are the same on every run.
"""

from __future__ import annotations

import torch
import torchvision
from torch import nn


class SqueezeNet1_1(nn.Module):
    def __init__(self, **dims: int) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.net = torchvision.models.squeezenet1_1(weights=None).eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def init_array(batch: int, height: int, width: int, dtype: torch.dtype = torch.float32) -> tuple[torch.Tensor]:
    """Return the input image, seeded."""
    generator = torch.Generator().manual_seed(1)
    return (torch.randn(batch, 3, height, width, generator=generator, dtype=dtype),)
