"""RMSNorm (Zhang & Sennrich, 2019), affine LayerNorm and SwiGLU (Shazeer, 2020)."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


EPS = 1e-5  # Shared across both normalization variants.


class RMSNorm(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x: Tensor) -> Tensor:
        inv_rms = torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + EPS)
        return x * inv_rms * self.weight


class LayerNorm(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.bias = nn.Parameter(torch.zeros(width))

    def forward(self, x: Tensor) -> Tensor:
        centered = x - x.mean(dim=-1, keepdim=True)
        inv_std = torch.rsqrt(centered.square().mean(dim=-1, keepdim=True) + EPS)
        return centered * inv_std * self.weight + self.bias


class SwiGLU(nn.Module):
    def __init__(self, width: int, hidden: int):
        super().__init__()
        self.gate = nn.Linear(width, hidden, bias=False)
        self.up = nn.Linear(width, hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))
