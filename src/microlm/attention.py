"""Explicit causal multi-head attention with rotary positions (Su et al., 2021)."""

import math

import torch
from torch import Tensor, nn

from .config import ModelConfig


class RoPE(nn.Module):
    """Rotate adjacent feature pairs of a [batch, heads, time, head_dim] tensor."""

    def __init__(self, head_dim: int, context_length: int):
        super().__init__()
        pair_indices = torch.arange(0, head_dim, 2, dtype=torch.float32)
        inv_freq = 10000.0 ** (-pair_indices / head_dim)
        positions = torch.arange(context_length, dtype=torch.float32)
        angles = torch.outer(positions, inv_freq)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        length = x.size(-2)
        cos = self.cos[:length].to(dtype=x.dtype)
        sin = self.sin[:length].to(dtype=x.dtype)
        even, odd = x[..., 0::2], x[..., 1::2]
        pairs = torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1)
        return pairs.flatten(-2)


class CausalAttention(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        width = config.d_model
        self.n_heads = config.n_heads
        self.head_dim = config.head_dim
        self.q = nn.Linear(width, width, bias=False)
        self.k = nn.Linear(width, width, bias=False)
        self.v = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.rope = RoPE(self.head_dim, config.context_length)
        positions = torch.arange(config.context_length)
        future = positions[None, :] > positions[:, None]
        self.register_buffer("future", future, persistent=False)

    def _split_heads(self, x: Tensor) -> Tensor:
        batch, length, _ = x.shape
        return x.reshape(batch, length, self.n_heads, self.head_dim).transpose(1, 2)

    def forward(self, x: Tensor) -> Tensor:
        length = x.size(1)
        q = self.rope(self._split_heads(self.q(x)))
        k = self.rope(self._split_heads(self.k(x)))
        v = self._split_heads(self.v(x))

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(self.future[:length, :length], -torch.inf)
        mixed = scores.softmax(dim=-1) @ v
        return self.out(mixed.transpose(1, 2).flatten(-2))
