"""Model dimensions for the three planned equal-token comparisons."""

from dataclasses import dataclass
from typing import Literal, Self


Norm = Literal["rms", "layer"]


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 2048
    context_length: int = 128
    d_model: int = 192
    n_layers: int = 4
    ffn_dim: int = 512
    n_heads: int = 4
    norm: Norm = "rms"

    def __post_init__(self) -> None:
        for field in ("vocab_size", "context_length", "d_model", "n_layers",
                      "ffn_dim", "n_heads"):
            value = getattr(self, field)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{field} must be a positive integer")
        if not 3 <= self.vocab_size <= 2048:
            raise ValueError("vocab_size must include BOS, EOS and UNK and be <= 2048")
        if self.context_length > 128:
            raise ValueError("context_length exceeds the v0.1 limit of 128")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if self.head_dim % 2:
            raise ValueError("RoPE needs an even head dimension")
        if self.norm not in ("rms", "layer"):
            raise ValueError("norm must be 'rms' or 'layer'")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @classmethod
    def preset(cls, size: str, *, vocab_size: int = 2048, norm: Norm = "rms") -> Self:
        dimensions = {
            "micro": (128, 2, 352),
            "small": (192, 4, 512),
            "medium": (256, 4, 704),
        }
        if size not in dimensions:
            raise ValueError(f"unknown model size {size!r}")
        width, depth, hidden = dimensions[size]
        return cls(
            vocab_size=vocab_size, d_model=width, n_layers=depth, ffn_dim=hidden,
            norm=norm,
        )
