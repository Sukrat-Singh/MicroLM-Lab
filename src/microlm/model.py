"""Pre-norm causal decoder inspired by LLaMA (Touvron et al., 2023)."""

from torch import Tensor, nn
from torch.nn import functional as F

from .attention import CausalAttention
from .config import ModelConfig
from .layers import LayerNorm, RMSNorm, SwiGLU


def _norm(config: ModelConfig) -> nn.Module:
    norm = RMSNorm if config.norm == "rms" else LayerNorm
    return norm(config.d_model)


class DecoderBlock(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.attn_norm = _norm(config)
        self.attention = CausalAttention(config)
        self.ffn_norm = _norm(config)
        self.ffn = SwiGLU(config.d_model, config.ffn_dim)

    def forward(self, x: Tensor) -> Tensor:
        h = x + self.attention(self.attn_norm(x))
        return h + self.ffn(self.ffn_norm(h))


class MicroLM(nn.Module):
    """Map token IDs [B,T] to unnormalized next-token logits [B,T,V]."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList(DecoderBlock(config) for _ in range(config.n_layers))
        self.final_norm = _norm(config)
        for module in self.modules():
            if isinstance(module, (nn.Embedding, nn.Linear)):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, tokens: Tensor) -> Tensor:
        if tokens.ndim != 2 or not 1 <= tokens.size(1) <= self.config.context_length:
            raise ValueError("expected token IDs [B,T] with 1 <= T <= context_length")
        x = self.embedding(tokens)
        for block in self.blocks:
            x = block(x)
        # Reuse the exact embedding parameter for the output projection.
        return F.linear(self.final_norm(x), self.embedding.weight)
