import math

import pytest
import torch

from microlm.attention import CausalAttention, RoPE
from microlm.config import ModelConfig


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_rope_adjacent_pairs_and_frequencies(dtype):
    rope = RoPE(head_dim=4, context_length=4)
    x = torch.tensor([1., 0., 0., 1.], dtype=dtype).expand(2, 3, 2, 4)
    rotated = rope(x)
    assert rotated.shape == x.shape
    torch.testing.assert_close(rotated[:, :, 0], x[:, :, 0])
    expected = torch.tensor(
        [math.cos(1), math.sin(1), -math.sin(0.01), math.cos(0.01)], dtype=dtype
    )
    torch.testing.assert_close(rotated[:, :, 1], expected.expand(2, 3, 4))


def test_two_token_attention_by_hand():
    config = ModelConfig(d_model=2, n_heads=1, context_length=2)
    attention = CausalAttention(config)
    with torch.no_grad():
        for projection in (attention.q, attention.k, attention.v, attention.out):
            projection.weight.copy_(torch.eye(2))
    x = torch.eye(2).unsqueeze(0)
    # Query 1 rotates to (-sin(1), cos(1)). Its dots with keys 0 and 1
    # are -sin(1) and 1. Values remain the original basis vectors.
    p = 1 / (1 + math.exp((1 + math.sin(1)) / math.sqrt(2)))
    expected = torch.tensor([[[1., 0.], [p, 1 - p]]])
    torch.testing.assert_close(attention(x), expected)
