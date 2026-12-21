import math

import pytest
import torch

from microlm.layers import LayerNorm, RMSNorm, SwiGLU


@pytest.mark.parametrize("norm_type", [RMSNorm, LayerNorm])
def test_norm_zero_and_affine_values(norm_type):
    norm = norm_type(2)
    zero = torch.zeros(1, 1, 2)
    torch.testing.assert_close(norm(zero), zero)
    x = torch.tensor([[[1.0, 3.0]]])
    with torch.no_grad():
        norm.weight.copy_(torch.tensor([2.0, 3.0]))
        if norm_type is LayerNorm:
            norm.bias.fill_(0.5)
            expected = torch.tensor([[[-2.0, 3.0]]]) / math.sqrt(1 + 1e-5) + 0.5
        else:
            expected = torch.tensor([[[2.0, 9.0]]]) / math.sqrt(5 + 1e-5)
    torch.testing.assert_close(norm(x), expected)


def test_swiglu_applies_silu_only_to_gate():
    layer = SwiGLU(2, 3)
    with torch.no_grad():
        layer.gate.weight.copy_(torch.tensor([[1., 0.], [0., 1.], [0., 0.]]))
        layer.up.weight.copy_(torch.tensor([[0., 1.], [1., 0.], [1., 1.]]))
        layer.down.weight.copy_(torch.tensor([[1., 0., 1.], [0., 1., 1.]]))
    x = torch.tensor([[[1.0, -2.0]]])
    expected = torch.tensor([[[-2 / (1 + math.exp(-1)), -2 / (1 + math.exp(2))]]])
    torch.testing.assert_close(layer(x), expected)
