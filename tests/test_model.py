from dataclasses import replace
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

from microlm.config import ModelConfig
from microlm.model import MicroLM


TINY = ModelConfig(
    vocab_size=17, context_length=5, d_model=16, n_layers=2, n_heads=4, ffn_dim=32
)


def tiny_model(norm="rms"):
    torch.manual_seed(42)
    return MicroLM(replace(TINY, norm=norm))


@pytest.mark.parametrize("size,norm,count", [
    ("micro", "rms", 664_192),
    ("small", "rms", 2_164_416),
    ("medium", "rms", 3_737_856),
    ("small", "layer", 2_166_144),
])
def test_preset_parameter_counts(size, norm, count):
    # Count actual parameter shapes without allocating full-sized weights.
    with torch.device("meta"):
        model = MicroLM(ModelConfig.preset(size, norm=norm))
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == count


def test_shared_initialization_and_norm_ablation():
    baseline = dict(tiny_model().named_parameters())
    variant = dict(tiny_model("layer").named_parameters())
    biases = variant.keys() - baseline.keys()
    assert len(biases) == 2 * TINY.n_layers + 1
    for name in biases:
        assert name.endswith(".bias")
        torch.testing.assert_close(variant[name], torch.zeros(TINY.d_model))
    for name, value in baseline.items():
        assert torch.equal(variant[name], value)
        if value.ndim == 1:
            torch.testing.assert_close(value, torch.ones(TINY.d_model))
    matrices = torch.cat([v.flatten() for v in baseline.values() if v.ndim == 2])
    assert abs(matrices.mean().item()) < 0.002
    assert matrices.std().item() == pytest.approx(0.02, abs=0.001)


@pytest.mark.parametrize("norm,count", [("rms", 5_472), ("layer", 5_552)])
def test_logits_tying_and_gradients(norm, count):
    model = tiny_model(norm)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == count
    tokens = torch.tensor([[0, 2, 3], [16, 1, 2]])
    with patch.object(F, "linear", wraps=F.linear) as linear:
        logits = model(tokens)
        assert linear.call_args.args[1] is model.embedding.weight
    assert logits.shape == (2, 3, 17)
    assert torch.isfinite(logits).all()
    logits.square().mean().backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name


def test_zero_branch_outputs_preserve_the_residual():
    block = tiny_model().blocks[0]
    with torch.no_grad():
        block.attention.out.weight.zero_()
        block.ffn.down.weight.zero_()
        x = torch.arange(32, dtype=torch.float32).reshape(1, 2, 16)
        torch.testing.assert_close(block(x), x)


def test_prefix_invariant_to_future_tokens_and_batch_neighbors():
    model = tiny_model().eval()
    tokens = torch.tensor([[0, 1, 2, 3, 4], [0, 1, 2, 7, 6]])
    with torch.no_grad():
        logits = model(tokens)
        prefix = model(tokens[:1, :3])
    torch.testing.assert_close(logits[:, :3], prefix.expand(2, 3, 17))
    assert not torch.equal(logits[0, 3:], logits[1, 3:])


@pytest.mark.parametrize("shape", [(2,), (2, 1, 1), (1, 0), (1, 6)])
def test_invalid_input_shape(shape):
    with pytest.raises(ValueError):
        tiny_model()(torch.zeros(shape, dtype=torch.long))
