import math

import pytest
import torch
from torch import nn

from microlm.config import ModelConfig
from microlm.evaluate import evaluate, sample


class Table(nn.Module):
    """From each ID, give the next cyclic ID probability 1/2, the others 1/4."""

    def __init__(self):
        super().__init__()
        self.config = ModelConfig(vocab_size=3, context_length=2)
        self.logits = nn.Parameter(torch.eye(3).roll(1, dims=1) * math.log(2))

    def forward(self, x):
        assert not self.training and not torch.is_grad_enabled()
        assert x.size(1) <= self.config.context_length
        return self.logits[x]


def test_weighted_next_token_loss_and_no_mutation():
    model = Table()
    before = model.logits.detach().clone()
    model.logits.grad = torch.ones_like(before)
    # Four cyclic transitions in the first batch, two repeats in the last.
    windows = torch.tensor([[0, 1, 2], [1, 2, 0], [2, 2, 2]])
    expected = (4 * math.log(2) + 2 * math.log(4)) / 6
    scores = evaluate(model, windows, batch_size=2, device="cpu")
    assert scores["tokens"] == 6
    assert scores["loss"] == pytest.approx(expected)
    assert scores["perplexity"] == pytest.approx(math.exp(expected))
    assert model.training and torch.equal(model.logits, before)
    assert torch.equal(model.logits.grad, torch.ones_like(before))


def test_empty_windows_and_restoration_on_error():
    model = Table()
    with pytest.raises(ValueError):
        evaluate(model, torch.empty(0, 3, dtype=torch.long), 1, "cpu")
    with pytest.raises(IndexError):
        evaluate(model, torch.tensor([[3, 0]]), 1, "cpu")
    assert model.training


def test_sample_top_k_eos_context_and_cap():
    model = Table().eval()
    settings = dict(top_k=1, seed=42, temperature=0.5, eos_id=0)
    assert sample(model, [0], max_new_tokens=5, **settings) == [1, 2, 0]
    assert sample(model, [0], max_new_tokens=2, **settings) == [1, 2]
    assert not model.training


def test_sample_isolated_rng_and_validation():
    model = Table()
    settings = dict(top_k=None, seed=42, temperature=1.0, eos_id=2, max_new_tokens=4)
    before = torch.get_rng_state()
    assert sample(model, [0], **settings) == sample(model, [0], **settings)
    assert torch.equal(before, torch.get_rng_state()) and model.training
    for invalid in ({"top_k": 4}, {"temperature": 0.0}, {"max_new_tokens": -1}):
        with pytest.raises(ValueError):
            sample(model, [0], **(settings | invalid))
