import pytest

from microlm.config import ModelConfig


@pytest.mark.parametrize("kwargs", [
    {"d_model": 0}, {"n_layers": -1}, {"ffn_dim": 0}, {"n_heads": 0},
    {"n_layers": True}, {"n_heads": 4.0},
    {"d_model": 10, "n_heads": 4},  # Not divisible
    {"d_model": 12, "n_heads": 4},  # Odd head dimension
    {"vocab_size": 2}, {"vocab_size": 2049},
    {"context_length": 0}, {"context_length": 129}, {"norm": "unknown"},
])
def test_reject_invalid_model_config(kwargs):
    with pytest.raises(ValueError):
        ModelConfig(**kwargs)


def test_baseline_and_vocabulary_override():
    assert ModelConfig.preset("small") == ModelConfig()
    assert ModelConfig.preset("micro", vocab_size=123).vocab_size == 123
    with pytest.raises(ValueError):
        ModelConfig.preset("large")
