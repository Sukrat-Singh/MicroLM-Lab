"""Standalone Gate 1 CPU checks. Run in the approved Colab runtime only."""

import json
import math
import sys
import traceback
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from microlm.attention import CausalAttention, RoPE
from microlm.config import ModelConfig
from microlm.layers import LayerNorm, RMSNorm, SwiGLU
from microlm.model import MicroLM


SEED = 42
ATOL = 1e-6
NORMS = ("rms", "layer")


def tiny(norm):
    torch.manual_seed(SEED)
    config = ModelConfig(vocab_size=17, context_length=5, d_model=16,
                         n_layers=2, n_heads=4, ffn_dim=32, norm=norm)
    return MicroLM(config).eval()


def tokens():
    # Five inputs per row plus one extra token for the shifted targets.
    return torch.tensor([[2, 7, 1, 4, 6, 8], [3, 9, 0, 11, 5, 16]])


@torch.no_grad()
def parameter_counts(checks):
    for size, norm, expected in (
        ("micro", "rms", 664_192), ("small", "rms", 2_164_416),
        ("medium", "rms", 3_737_856), ("small", "layer", 2_166_144),
    ):
        model = MicroLM(ModelConfig.preset(size, norm=norm))
        cpu = all(p.device.type == "cpu" for p in model.parameters())
        actual = sum(p.numel() for p in model.parameters() if p.requires_grad)
        checks[f"{size}_{norm}"] = {
            "actual": actual, "expected": expected, "cpu": cpu,
            "passed": cpu and actual == expected,
        }
        del model

    for norm in NORMS:
        model = tiny(norm)
        with patch.object(F, "linear", wraps=F.linear) as linear:
            logits = model(tokens()[:, :-1])
            hidden, weight = linear.call_args.args[:2]
            tied = weight is model.embedding.weight
            error = (logits - hidden @ model.embedding.weight.T).abs().max().item()
        checks[f"tiny_{norm}_tying"] = {
            "same_parameter": tied, "projection_max_abs_error": error,
            "atol": ATOL, "passed": tied and error <= ATOL,
        }


@torch.no_grad()
def causal_isolation(checks):
    x = tokens()[:, :-1]
    for norm in NORMS:
        model = tiny(norm)
        reference = model(x)
        for split in range(1, x.size(1)):
            changed = x.clone()
            changed[:, split:] = (changed[:, split:] + 1) % model.config.vocab_size
            delta = (reference - model(changed)).abs()
            prefix = delta[:, :split].max().item()
            trimmed = (reference[:, :split] - model(x[:, :split])).abs().max().item()
            suffix = delta[:, split:].max().item()
            checks[f"{norm}_prefix_{split}"] = {
                "prefix_max_abs_delta": prefix, "trimmed_max_abs_delta": trimmed,
                "suffix_max_abs_delta": suffix, "atol": ATOL,
                "passed": prefix <= ATOL and trimmed <= ATOL and ATOL < suffix < math.inf,
            }


@torch.no_grad()
def numerical_checks(checks):
    def compare(name, result, expected):
        target = torch.tensor(expected)
        shape_ok = result.shape == target.shape
        error = (result - target).abs().max().item() if shape_ok else None
        checks[name] = {
            "shape": list(result.shape), "expected_shape": list(target.shape),
            "actual": result.tolist(), "expected": expected,
            "max_abs_error": error, "atol": 2e-6,
            "passed": shape_ok and error <= 2e-6,
        }

    x = torch.tensor([[-2., 4.]])
    rms, layer = RMSNorm(2), LayerNorm(2)
    rms.weight.copy_(torch.tensor([2., 0.5]))
    layer.weight.copy_(rms.weight)
    layer.bias.fill_(0.25)
    r, s = math.sqrt(10 + 1e-5), math.sqrt(9 + 1e-5)
    compare("RMSNorm", rms(x), [[-4 / r, 2 / r]])
    compare("LayerNorm", layer(x), [[-6 / s + 0.25, 1.5 / s + 0.25]])

    # At position two, the angles for head dimension four are 2 and 0.02.
    pairs = torch.tensor([1., 0., 0., -1.]).expand(1, 1, 3, 4)
    rotated = RoPE(4, 3)(pairs)
    compare("RoPE", rotated, [[[
        [math.cos(i), math.sin(i), math.sin(i / 100), -math.cos(i / 100)]
        for i in range(3)
    ]]])

    attention = CausalAttention(ModelConfig(d_model=4, n_heads=2, context_length=2))
    for proj in (attention.q, attention.k, attention.v, attention.out):
        proj.weight.copy_(torch.eye(4))
    inputs = torch.tensor([[[1., 0., 0., 1.], [0., 1., 1., 0.]]])
    # The second query has cross-token dot products -sin(1), +sin(1).
    p, q = [1 / (1 + math.exp((1 - dot) / math.sqrt(2)))
            for dot in (-math.sin(1), math.sin(1))]
    compare("attention", attention(inputs), [[[1., 0., 0., 1.], [p, 1-p, 1-q, q]]])

    ffn = SwiGLU(2, 2)
    ffn.gate.weight.copy_(torch.eye(2))
    ffn.up.weight.copy_(torch.tensor([[0., 1.], [1., 0.]]))
    ffn.down.weight.copy_(torch.tensor([[1., 1.], [1., -1.]]))
    a, b = -8 / (1 + math.exp(2)), -8 / (1 + math.exp(-4))
    compare("SwiGLU", ffn(x), [[a + b, a - b]])

    for norm in NORMS:
        logits = tiny(norm)(tokens()[:, :-1])
        finite = torch.isfinite(logits).all().item()
        checks[f"decoder_{norm}"] = {
            "shape": list(logits.shape), "finite": finite,
            "passed": logits.shape == (2, 5, 17) and finite,
        }


def gradient_checks(checks):
    batch = tokens()
    for norm in NORMS:
        model = tiny(norm)
        logits = model(batch[:, :-1])
        loss = F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].reshape(-1))
        loss.backward()
        norms = {}
        for name, p in model.named_parameters():
            if p.requires_grad:
                grad = p.grad
                norms[name] = (grad.double().norm().item() if grad is not None
                               and torch.isfinite(grad).all() else None)
        complete = None not in norms.values()
        total = math.hypot(*norms.values()) if complete else None
        checks[norm] = {
            "shifted_ce": loss.item(), "target_tokens": batch[:, 1:].numel(),
            "gradient_l2_by_name": norms, "total_l2": total,
            "passed": complete and 0 < total < math.inf and math.isfinite(loss.item()),
        }


def main(output):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    ok = True
    for name, probe in (
        ("parameter-counts", parameter_counts), ("causal-isolation", causal_isolation),
        ("numerical-checks", numerical_checks), ("gradient-checks", gradient_checks),
    ):
        torch.manual_seed(SEED)
        report = {"seed": SEED, "passed": False, "checks": {}}
        try:
            probe(report["checks"])
            report["passed"] = all(row["passed"] for row in report["checks"].values())
        except Exception:
            report["passed"] = False
            report["error"] = traceback.format_exc()
        # Preserve non-finite failures as strings in otherwise strict JSON.
        data = json.dumps(report, indent=2)
        report = json.loads(data, parse_constant=str)
        data = json.dumps(report, indent=2, allow_nan=False)
        (output / f"{name}.json").write_text(data + "\n", encoding="utf-8")
        print(name, "PASS" if report["passed"] else "FAIL")
        ok &= report["passed"]
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1])))
