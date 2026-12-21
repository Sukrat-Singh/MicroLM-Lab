"""Bounded CPU fixtures for an approved test environment only."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from microlm import evaluate, train
from microlm.checkpoint import load_checkpoint
from microlm.config import ModelConfig
from microlm.data import prepare
from microlm.model import MicroLM


TINY = train.TrainConfig(
    model=ModelConfig(vocab_size=8, context_length=4, d_model=8, n_layers=1,
                      n_heads=2, ffn_dim=16),
    microbatch_size=1, accumulation_steps=2, updates=5, warmup_steps=1,
    peak_lr=0.02, min_lr=0.005, eval_every=2, val_tokens=4,
)


def fixture_data():
    return SimpleNamespace(
        train=torch.tensor([[0, 1, 2, 3, 4], [5, 6, 7, 0, 1], [2, 3, 4, 5, 6]]),
        val=torch.tensor([[2, 4, 6, 2, 4], [1, 7, 1, 7, 1]]),
        vocab_size=8, fingerprint="tiny",
    )


def metrics(directory, kind):
    lines = (directory / "metrics.jsonl").read_text().splitlines()
    return [row for row in map(json.loads, lines) if row["kind"] == kind]


def test_baseline_schedule_and_budget():
    path = Path(__file__).parents[1] / "configs" / "baseline.json"
    cfg = train.read_config(path, vocab_size=1700)
    assert cfg.model.vocab_size == 1700
    assert cfg.updates * cfg.tokens_per_update == 1_048_576
    assert train.lr_at(cfg, 1) == pytest.approx(3e-4 / 26)
    assert train.lr_at(cfg, 26) == pytest.approx(3e-4)
    assert train.lr_at(cfg, 269) == pytest.approx(1.65e-4)
    assert train.lr_at(cfg, 512) == pytest.approx(3e-5)


@pytest.mark.parametrize("kwargs", [
    {"updates": 0}, {"warmup_steps": 5}, {"accumulation_steps": True},
    {"val_tokens": 3}, {"eval_every": 0}, {"microbatch_size": -1},
    {"min_lr": 1.0}, {"grad_clip": float("nan")}, {"precision": "fp16"},
])
def test_invalid_training_config(kwargs):
    with pytest.raises(ValueError):
        replace(TINY, **kwargs)


def test_requested_cuda_never_falls_back(tmp_path):
    with patch.object(torch.cuda, "is_available", return_value=False):
        with pytest.raises(ValueError, match="unavailable device"):
            train.fit(TINY, fixture_data(), tmp_path / "run", "cuda")
    assert not (tmp_path / "run").exists()


def test_grouping_accumulation_and_clipping():
    cfg = replace(TINY, model=replace(TINY.model, norm="layer"), grad_clip=0.001, beta1=0)
    batch = fixture_data().train[:2]
    gradients = []
    for micro, accum in ((1, 2), (2, 1)):
        torch.manual_seed(42)
        model = MicroLM(cfg.model)
        optimizer = train.make_optimizer(model, cfg)
        for group in optimizer.param_groups:
            assert group["betas"] == (0.0, 0.95)
            assert all(type(beta) is float for beta in group["betas"])
            for param in group["params"]:
                assert group["weight_decay"] == (0.1 if param.ndim == 2 else 0.0)
        plan = replace(cfg, microbatch_size=micro, accumulation_steps=accum)
        _, preclip, count = train.update(model, optimizer, batch, plan, 1)
        flat = torch.cat([p.grad.flatten() for p in model.parameters()])
        assert count == 8 and preclip > cfg.grad_clip
        assert flat.norm().item() == pytest.approx(cfg.grad_clip, rel=1e-4)
        gradients.append(flat)
    torch.testing.assert_close(*gradients, atol=1e-7, rtol=1e-4)


def test_bounded_overfit_and_fixed_validation(tmp_path, record_property):
    data = fixture_data()
    data.train.fill_(3)
    out = tmp_path / "tiny"
    train.fit(TINY, data, out, "cpu")
    rows = metrics(out, "train")
    record_property("initial_train_loss", rows[0]["loss"])
    record_property("final_train_loss", rows[-1]["loss"])
    record_property("train_tokens", rows[-1]["train_tokens"])
    assert [r["train_tokens"] for r in rows] == [8, 16, 24, 32, 40]
    assert rows[-1]["loss"] < rows[0]["loss"]
    val = metrics(out, "eval")
    assert [r["step"] for r in val] == [0, 2, 4, 5]
    assert all(r["tokens"] == 4 for r in val)
    assert json.loads((out / "status.json").read_text())["status"] == "complete"


def test_resume_reproduces_next_batch_schedule_and_weights(tmp_path):
    data = fixture_data()
    full, partial = tmp_path / "full", tmp_path / "partial"
    train.fit(TINY, data, full, "cpu")
    original = train.update

    def interrupt(model, optimizer, batch, cfg, step):
        if step == 4:
            raise KeyboardInterrupt
        return original(model, optimizer, batch, cfg, step)

    with patch.object(train, "update", interrupt), pytest.raises(KeyboardInterrupt):
        train.fit(TINY, data, partial, "cpu")
    interrupted = json.loads((partial / "status.json").read_text())
    assert interrupted["status"] == "partial" and interrupted["step"] == 3
    assert interrupted["elapsed_seconds"] == interrupted["attempt_seconds"]
    assert interrupted.pop("previous_attempts") == []
    checkpoint = partial / "checkpoint.pt"
    saved = load_checkpoint(checkpoint, "tiny")
    assert saved["step"] == 2
    assert interrupted["elapsed_seconds"] > saved["elapsed_seconds"]
    with pytest.raises(ValueError, match="fingerprint"):
        load_checkpoint(checkpoint, "wrong")
    with pytest.raises(ValueError, match="config"):
        train.fit(replace(TINY, seed=123), data, partial, "cpu", checkpoint)

    log = partial / "metrics.jsonl"
    original_log = log.read_bytes()
    log.write_bytes(b"")
    with pytest.raises(ValueError, match="metrics"):
        train.fit(TINY, data, partial, "cpu", checkpoint)
    log.write_bytes(original_log + b'{"kind":')
    train.fit(TINY, data, partial, "cpu", checkpoint)
    final = json.loads((partial / "status.json").read_text())
    assert final["previous_attempts"] == [interrupted]
    assert final["elapsed_seconds"] == interrupted["elapsed_seconds"] + final["attempt_seconds"]
    assert metrics(partial, "train")[2]["elapsed_seconds"] > interrupted["elapsed_seconds"]
    a = load_checkpoint(full / "checkpoint.pt", "tiny")
    b = load_checkpoint(checkpoint, "tiny")
    assert final["elapsed_seconds"] > b["elapsed_seconds"] > interrupted["elapsed_seconds"]
    for key in ("model", "cpu_rng"):
        torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
    assert a["optimizer"]["param_groups"] == b["optimizer"]["param_groups"]
    torch.testing.assert_close(a["optimizer"]["state"], b["optimizer"]["state"],
                               rtol=0, atol=0)
    for kind in ("train", "eval"):
        def trajectory(directory):
            return [(r["step"], r["train_tokens"], r["loss"], r.get("lr"))
                    for r in metrics(directory, kind)]
        assert trajectory(full) == trajectory(partial)


def test_train_and_evaluate_cli(tmp_path, capsys):
    data, out = tmp_path / "data", tmp_path / "run"
    train_path, val_path = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    for path, name in ((train_path, "Alice"), (val_path, "Sam")):
        path.write_text("".join(
            json.dumps({"text": f"{name} read story number {i}."}) + "\n"
            for i in range(3)
        ))
    prepared = prepare(train_path, val_path, data, source="fixture", revision="1",
                       context_length=4, vocab_size=259)
    config = tmp_path / "train.json"
    config.write_text(json.dumps({
        "model": {"context_length": 4, "d_model": 8, "n_layers": 1,
                  "n_heads": 2, "ffn_dim": 16},
        "updates": 2, "warmup_steps": 1, "microbatch_size": 1,
        "accumulation_steps": 1, "val_tokens": 8,
    }))
    train.main(["--config", str(config), "--data", str(data), "--output", str(out),
                "--device", "cpu"])
    state = load_checkpoint(out / "checkpoint.pt", prepared.fingerprint)
    assert state["train_tokens"] == 8
    assert state["config"]["model"]["vocab_size"] == prepared.vocab_size
    capsys.readouterr()
    evaluate.main(["--data", str(data), "--checkpoint", str(out / "checkpoint.pt"),
                   "--device", "cpu", "--prompt", "Hi", "--max-new-tokens", "2"])
    result = json.loads(capsys.readouterr().out)
    final = metrics(out, "eval")[-1]
    assert result["loss"] == final["loss"]
    assert result["tokens"] == final["tokens"] == 8
    assert len(result["sample"]["generated_ids"]) <= 2
