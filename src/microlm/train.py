"""Single-device FP32 training on full, packed next-token windows."""

import argparse
import json
import math
from dataclasses import asdict, dataclass
from itertools import islice
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from .checkpoint import atomic_write, encode, load_checkpoint, restore, save_checkpoint
from .config import ModelConfig
from .data import load_data
from .evaluate import evaluate
from .model import MicroLM


@dataclass(frozen=True)
class TrainConfig:
    model: ModelConfig
    updates: int = 512
    microbatch_size: int = 8
    accumulation_steps: int = 2
    eval_every: int = 64
    val_tokens: int = 32768
    warmup_steps: int = 26
    peak_lr: float = 3e-4
    min_lr: float = 3e-5
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    grad_clip: float = 1.0
    seed: int = 42
    precision: str = "fp32"

    def __post_init__(self):
        for key in ("updates", "microbatch_size", "accumulation_steps", "eval_every",
                    "val_tokens", "warmup_steps"):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        if self.warmup_steps >= self.updates or self.val_tokens < self.model.context_length:
            raise ValueError("budget must allow cosine decay and at least one val window")
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError("seed must be a nonnegative 63-bit integer")
        for key in ("peak_lr", "min_lr", "weight_decay", "beta1", "beta2", "eps", "grad_clip"):
            value = getattr(self, key)
            if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{key} must be finite and nonnegative")
        if min(self.peak_lr, self.grad_clip, self.eps) == 0:
            raise ValueError("peak LR, clipping norm and epsilon must be positive")
        if self.min_lr > self.peak_lr or max(self.beta1, self.beta2) >= 1:
            raise ValueError("invalid LR bounds or AdamW betas")
        if self.precision != "fp32":
            raise ValueError("only fp32 is supported")

    @property
    def batch_size(self):
        return self.microbatch_size * self.accumulation_steps

    @property
    def tokens_per_update(self):
        return self.batch_size * self.model.context_length


def read_config(path: Path, vocab_size: int) -> TrainConfig:
    settings = json.loads(path.read_text(encoding="utf-8"))
    model = settings.pop("model")
    if model.setdefault("vocab_size", vocab_size) != vocab_size:
        raise ValueError("config and tokenizer vocabulary sizes differ")
    return TrainConfig(model=ModelConfig(**model), **settings)


def lr_at(cfg, step):
    """One-based update index, including both endpoint learning rates."""
    if step <= cfg.warmup_steps:
        return cfg.peak_lr * step / cfg.warmup_steps
    progress = (step - cfg.warmup_steps) / (cfg.updates - cfg.warmup_steps)
    return cfg.min_lr + (cfg.peak_lr - cfg.min_lr) * (1 + math.cos(math.pi * progress)) / 2


def make_optimizer(model, cfg):
    # Only the tied embedding and projection matrices decay. All norm and
    # bias parameters in MicroLM are vectors.
    groups = [
        {"params": [p for p in model.parameters() if p.ndim == 2],
         "weight_decay": cfg.weight_decay},
        {"params": [p for p in model.parameters() if p.ndim == 1], "weight_decay": 0.0},
    ]
    betas = (float(cfg.beta1), float(cfg.beta2))
    return torch.optim.AdamW(groups, lr=cfg.peak_lr, betas=betas, eps=cfg.eps)


def window_order(size, seed, seen):
    """Reconstruct a shuffled stream without consuming the model's RNG."""
    epoch, start = divmod(seen, size)
    rng = torch.Generator()
    while True:
        rng.manual_seed(seed + epoch)
        yield from torch.randperm(size, generator=rng)[start:].tolist()
        epoch, start = epoch + 1, 0


def update(model, optimizer, batch, cfg, step):
    model.train()
    for group in optimizer.param_groups:
        group["lr"] = lr_at(cfg, step)
    optimizer.zero_grad(set_to_none=True)
    total_loss = batch.new_zeros((), dtype=torch.float32)
    count = 0
    for window in batch.split(cfg.microbatch_size):
        logits = model(window[:, :-1])
        targets = window[:, 1:].reshape(-1)
        loss = F.cross_entropy(logits.flatten(0, 1), targets, reduction="sum")
        (loss / cfg.tokens_per_update).backward()
        total_loss += loss.detach()
        count += targets.numel()
    if count != cfg.tokens_per_update or not torch.isfinite(total_loss):
        raise ValueError("unexpected training token count or non-finite loss")
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), cfg.grad_clip, error_if_nonfinite=True
    )
    optimizer.step()
    return total_loss.item() / count, norm.item(), count


def fit(cfg, data, output: Path, device: str, resume: Path | None = None):
    """Accumulate active fit time across attempts, excluding downtime.

    A hard crash can lose time since the last durable status or checkpoint.
    """
    start = perf_counter()
    if device not in ("cpu", "cuda") or (device == "cuda" and not torch.cuda.is_available()):
        raise ValueError(f"unavailable device: {device}")
    length = cfg.model.context_length
    if cfg.model.vocab_size != data.vocab_size:
        raise ValueError("model and dataset vocabulary mismatch")
    for windows in (data.train, data.val):
        if windows.ndim != 2 or not len(windows) or windows.size(1) != length + 1:
            raise ValueError("expected non-empty packed windows of context_length + 1")
    validation = data.val[:cfg.val_tokens // length]
    torch.manual_seed(cfg.seed)
    model = MicroLM(cfg.model).to(device=device, dtype=torch.float32)
    optimizer = make_optimizer(model, cfg)
    config = asdict(cfg)
    completed = tokens = 0
    prior_seconds = 0.0
    previous_attempts = []
    status_path = output / "status.json"
    if resume is None:
        output.mkdir(parents=True, exist_ok=False)
        atomic_write(output / "config.json", encode(config))
    else:
        if resume.resolve() != (output / "checkpoint.pt").resolve():
            raise ValueError("resume from the checkpoint in the original output directory")
        state = load_checkpoint(resume, data.fingerprint)
        prior_seconds = state["elapsed_seconds"]
        if status_path.exists():
            previous = json.loads(status_path.read_bytes())
            previous_attempts = previous.pop("previous_attempts", [])
            previous_attempts.append(previous)
            prior_seconds = max(prior_seconds, previous["elapsed_seconds"])
        restore(output, state, model, optimizer, config, device)
        completed, tokens = state["step"], state["train_tokens"]
        del state

    order = window_order(len(data.train), cfg.seed, completed * cfg.batch_size)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    def status(outcome, reason=None):
        duration = perf_counter() - start
        atomic_write(status_path, encode({
            "status": outcome, "reason": reason, "step": completed,
            "train_tokens": tokens, "data_fingerprint": data.fingerprint,
            "device": device, "elapsed_seconds": prior_seconds + duration,
            "attempt_seconds": duration, "previous_attempts": previous_attempts,
        }))

    def record(kind, **metrics):
        with (output / "metrics.jsonl").open("ab") as log:
            log.write(encode({"kind": kind, "step": completed, "train_tokens": tokens,
                              "elapsed_seconds": prior_seconds + (perf_counter() - start), **metrics}))

    def validate_and_save():
        record("eval", **evaluate(model, validation, cfg.microbatch_size, device))
        save_checkpoint(output, model, optimizer, config, data.fingerprint, completed,
                        tokens, prior_seconds + (perf_counter() - start), device)
        if completed < cfg.updates:
            status("partial", "training in progress")

    try:
        if resume is None:
            validate_and_save()
        for step in range(completed + 1, cfg.updates + 1):
            before = perf_counter()
            batch = data.train[list(islice(order, cfg.batch_size))].to(device)
            loss, norm, count = update(model, optimizer, batch, cfg, step)
            completed, tokens = step, tokens + count
            if device == "cuda":
                torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() if device == "cuda" else None
            record("train", loss=loss, lr=lr_at(cfg, step), preclip_grad_norm=norm,
                   tokens_per_second=count / (perf_counter() - before),
                   peak_allocated_bytes=peak)
            if step % cfg.eval_every == 0 or step == cfg.updates:
                validate_and_save()
    except KeyboardInterrupt:
        status("partial", "interrupted")
        raise
    except Exception as exc:
        status("failed", str(exc))
        raise
    status("complete")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args(argv)
    data = load_data(args.data)
    cfg = read_config(args.config, data.vocab_size)
    fit(cfg, data, args.output, args.device, args.resume)


if __name__ == "__main__":
    main()
