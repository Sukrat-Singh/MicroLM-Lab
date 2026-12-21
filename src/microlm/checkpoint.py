"""Commit model state and the matching JSONL prefix at validation boundaries."""

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch


def encode(record) -> bytes:
    return (json.dumps(record, sort_keys=True, allow_nan=False) + "\n").encode()


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def atomic_write(path: Path, payload) -> None:
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            if isinstance(payload, bytes):
                stream.write(payload)
            else:
                torch.save(payload, stream)
            stream.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def save_checkpoint(directory, model, optimizer, config, fingerprint, step,
                    train_tokens, elapsed, device):
    metrics = (directory / "metrics.jsonl").read_bytes()
    # The scheduler and sampler are pure functions of config and progress.
    atomic_write(directory / "checkpoint.pt", {
        "version": 1, "device": device, "config": config,
        "config_hash": digest(encode(config)), "data_fingerprint": fingerprint,
        "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "step": step, "train_tokens": train_tokens, "elapsed_seconds": elapsed,
        "scheduler": {"completed_steps": step},
        "windows_seen": train_tokens // config["model"]["context_length"],
        "cpu_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state() if device == "cuda" else None,
        "metrics_bytes": len(metrics), "metrics_hash": digest(metrics),
    })


def load_checkpoint(path: Path, fingerprint: str) -> dict:
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("version") != 1:
        raise ValueError("unsupported checkpoint version")
    if state["data_fingerprint"] != fingerprint:
        raise ValueError("data fingerprint mismatch")
    cfg = state["config"]
    if state["config_hash"] != digest(encode(cfg)):
        raise ValueError("checkpoint config hash mismatch")
    step = state["step"]
    windows = step * cfg["microbatch_size"] * cfg["accumulation_steps"]
    if (type(step) is not int or not 0 <= step <= cfg["updates"]
            or state["scheduler"]["completed_steps"] != step
            or state["windows_seen"] != windows
            or state["train_tokens"] != windows * cfg["model"]["context_length"]):
        raise ValueError("checkpoint progress mismatch")
    return state


def restore(directory, state, model, optimizer, config, device):
    if state["device"] != device or encode(state["config"]) != encode(config):
        raise ValueError("checkpoint config or device mismatch")
    if (directory / "config.json").read_bytes() != encode(config):
        raise ValueError("saved config mismatch")
    path = directory / "metrics.jsonl"
    if not path.is_file():
        raise ValueError("missing metrics.jsonl")
    log = path.read_bytes()
    offset = state["metrics_bytes"]
    if len(log) < offset or digest(log[:offset]) != state["metrics_hash"]:
        raise ValueError("metrics do not match checkpoint")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["cpu_rng"])
    if device == "cuda":
        torch.cuda.set_rng_state(state["cuda_rng"])
    if len(log) > offset:
        # Keep uncommitted lines (including any torn last write) as evidence.
        with NamedTemporaryFile(dir=directory, prefix="uncommitted-", delete=False) as tail:
            tail.write(log[offset:])
        atomic_write(path, log[:offset])
