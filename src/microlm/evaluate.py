"""Score fixed packed validation windows and optionally sample a continuation."""

import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path
import unicodedata

import torch
from torch.nn import functional as F

from .config import ModelConfig
from .model import MicroLM


@contextmanager
def _inference(model):
    training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            yield
    finally:
        model.train(training)


def evaluate(model, windows, batch_size, device):
    """Each full [T+1] window contributes T targets, including in the last batch."""
    if windows.ndim != 2 or len(windows) == 0 or windows.size(1) < 2:
        raise ValueError("validation requires nonempty next-token windows")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")

    total, tokens = 0.0, 0
    with _inference(model):
        for batch in windows.split(batch_size):
            batch = batch.to(device)
            logits = model(batch[:, :-1])
            targets = batch[:, 1:].reshape(-1)
            total += F.cross_entropy(logits.flatten(0, 1), targets, reduction="sum").item()
            tokens += targets.numel()
    loss = total / tokens
    if not math.isfinite(loss):
        raise ValueError("nonfinite validation loss")
    return {"loss": loss, "perplexity": math.exp(loss), "tokens": tokens}


def sample(model, prompt_ids, *, eos_id, max_new_tokens, temperature, top_k, seed):
    """Return new IDs only, including EOS if sampled. Use a private RNG."""
    if not prompt_ids or type(max_new_tokens) is not int or max_new_tokens < 0:
        raise ValueError("a prompt and nonnegative token limit are required")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    if top_k is not None and (type(top_k) is not int or not 1 <= top_k <= model.config.vocab_size):
        raise ValueError("top_k must be in [1, vocabulary size]")

    device = next(model.parameters()).device
    rng = torch.Generator(device=device).manual_seed(seed)
    ids = list(prompt_ids)
    with _inference(model):
        for _ in range(max_new_tokens):
            context = ids[-model.config.context_length:]
            x = torch.tensor([context], device=device)
            logits = model(x)[0, -1]
            if top_k is not None:
                logits, indices = logits.topk(top_k)
            probs = ((logits - logits.max()) / temperature).softmax(dim=-1)
            index = torch.multinomial(probs, 1, generator=rng)
            token = (indices[index] if top_k is not None else index).item()
            ids.append(token)
            if token == eos_id:
                break
    return ids[len(prompt_ids):]


def main(argv=None):
    from .checkpoint import load_checkpoint
    from .data import load_data

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--prompt")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    args = parser.parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")

    data = load_data(args.data)
    state = load_checkpoint(args.checkpoint, data.fingerprint)
    cfg = state["config"]
    spec = ModelConfig(**cfg["model"])
    if spec.vocab_size != data.vocab_size or spec.context_length + 1 != data.val.size(1):
        raise ValueError("checkpoint and validation dimensions differ")
    model = MicroLM(spec)
    model.load_state_dict(state["model"])
    model.to(args.device)
    windows = data.val[:cfg["val_tokens"] // spec.context_length]
    result = evaluate(model, windows, cfg["microbatch_size"], args.device)
    result.update(step=state["step"], train_tokens=state["train_tokens"],
                  data_fingerprint=data.fingerprint)
    if args.prompt is not None:
        prompt = unicodedata.normalize("NFC", args.prompt)
        ids = [data.bos_id, *data.tokenizer.encode(prompt).ids]
        settings = dict(temperature=args.temperature, top_k=args.top_k,
                        max_new_tokens=args.max_new_tokens, seed=args.seed)
        generated = sample(model, ids, eos_id=data.eos_id, **settings)
        result["sample"] = dict(settings, prompt=prompt, generated_ids=generated,
                                text=data.tokenizer.decode(ids + generated, skip_special_tokens=True))
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
