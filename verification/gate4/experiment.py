"""Run one fresh comparison in the approved, time-limited Colab launcher."""
from contextlib import redirect_stdout
from dataclasses import asdict, replace
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter

from pilot import REVISION, SHARDS, SOURCE, export, require


OUT = Path("evidence")
CACHE = Path("prepared")
BASELINE = Path("configs/baseline.json")
BASELINE_SHA = "4f1f5e27f7edbd2cd7253da7c5972f7ffad3f21e53a09d57821e3357d5134b24"
MANIFEST_SHA = "d84ac79bd0da1db0c30e960ddbf6481408aae74c29ce5f14616614fb988d12d6"
TOKENIZER_SHA = "d4bd78d383031ae46ee6df46e387a684acc78ae8a673ceab91524fd0433eb87e"
PROMPTS = ("Once upon a time", "One morning, a little girl")
COUNTS = {"B01": 2_164_416, "A01": 2_166_144, "S01": 664_192, "S02": 3_737_856}


def resolve(run):
    from microlm.config import ModelConfig
    from microlm.train import read_config

    require(sha256(BASELINE.read_bytes()).hexdigest() == BASELINE_SHA, "Changed baseline")
    cfg = read_config(BASELINE, 2048)
    if run == "A01":
        return replace(cfg, model=replace(cfg.model, norm="layer"))
    if run in ("S01", "S02"):
        size = "micro" if run == "S01" else "medium"
        return replace(cfg, model=ModelConfig.preset(size))
    return cfg


def audit(directory, cfg, peak):
    from microlm.checkpoint import load_checkpoint
    from microlm.train import lr_at

    status = json.loads((directory / "status.json").read_bytes())
    raw = (directory / "metrics.jsonl").read_bytes()
    state = load_checkpoint(directory / "checkpoint.pt", MANIFEST_SHA)
    require(status["status"] == "complete" and not status["previous_attempts"]
            and status["data_fingerprint"] == MANIFEST_SHA
            and status["device"] == state["device"] == "cuda"
            and status["step"] == state["step"] == 512
            and status["train_tokens"] == state["train_tokens"] == 1_048_576,
            "Incomplete or resumed training")
    require(json.loads((directory / "config.json").read_bytes()) == state["config"] == asdict(cfg)
            and state["metrics_bytes"] == len(raw) and state["metrics_hash"] == sha256(raw).hexdigest(),
            "Checkpoint differs from resolved config or log")
    # The projection uses the embedding directly. RoPE and mask buffers are nonpersistent.
    count = sum(t.numel() for t in state["model"].values())
    require(count == COUNTS[directory.name], "Unexpected parameter count")

    expected = [("eval", 0)]
    for step in range(1, 513):
        expected.append(("train", step))
        if step % 64 == 0:
            expected.append(("eval", step))
    rows = list(map(json.loads, raw.splitlines()))
    require([(r["kind"], r["step"]) for r in rows] == expected, "Unexpected metric sequence")
    seconds = elapsed = 0.0
    for row in rows:
        step = row["step"]
        require(row["train_tokens"] == step * 2048 and math.isfinite(row["loss"])
                and elapsed <= row["elapsed_seconds"] <= status["elapsed_seconds"] < math.inf,
                "Invalid loss, timing or token count")
        elapsed = row["elapsed_seconds"]
        if row["kind"] == "train":
            rate = row["tokens_per_second"]
            require(0 < rate < math.inf and 0 <= row["preclip_grad_norm"] < math.inf
                    and row["lr"] == lr_at(cfg, step) and 0 < row["peak_allocated_bytes"] <= peak,
                    "Invalid update metrics")
            seconds += 2048 / rate
        else:
            require(row["tokens"] == 32_768 and row["perplexity"] == math.exp(row["loss"]),
                    "Invalid validation metrics")
    return dict(parameter_count=count, train_tokens=1_048_576, update_seconds=seconds,
                train_tokens_per_second=1_048_576 / seconds, final_validation=rows[-1])


def samples(directory, final, eos):
    from microlm import evaluate

    for index, prompt in enumerate(PROMPTS, 1):
        path = directory / f"sample-{index}.json"
        with path.open("x") as stream, redirect_stdout(stream):
            evaluate.main(["--checkpoint", str(directory / "checkpoint.pt"), "--data", str(CACHE),
                           "--device", "cuda", "--prompt", prompt, "--seed", "42",
                           "--temperature", "1.0", "--max-new-tokens", "64"])
        result = json.loads(path.read_bytes())
        require(result["data_fingerprint"] == MANIFEST_SHA
                and all(result[k] == final[k] for k in ("step", "train_tokens", "tokens"))
                and all(math.isclose(result[k], final[k], rel_tol=1e-6) for k in ("loss", "perplexity")),
                "Checkpoint evaluation mismatch")
        sample = result["sample"]
        ids = sample["generated_ids"]
        require(sample["prompt"] == prompt and sample["seed"] == 42 and sample["temperature"] == 1.0
                and sample["top_k"] is None and sample["max_new_tokens"] == 64
                and 1 <= len(ids) <= 64 and eos not in ids[:-1] and (len(ids) == 64 or ids[-1] == eos)
                and all(0 <= token < 2048 for token in ids) and isinstance(sample["text"], str),
                "Invalid sample")


def main():
    require(len(sys.argv) == 2 and sys.argv[1] in COUNTS
            and os.getenv("MICROLM_RUN_APPROVED") == sys.argv[1], "Expected one approved run")
    run = sys.argv[1]
    directory = OUT / run
    require(os.getenv("COLAB_RELEASE_TAG") and Path.cwd().is_relative_to("/content")
            and OUT.is_dir() and not (OUT / "report.json").exists() and not directory.exists()
            and sys.prefix != sys.base_prefix and Path(sys.prefix).resolve() == Path(".venv").resolve()
            and sys.version_info[:2] in ((3, 11), (3, 12)), "Use a fresh managed Colab environment")
    begin = perf_counter()
    report = dict(run=run, outcome="partial", start=datetime.now(timezone.utc).isoformat(),
                  python=sys.version, source=SOURCE, revision=REVISION, shards={})

    def record(stage):
        report.update(stage=stage, wall_seconds=perf_counter() - begin,
                      updated=datetime.now(timezone.utc).isoformat())
        tmp = OUT / "report.tmp"
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False))
        tmp.replace(OUT / "report.json")

    record("environment")
    try:
        import pyarrow
        import tokenizers
        import torch
        from microlm import data, train

        require(tokenizers.__version__ == "0.22.2" and torch.version.cuda
                and torch.cuda.is_available() and torch.cuda.device_count() == 1,
                "Expected pinned tokenizer and one CUDA device")
        free, total = torch.cuda.mem_get_info()
        cfg = resolve(run)
        report.update(torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                      free_bytes=free, total_bytes=total, pyarrow=pyarrow.__version__,
                      tokenizers=tokenizers.__version__, baseline_sha256=BASELINE_SHA, config=asdict(cfg))
        start = perf_counter()
        for split in SHARDS:
            record(f"export {split}")
            report["shards"][split] = export(split)
        report["export_seconds"] = perf_counter() - start

        record("preparation")
        start = perf_counter()
        prepared = data.prepare(Path("train.jsonl"), Path("val.jsonl"), CACHE,
                                source=SOURCE, revision=REVISION)
        manifest = shutil.copyfile(CACHE / "manifest.json", OUT / "manifest.json")
        report.update(preparation_seconds=perf_counter() - start, data_fingerprint=prepared.fingerprint,
                      tokenizer_sha256=sha256((CACHE / "tokenizer.json").read_bytes()).hexdigest())
        # prepare() reloads both packed splits and checks them against this exact manifest.
        require(prepared.fingerprint == sha256(manifest.read_bytes()).hexdigest() == MANIFEST_SHA
                and report["tokenizer_sha256"] == TOKENIZER_SHA and prepared.vocab_size == 2048
                and len(prepared.val) >= 256 and cfg.tokens_per_update == 2048,
                "Data or token budget differs from the frozen protocol")

        record("fit")
        start = perf_counter()
        train.fit(cfg, prepared, directory, "cuda")
        torch.cuda.synchronize()
        report.update(fit_seconds=perf_counter() - start,
                      fit_peak_allocated_bytes=torch.cuda.max_memory_allocated())
        record("audit")
        report.update(audit(directory, cfg, report["fit_peak_allocated_bytes"]))
        record("checkpoint evaluation and sampling")
        start = perf_counter()
        samples(directory, report["final_validation"], prepared.eos_id)
        report.update(standalone_seconds=perf_counter() - start, outcome="complete")
        record("complete")
    except BaseException as exc:
        report.update(outcome="failed", reason=repr(exc))
        record(report["stage"])
        raise


if __name__ == "__main__":
    main()
