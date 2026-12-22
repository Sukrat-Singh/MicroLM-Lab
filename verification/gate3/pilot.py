"""P01 only. Run through the separately approved, time-limited Colab launcher."""
from contextlib import redirect_stdout
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter
from urllib.request import urlopen


OUT = Path("evidence")
RUN = OUT / "P01"
SOURCE = "https://huggingface.co/datasets/roneneldan/TinyStories"
REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
SHARDS = {
    "train": ("train-00000-of-00004-2d5a1467fff1081b.parquet", 20_000, 248_731_111,
              "77cf780cebe52b6e83e3a2ac84bc56d8059363113e41d17a023f1d8b2ed0fc0b"),
    "val": ("validation-00000-of-00001-869c898b519ad725.parquet", 2_000, 9_989_127,
            "33406a6206554cfc279c29c11f4df51528af487aa1a602b075566fc83c49dcab"),
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def export(split):
    import pyarrow.parquet as pq

    name, limit, size, expected = SHARDS[split]
    url = f"{SOURCE}/resolve/{REVISION}/data/{name}"
    digest = sha256()
    with urlopen(url, timeout=60) as response, open(name, "xb") as dest:
        while chunk := response.read(1024 * 1024):
            require(dest.tell() + len(chunk) <= size, f"Oversize {split} shard")
            digest.update(chunk)
            dest.write(chunk)
        require(dest.tell() == size and digest.hexdigest() == expected,
                f"Invalid {split} shard size or SHA-256")

    count = 0
    with open(f"{split}.jsonl", "x", encoding="utf-8") as dest:
        batches = pq.ParquetFile(name).iter_batches(batch_size=1000, columns=["text"],
                                                   use_threads=False)
        for batch in batches:
            for text in batch.column(0).to_pylist():
                dest.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
                count += 1
                if count == limit:
                    return dict(url=url, bytes=size, sha256=expected, prefix_rows=count)
    raise RuntimeError(f"Short {split} split")


def validate(fingerprint, peak):
    status = json.loads((RUN / "status.json").read_bytes())
    require(status["status"] == "complete" and status["device"] == "cuda"
            and status["step"] == 10 and status["train_tokens"] == 20_480
            and status["data_fingerprint"] == fingerprint, "Incomplete P01")
    rows = [json.loads(line) for line in (RUN / "metrics.jsonl").read_text().splitlines()]
    expected = [("eval", 0)] + [("train", step) for step in range(1, 11)] + [("eval", 10)]
    require([(r["kind"], r["step"]) for r in rows] == expected, "Unexpected metric sequence")
    for row in rows:
        require(row["train_tokens"] == row["step"] * 2048
                and math.isfinite(row["loss"]) and math.isfinite(row["elapsed_seconds"]),
                "Invalid token count, loss or clock")
        if row["kind"] == "train":
            require(all(math.isfinite(row[k]) for k in ("lr", "preclip_grad_norm", "tokens_per_second"))
                    and row["tokens_per_second"] > 0 and 0 < row["peak_allocated_bytes"] <= peak,
                    "Invalid update metrics")
        else:
            require(row["tokens"] == 32_768 and math.isfinite(row["perplexity"]),
                    "Invalid validation metrics")
    result = json.loads((OUT / "standalone.json").read_bytes())
    require(result["data_fingerprint"] == fingerprint
            and all(result[k] == rows[-1][k] for k in ("step", "train_tokens", "tokens"))
            and all(math.isclose(result[k], rows[-1][k], rel_tol=1e-6) for k in ("loss", "perplexity")),
            "Checkpoint evaluation differs from final validation")

    # Each logged rate measures one synchronized update, excluding evaluation.
    seconds = sum(2048 / r["tokens_per_second"] for r in rows[1:-1])
    rate = 20_480 / seconds
    return dict(train_tokens=20_480, update_seconds=seconds, train_tokens_per_second=rate,
                provisional_B01_update_seconds=1_048_576 / rate,
                caveat="Ten updates including startup on this GPU only. Projection excludes "
                       "setup, preparation, logging, validation and checkpoint overhead.")


def main():
    require(os.getenv("MICROLM_PILOT_APPROVED") == "P01" and os.getenv("COLAB_RELEASE_TAG")
            and Path.cwd().is_relative_to("/content") and OUT.is_dir() and not RUN.exists(),
            "Use the approved Colab launcher in a fresh session")
    require(sys.prefix != sys.base_prefix and sys.version_info[:2] in ((3, 11), (3, 12)),
            "Expected a Python 3.11 or 3.12 virtual environment")

    import pyarrow
    import tokenizers
    import torch
    from microlm import data, evaluate, train

    require(tokenizers.__version__ == "0.22.2" and torch.version.cuda and torch.cuda.is_available(),
            "Expected tokenizers 0.22.2 and a functioning CUDA runtime")
    free, total = torch.cuda.mem_get_info()
    report = dict(run="P01", comparative=False, python=sys.version, torch=torch.__version__,
                  cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                  free_bytes=free, total_bytes=total, pyarrow=pyarrow.__version__,
                  tokenizers=tokenizers.__version__, shards={})
    baseline = Path("configs/baseline.json").read_bytes()
    require(sha256(baseline).hexdigest() ==
            "4f1f5e27f7edbd2cd7253da7c5972f7ffad3f21e53a09d57821e3357d5134b24",
            "Baseline changed since approval")
    config = OUT / "pilot-config.json"
    config.write_text(json.dumps(dict(json.loads(baseline), updates=10, warmup_steps=1), indent=2))

    def record(stage):
        report["stage"] = stage
        (OUT / "pilot.json").write_text(json.dumps(report, indent=2, allow_nan=False))

    start = perf_counter()
    for split in SHARDS:
        record(f"export {split}")
        report["shards"][split] = export(split)
    report["export_seconds"] = perf_counter() - start
    record("preparation")
    start = perf_counter()
    cache = Path("prepared")
    prepared = data.prepare(Path("train.jsonl"), Path("val.jsonl"), cache,
                            source=SOURCE, revision=REVISION)
    shutil.copyfile(cache / "manifest.json", OUT / "manifest.json")
    report.update(preparation_seconds=perf_counter() - start, data_fingerprint=prepared.fingerprint)
    cfg = train.read_config(config, prepared.vocab_size)
    require(cfg.tokens_per_update == 2048 and len(prepared.val) >= 256, "Unexpected data budget")

    record("fit")
    start = perf_counter()
    train.fit(cfg, prepared, RUN, "cuda")
    torch.cuda.synchronize()
    report.update(fit_seconds=perf_counter() - start, fit_peak_allocated_bytes=torch.cuda.max_memory_allocated())
    record("checkpoint evaluation")
    start = perf_counter()
    with (OUT / "standalone.json").open("x") as stream, redirect_stdout(stream):
        evaluate.main(["--checkpoint", str(RUN / "checkpoint.pt"), "--data", str(cache),
                       "--device", "cuda"])
    report["standalone_seconds"] = perf_counter() - start
    report.update(validate(prepared.fingerprint, report["fit_peak_allocated_bytes"]))
    record("complete")


if __name__ == "__main__":
    main()
