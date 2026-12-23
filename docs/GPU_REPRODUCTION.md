# Reproducing the GPU experiments

The four comparisons are complete. [Offline analysis](../README.md#offline-analysis) is sufficient to inspect the recorded results. This guide authorizes no launches.

## Before connecting

Read the [repository safeguards](../AGENTS.md), [frozen protocol](EXPERIMENT_PROTOCOL.md) and [evidence log](STATUS.md). Recheck the dataset terms and revision, provider access, GPU type, memory, storage, quota and cost. Confirm explicit approval for each run and its time budget. The original proposal allowed up to 90 GPU minutes across all attempts, including setup and transfer. Total historical connected time remains unknown. Do not assume any remaining allocation. Stop if quota or cost is uncertain. No paid units, local training or CPU fallback.

## Guarded notebooks

Use only the guarded copies below. Original local scale notebooks allowed repeat preflight. See [the session guard limitation](STATUS.md) before any reuse. Each notebook requires separate launch approval, free GPU quota and review of the preceding evidence. Use only one notebook per fresh session.

| Order | Notebook | Model | Expected evidence |
|---|---|---|---|
| 1 | [B01](../verification/gate4/guarded/MicroLM-Gate4-B01.ipynb) | Small RMSNorm baseline | `gate4-B01.zip` |
| 2 | [A01](../verification/gate4/guarded/MicroLM-Gate4-A01.ipynb) | Small LayerNorm, 1,728 additional parameters | `gate4-A01.zip` |
| 3 | [S01](../verification/gate4/guarded/MicroLM-Gate4-S01.ipynb) | Micro RMSNorm | `gate4-S01.zip` |
| 4 | [S02](../verification/gate4/guarded/MicroLM-Gate4-S02.ipynb) | Medium RMSNorm | `gate4-S02.zip` |

The notebooks embed the verified source and need no GitHub credentials or Drive mount. From the repository root, the builder command is `python3.12 -IB verification/gate4/package.py`. It regenerates only the guarded copies without training. The GPU path uses the provider’s Python 3.12.16, torch 2.11.0+cu128, CUDA 12.8 and PyArrow 18.1.0 with tokenizers 0.22.2 in a private environment. The [protocol](EXPERIMENT_PROTOCOL.md) fixes the preprocessing hashes, initialization seed, schedule, token budget and sample prompts.

After approval, confirm 15 free minutes remain within the aggregate budget. Start a timer when connecting. Run preflight immediately on the [P01 software stack](STATUS.md). Stop on a mismatch. Only confirm the matching run ID within two minutes of preflight and with at least 13 minutes left. Download the ZIP privately even on failure if available. Disconnect and delete the runtime within 15 minutes and report actual connected time. A failure before setup may produce no ZIP. Save the error and stop for review.

Use a fresh private managed Colab T4 runtime. Start each comparison from scratch, including B01 after pilot P01. Stop on a manifest or tokenizer mismatch. Never retry automatically. Review the archive checksum, source hashes, configuration, token counts, logs, final scores and samples before requesting the next launch. Record connected time, charges and deletion separately. Keep new evidence private and separate from the original archives pinned by the analysis script.

## CLI reference for a separate approved GPU environment

For the frozen comparisons use the guarded notebooks. These module commands illustrate a separate baseline run with a fresh output directory. Activate a compatible GPU environment, use the repository root and leave `data/prepared` and `runs/manual-baseline` absent before starting.

For real data, first verify the source, terms and immutable revision. Supply two separate UTF-8 JSONL files in source order with one story per line under the `text` key. Set `SOURCE` and `REVISION` to their verified values. The preparation command reads local files only.

```sh
export PYTHONPATH=src
python -m microlm.data --train data/train.jsonl --val data/validation.jsonl \
  --output data/prepared --source "${SOURCE:?}" --revision "${REVISION:?}"
```

The tokenizer learns from training stories only. Each split is packed independently. At context 128, each window supplies 129 IDs and advances by 128. Inputs omit the last ID and targets omit the first. Attention can cross EOS inside a window.

The baseline configuration is frozen for Gate 4. It requires a separately approved GPU environment and compatible PyTorch build. Run the resume command only for an interrupted run with the original configuration and data.

```sh
python -m microlm.train --config configs/baseline.json --data data/prepared --output runs/manual-baseline --device cuda
python -m microlm.evaluate --data data/prepared --checkpoint runs/manual-baseline/checkpoint.pt --device cuda
```

For interruption recovery only, after a checkpoint exists and with separate approval, use the original output directory.

```sh
python -m microlm.train --config configs/baseline.json --data data/prepared --output runs/manual-baseline --device cuda \
  --resume runs/manual-baseline/checkpoint.pt
```
