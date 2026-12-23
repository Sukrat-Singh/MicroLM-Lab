# Reproducing the TinyStories comparison

The [results](../reports/RESULTS.md), [measurements](../reports/TABLES.md) and [run manifest](../reports/run_manifest.json) are available without downloading data. Use Python 3.11 or 3.12 from the repository root for the offline commands.

## Offline analysis

The standard-library tests use synthetic records and need no private files.

```sh
python3.12 -IB tests/analysis/test_analysis.py -v
```

For exact regeneration, work in a private copy of the checkout. Place the **original** archives at the paths below. The archives contain checkpoints and are excluded from distribution. The pilot archive is unnecessary for analysis.

```text
runs/B01/gate4-B01.zip
runs/A01/gate4-A01.zip
runs/S01/gate4-S01.zip
runs/S02/gate4-S02.zip
```

```sh
python3.12 -IB scripts/analyze.py
```

[Analysis](../scripts/analyze.py) checks pinned ZIP hashes, artifact and source fingerprints, configurations, run status, metrics and comparison controls. It hashes checkpoint bytes without loading models. It rewrites `reports/TABLES.md`, `reports/run_manifest.json`, the four SVGs under `reports/figures/` and the private sample appendix `runs/analysis-samples.json`. Compare the public outputs byte for byte with the checkout. These checks establish internal consistency only. They cannot authenticate the provider or recreate the underlying corpus or checkpoints. Keep any new run archives separate because their hashes will differ.

## Synthetic CPU checks

Follow the [installation instructions](../README.md#installation-and-usage) on a remote Linux CPU host. The [CPU dependencies](../pyproject.toml) use PyTorch 2.12.0 from the CPU index, tokenizers 0.22.2 and pytest 9.2.0. The synthetic suite needs no GPU or dataset.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
timeout 120s .venv/bin/python -m pytest -q -ra tests/test_*.py
```

Keep this workload off thermally constrained laptops. The original host required explicit approval even for tiny single-threaded model checks, a temperature and load preflight and short timeouts. Stop at 95 °C, on uncertain cooling, missing telemetry, material swap growth or throttling. Keep thermal protections enabled. Hosted verification requires manual dispatch and confirmation of free runner minutes.

## Data and tokenizer

The [exporter](../verification/gate3/pilot.py) pins [TinyStories revision f54c09f](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/data). It checks the byte length and SHA-256 of each split’s first Parquet shard, then exports the first 20,000 training and 2,000 validation rows in source order. Review the dataset terms and availability before access.

[Preparation](../src/microlm/data.py) normalizes Unicode to NFC, preserving case and whitespace. It keeps the first copy of each exact normalized story, processing validation first to exclude any matches from training. Near duplicates may remain. Byte-level BPE learns 2,048 entries from training text alone, using the full byte alphabet without adding a prefix space. BOS, EOS and UNK use IDs 0, 1 and 2.

Within each split, BOS and EOS surround each story. Windows contain 129 IDs with stride 128. Each yields 128 next-token targets. Incomplete tails are dropped and recorded in the manifest. Attention can cross story boundaries within a window. The [runner](../verification/gate4/experiment.py) stops before training if either SHA-256 differs.

| Artifact | Required SHA-256 |
|---|---|
| Prepared data manifest | `d84ac79bd0da1db0c30e960ddbf6481408aae74c29ce5f14616614fb988d12d6` |
| Tokenizer | `d4bd78d383031ae46ee6df46e387a684acc78ae8a673ceab91524fd0433eb87e` |

## Running the four comparisons

The separate P01 feasibility pilot ran 10 updates (20,480 targets) on a Tesla T4. Validation CE fell from 7.6622 to 7.1840, with 10,691 targets/s and 155.5 MiB peak allocation. It contributes no weights or measurements to the comparison.

Use one guarded notebook per fresh private managed Colab session in the order below. Each embeds its own source. Start each model from scratch with four heads, context 128 and RoPE. Dimensions give width, depth and feed-forward width.

| Notebook | Model | Dimensions | Evidence |
|---|---|---|---|
| [B01](../verification/gate4/guarded/MicroLM-Gate4-B01.ipynb) | Small RMSNorm | 192 × 4 × 512 | `gate4-B01.zip` |
| [A01](../verification/gate4/guarded/MicroLM-Gate4-A01.ipynb) | Small LayerNorm | 192 × 4 × 512 | `gate4-A01.zip` |
| [S01](../verification/gate4/guarded/MicroLM-Gate4-S01.ipynb) | Micro RMSNorm | 128 × 2 × 352 | `gate4-S01.zip` |
| [S02](../verification/gate4/guarded/MicroLM-Gate4-S02.ipynb) | Medium RMSNorm | 256 × 4 × 704 | `gate4-S02.zip` |

**Environment.** The original runs used one Tesla T4, driver 580.82.07, Python 3.12.16, PyTorch 2.11.0+cu128, CUDA 12.8 and PyArrow 18.1.0. The notebook uses the provider’s CUDA stack and installs tokenizers 0.22.2 in a disposable environment. It requires at least 4 GiB each of free GPU memory and disk. The exact provider stack may no longer be available.

1. Review the preceding evidence, starting with P01 for B01. Confirm explicit authorization, provider access and 15 free minutes per run within the total budget. The original proposal allowed 90 GPU minutes across all attempts including setup and transfer. Historical connected time is unknown. Assume no remaining allocation. Stop if quota or cost is uncertain. Use no paid units, local training, CPU fallback, credentials or Drive mount.
2. Start a 15-minute timer on connection. Run preflight immediately and stop on any mismatch. Within two minutes of preflight, with at least 13 minutes left, run the launch cell once and type the matching run ID. Never reset the timer or retry automatically.
3. Download the ZIP privately, even on failure if available. If setup fails before export, preserve the error. Disconnect and delete the runtime within 15 minutes. Record connected time, charges and teardown separately.
4. Check archive and source hashes, configuration, logs, actual target counts, checkpoint scores and samples before the next run. Preserve partial evidence separately. Only complete, uninterrupted runs at the same budget enter this comparison.

The original S01 and S02 notebooks allowed a second preflight to reset the timer. The guarded copies prevent this. To regenerate them offline, run `python3.12 -IB verification/gate4/package.py` in a disposable checkout. The [builder](../verification/gate4/package.py) validates the [corrected pilot template](../verification/gate3/MicroLM-Gate3-P01-r2.ipynb) and its embedded source before packaging the comparison runner. No pilot execution is needed.

## Training and evaluation

The [baseline](../configs/baseline.json) fixes seed 42, FP32 and the training window order. Each of 512 updates accumulates two microbatches of eight sequences, giving 2,048 targets per update and 1,048,576 per run. AdamW uses β₁ = 0.9, β₂ = 0.95, ε = 10⁻⁸ and weight decay 0.1 on matrices only. The learning rate rises linearly to 0.0003 at update 26 and decays by cosine to 0.00003. Log the global gradient norm before clipping at 1.0.

Evaluate the first 32,768 validation targets at initialization and every 64 updates. The primary endpoint is token-weighted cross-entropy at update 512. Check that standalone evaluation of the final checkpoint agrees. Generate from `Once upon a time` and `One morning, a little girl` with seed 42 reset for each prompt, temperature 1.0, no top-k filter and a limit of 64 new tokens or EOS. Preserve both samples per run.

A single seed and fixed prefix limit generalization. Equal target counts entail unequal compute. Throughput includes the first synchronized update and can change substantially with startup time. See [interpretation and deviations](../reports/RESULTS.md#scope-and-deviations) for the limits of these comparisons.
