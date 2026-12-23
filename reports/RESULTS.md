# TinyStories at one million training targets

After training on the TinyStories training split, the small baseline improved its next-token predictions on a fixed prefix of the separate validation split. The medium model achieved the lowest final validation loss. The micro model processed the most targets per second. The two small models finished within 0.021 nats per target of one another.

[Measurements](TABLES.md) · [Resolved configurations and hashes](run_manifest.json) · [Protocol and reproduction](../docs/REPRODUCTION.md)

## Design

The primary endpoint was final cross-entropy (CE) after 512 updates. We asked whether held-out loss would fall, whether normalization would affect training dynamics and how parameter count would trade off against loss and runtime at equal token exposure.

Each run started fresh on a Colab Tesla T4 with driver 580.82.07, Python 3.12.16, torch 2.11.0+cu128, CUDA 12.8, PyArrow 18.1.0 and tokenizers 0.22.2. The [exporter](../verification/gate3/pilot.py) checked the first train and validation shard digests at [TinyStories revision f54c09f](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/data). Ordered prefixes retained 20,000 training and 2,000 validation stories with disjoint exact NFC hashes. The byte-level BPE tokenizer learned 2,048 entries from train alone. Each split used independent 128-target windows, with attention across story boundaries. Manifest and tokenizer hashes matched across runs.

Each update accumulated two eight-sequence microbatches in FP32. Seed 42 controlled initialization and training window order. AdamW used betas 0.9 and 0.95, epsilon 1e-8 and weight decay 0.1 on matrices. The learning rate rose linearly to 0.0003 at update 26, then decayed by cosine to 0.00003. We clipped global gradient norm at 1.0. Initial evaluation and eight checks 64 updates apart used the first 32,768 validation targets. The measured endpoint came from the final checkpoint in every case.

## 1. Did B01 learn?

Validation CE fell from 7.6622 to 3.8672 nats per target, a 49.53% decline. Perplexity fell from 2,126.43 to 47.81. The raw training series shows noise from changing batches. Each validation point represents the same target set.

![Training and validation loss at each logged token count](figures/loss.svg)

The eight final samples remained grammatically weak. Both prompts, “Once upon a time” and “One morning, a little girl”, used seed 42 reset per prompt, temperature 1, no top-k filtering and a 64-token ceiling or EOS. All generated 64 tokens. B01 shared 30 consecutive generated IDs across prompts, so these samples offer limited independent evidence of quality. Offline analysis reconstructs the exact text, IDs and decoding settings from each archive’s two sample files and writes them privately to `runs/analysis-samples.json`.

## 2. How did LayerNorm change training?

A01 added nine 192-element bias vectors (+1,728 parameters) and centered each normalized activation. All other configuration fields matched B01. A01 finished at 3.84671 CE versus 3.86717 for B01, a 2.03% reduction in perplexity. Mean preclip norm rose from 1.2061 to 1.2284. The threshold was exceeded on 442 updates versus 435. Peak PyTorch allocation changed from 155.50 to 155.54 MiB. Measured throughput favored A01 across all updates but reversed after removing startup. One pair cannot establish a general speed or loss advantage.

![Preclip norms for the normalization pair and the two other sizes](figures/gradients.svg)

## 3. What did scale buy?

Across S01, B01 and S02, increasing the model size from 0.66M through 2.16M to 3.74M parameters lowered final CE from 4.2367 through 3.8672 to 3.6646. S02 used 200.53 MiB of peak allocated GPU memory versus 85.49 MiB for S01. The dense training work proxy, six times parameters times training targets, increased from 4.18 to 23.52 TFLOP. This estimate omits explicit attention costs and does not measure hardware operations. Equal token exposure therefore compares different compute budgets.

![Final validation loss versus parameter count and estimated work](figures/scale.svg)

Throughput is total training targets divided by the sum of synchronized update durations, reconstructed as 2,048 divided by each logged rate. The four fits took 99.48 seconds in total, including model initialization, batch transfers, validation and checkpointing. This excludes environment setup, data preparation and evidence downloads. Neither timing measure captures the connected session. Peak memory measures PyTorch allocation during fit only.

![All-update throughput and the sensitivity to omitting update one](figures/throughput.svg)

B01 spent 2.85 seconds on its first update compared with about 0.23 seconds for A01 and 0.24 seconds for S02. Excluding only that update moved B01 ahead of both. We retain all updates as the primary result. The ordering is sensitive to startup across these separate T4 sessions.

## Scope and deviations

All four comparisons completed, totaling 4,194,304 training targets with repeated exposure across runs. The separate 10-update P01 pilot tested feasibility. The optional learned-position experiment (A02) and learning-rate variants (L01/L02) were skipped.

S02 ran before independent review of S01. In the original S01 and S02 notebooks, repeating preflight could reset the session timer. The archives cannot establish whether that occurred, total connected minutes, teardown or charges. The [guarded notebooks](../docs/REPRODUCTION.md#running-the-four-comparisons) prevent a second preflight in the same runtime.

A single seed, a fixed validation prefix and exact-only duplicate checks limit generalization. These three sizes cannot establish a scaling law. A future study could replicate the normalization pair across seeds and standardize timing warmup. No follow-up experiments are part of these results.
