# MicroLM Lab

How much does model size matter when every decoder sees the same million training targets? MicroLM Lab compares three Transformer sizes and two normalization methods on TinyStories. The implementation uses PyTorch tensor operations and autograd for a decoder built from scratch.

[Research report](reports/RESULTS.md) · [Measurements](reports/TABLES.md) · [Run manifest](reports/run_manifest.json) · [Architecture](docs/ARCHITECTURE.md) · [Project closure](PROJECT_CLOSURE.md)

## Results

All four runs completed 512 updates on a Tesla T4. The primary endpoint was final validation cross-entropy (CE), measured in nats per target. Perplexity is the exponential of CE. Throughput covers all training updates and excludes evaluation and checkpointing.

| Run | Decoder | Parameters | Final CE | Perplexity | Targets/s | Peak MiB |
|---|---|---:|---:|---:|---:|---:|
| B01 | Small RMSNorm | 2,164,416 | 3.86717 | 47.81 | 48,740 | 155.50 |
| A01 | Small LayerNorm | 2,166,144 | 3.84671 | 46.84 | 53,304 | 155.54 |
| S01 | Micro RMSNorm | 664,192 | 4.23667 | 69.18 | 101,572 | 85.49 |
| S02 | Medium RMSNorm | 3,737,856 | 3.66455 | 39.04 | 54,668 | 200.53 |

![Training and validation cross-entropy over 1,048,576 targets for each decoder](reports/figures/loss.svg)

**Did the baseline learn?** B01 validation CE fell from 7.66220 to 3.86717 on the same held-out targets. The eight final text samples still showed weak grammar.

**What changed with LayerNorm?** A01 finished 0.02046 nats per target below B01. Its nine additional bias vectors added 1,728 parameters. Mean gradient norm before clipping rose from 1.2061 to 1.2284. One paired seed cannot establish a general advantage.

**What did a larger model buy?** Among the RMSNorm runs, S02 achieved the lowest loss and S01 processed the most targets per second. Equal token exposure required different amounts of compute. Estimated training work rose from 4.18 to 23.52 TFLOP across the three sizes, using the rough proxy of six times parameters times training targets.

![Validation loss by parameter count and estimated training work for the three RMSNorm models](reports/figures/scale.svg)

**Timing caveat.** B01 spent 2.85 seconds on its first update. Excluding that update from every run moved B01 ahead of both A01 and S02 in throughput. The full-run rates above remain the primary measurements. Peak memory is PyTorch allocation during fit.

[Throughput sensitivity](reports/figures/throughput.svg) · [Gradient norms before clipping](reports/figures/gradients.svg)

## Experimental controls

- **Data.** The first 20,000 training and 2,000 validation stories came from separate splits of a [pinned TinyStories revision](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/data). Exact normalized story hashes were disjoint. Near duplicates remain possible.
- **Tokenizer and targets.** Byte-level BPE learned a 2,048-token vocabulary from training stories alone. Each split was packed separately. Every 129-token window supplied 128 next-token targets. Attention could cross story boundaries inside a window.
- **Optimization.** Each run started fresh with seed 42, FP32, the same shuffled window order and 1,048,576 training targets. Two microbatches of eight sequences produced 2,048 targets per update. AdamW used linear warmup, cosine decay and global gradient clipping.
- **Evaluation.** Initial validation and checks every 64 updates used the first 32,768 validation targets. Findings describe this fixed prefix and one seed. The short feasibility pilot was excluded.

See the [frozen protocol](docs/EXPERIMENT_PROTOCOL.md) for exact controls, [baseline configuration](configs/baseline.json) for optimizer settings and [experiment runner](verification/gate4/experiment.py) for the changes between runs.

## Decoder architecture

The diagram expands one pre-normalized block. Each block receives the previous block's output. The micro model uses two blocks and the small and medium models use four.

```mermaid
flowchart TD
    T["Token IDs"] --> E["Token embedding"]
    subgraph Block["Decoder block · repeat for each layer"]
        X["Block input"] --> N1["Norm"]
        N1 --> A["Causal multi-head attention · RoPE on Q and K"]
        A --> H((+))
        X --> H
        H --> N2["Norm"]
        N2 --> F["SwiGLU feed-forward network"]
        F --> Y((+))
        H --> Y
    end
    E --> X
    Y --> N["Final norm"]
    N --> P["Linear projection"]
    E -. shared weights .-> P
    P --> L["Next-token logits"]
```

All models use four attention heads. The [attention implementation](src/microlm/attention.py) rotates query and key pairs, divides dot products by the square root of the head dimension and masks future keys before softmax. [Decoder blocks](src/microlm/model.py) use RMSNorm throughout except in A01, where LayerNorm replaces every normalization, including the final one. The output projection reuses the token embedding matrix. The [learning notes](docs/LEARNING_NOTES.md) derive parameter counts and walk through a training step.

## Setup and verification

Run commands from the repository root with Python 3.11 or 3.12. Start with the offline tests on a clean checkout. They need only the standard library.

### Offline analysis

```sh
python3.12 -IB tests/analysis/test_analysis.py -v
```

To regenerate the measurements, figures and manifest, the original private ZIPs must be present at `runs/<ID>/gate4-<ID>.zip` for all four runs. A clean checkout intentionally omits these archives. With those files available, use the following command.

```sh
python3.12 -IB scripts/analyze.py
```

The script validates archive hashes, source fingerprints, metrics and comparison controls. It hashes checkpoint bytes without loading models and writes the exact sample appendix privately to `runs/analysis-samples.json`. New GPU runs cannot replace the pinned archives. See [GPU reproduction](docs/GPU_REPRODUCTION.md) for the separate approval, environment and evidence requirements.

### Synthetic CPU suite

Use a fresh approved remote Linux environment with `uv`. The project laptop remains restricted from runtime tests under the [repository safeguards](AGENTS.md). This suite uses synthetic fixtures and requires no private evidence or GPU.

```sh
uv venv --python 3.12.14 .venv
uv pip install --python .venv/bin/python --only-binary :all: -r pyproject.toml --extra test
uv pip check --python .venv/bin/python
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
timeout 120s .venv/bin/python -m pytest -q -ra tests/test_*.py
```

The historical CPU snapshot recorded 59 test passes and a separate [four-command CLI check](verification/gate2/MicroLM-Gate2-CLI-3bf04e0c.ipynb). The subsequent offline review verified five analysis tests on both supported Python versions and reproduced the tables and figures from private archives. See the [evidence log](docs/STATUS.md) for the scope of each check.

The [CPU workflow](.github/workflows/ci.yml) runs the synthetic suite, offline tests and selected Ruff checks on Python 3.11 and 3.12. It requires manual dispatch after explicit approval and confirmation of free runner minutes. No hosted CI pass is claimed.

## Repository guide

| Path | Contents |
|---|---|
| [src/microlm/](src/microlm/) | Decoder, data preparation, training, evaluation and checkpoint recovery |
| [configs/](configs/) | Frozen baseline settings |
| [tests/](tests/) | Model, data, training, evaluation and analysis tests |
| [verification/](verification/) | Historical verification notebooks and guarded GPU launchers |
| [scripts/](scripts/) | Offline archive validation and figure generation |
| [reports/](reports/) | Scientific report, tables, figures and run manifest |
| [docs/](docs/) | [Requirements](docs/PRD.md), [implementation plan](docs/IMPLEMENTATION_PLAN.md), design and experiment records |

## References and license

- Eldan & Li (2023), [TinyStories](https://arxiv.org/abs/2305.07759)
- Touvron et al. (2023), [LLaMA](https://arxiv.org/abs/2302.13971)
- Su et al. (2021), [RoFormer](https://arxiv.org/abs/2104.09864)
- Zhang & Sennrich (2019), [RMSNorm](https://arxiv.org/abs/1910.07467)
- Shazeer (2020), [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)

The original software and accompanying documentation use the [MIT License](LICENSE). Dependencies and [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) have their own terms. Dataset files, checkpoints, generated text and raw experiment archives are excluded from this repository.
