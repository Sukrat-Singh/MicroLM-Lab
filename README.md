# MicroLM Lab

A decoder-only Transformer built from PyTorch tensor operations to study how normalization and model size affect TinyStories training at equal token exposure. The decoder combines causal attention, rotary positions, pre-normalization, SwiGLU and tied embeddings.

[Results](reports/RESULTS.md) · [Measurements](reports/TABLES.md) · [Run manifest](reports/run_manifest.json) · [Learning notes](docs/LEARNING_NOTES.md) · [Project closure](PROJECT_CLOSURE.md)

**Gates 1 and 2 passed on CPU.** The corrected snapshot passed all 59 tests and a separate four-command check using synthetic stories. **Gate 3 passed** with a 10-update TinyStories pilot on a Tesla T4. **All four core Gate 4 runs completed.** The medium RMSNorm model had the lowest held-out loss (3.6646) and the micro model the highest update throughput (101,572 targets/s). For the small model at 1,048,576 training targets, validation cross-entropy was 3.8672 for RMSNorm and 3.8467 for LayerNorm. Both used seed 42. The throughput ranking changed when the first update was excluded. See [the evidence log](docs/STATUS.md).

![Training and validation loss for all four comparisons](reports/figures/loss.svg)

These results describe one seed and a fixed validation prefix. Generated text remained weak. The project makes no production or scaling-law claim.

## Start here

1. Read [AGENTS.md](AGENTS.md).
2. Read the [PRD](docs/PRD.md), [architecture](docs/ARCHITECTURE.md), [experiment protocol](docs/EXPERIMENT_PROTOCOL.md) and [implementation plan](docs/IMPLEMENTATION_PLAN.md).
3. Check [status](docs/STATUS.md).

## Offline analysis

From the repository root, use isolated Python 3.11 or 3.12. The first command tests the analysis without private data. The second requires all four original private ZIPs in `runs/<ID>/gate4-<ID>.zip` (for example `runs/B01/gate4-B01.zip`). No dependencies, training or downloads are needed for these two commands.

```sh
python3.12 -IB tests/analysis/test_analysis.py -v
python3.12 -IB scripts/analyze.py
```

The script checks the pinned archives, source, metrics and comparison controls before replacing the tables, four SVGs, manifest and private sample appendix (`runs/analysis-samples.json`). Checkpoints are hashed as bytes. A clean checkout omits the private archives. New GPU runs produce different archives and cannot substitute for these originals. Keep the data, samples, archives and checkpoints private.

## Gate 4 GPU notebooks

B01, A01, S01 and S02 are complete. Use only the guarded copies below. Original local scale notebooks allowed repeat preflight. See [the session guard limitation](docs/STATUS.md) before any reuse. Each notebook requires separate launch approval, free GPU quota and review of the preceding evidence. Use only one notebook per fresh session.

| Order | Notebook | Model | Expected evidence |
|---|---|---|---|
| 1 | [B01](verification/gate4/guarded/MicroLM-Gate4-B01.ipynb) | Small RMSNorm baseline | `gate4-B01.zip` |
| 2 | [A01](verification/gate4/guarded/MicroLM-Gate4-A01.ipynb) | Small LayerNorm, 1,728 additional parameters | `gate4-A01.zip` |
| 3 | [S01](verification/gate4/guarded/MicroLM-Gate4-S01.ipynb) | Micro RMSNorm | `gate4-S01.zip` |
| 4 | [S02](verification/gate4/guarded/MicroLM-Gate4-S02.ipynb) | Medium RMSNorm | `gate4-S02.zip` |

The notebooks embed the verified source and need no GitHub credentials or Drive mount. The builder command is `python3.12 -IB verification/gate4/package.py`. It regenerates only the guarded copies without training. The GPU path uses the provider’s Python 3.12.16, torch 2.11.0+cu128, CUDA 12.8 and PyArrow 18.1.0 with tokenizers 0.22.2 in a private environment. The [protocol](docs/EXPERIMENT_PROTOCOL.md) fixes the preprocessing hashes, initialization seed, schedule, token budget and sample prompts.

After approval, confirm 15 free minutes remain within the aggregate budget. Start a timer when connecting. Run preflight immediately on the [P01 software stack](docs/STATUS.md). Stop on a mismatch. Only confirm the matching run ID within two minutes of preflight and with at least 13 minutes left. Download the ZIP privately even on failure if available. Disconnect and delete the runtime within 15 minutes and report actual connected time. A failure before setup may produce no ZIP. Save the error and stop for review.

## Gate 2 commands

The [targeted CLI notebook](verification/gate2/MicroLM-Gate2-CLI-3bf04e0c.ipynb) verified data preparation, training, resume and evaluation via `python -m` on Colab CPU. Resuming a completed two-update fixture left the checkpoint and metrics unchanged. Standalone evaluation matched final validation exactly. The Python API tests separately verified continuation after interruption.

### CPU suite reference

These commands cover the current checkout including Gate 5 analysis tests. The historical 59 passes cover the Gate 2 snapshot. The CPU dependency pins use torch 2.12.0+cpu. Use a fresh, approved remote environment only. Local runtime tests remain suspended and the moved laptop environment has stale paths.

```sh
uv venv --python 3.12.14 .venv
uv pip install --python .venv/bin/python --only-binary :all: -r pyproject.toml --extra test
uv pip check --python .venv/bin/python
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
timeout 120s .venv/bin/python -m pytest -vv -ra -o junit_family=legacy --junitxml=gate2.xml
```

### CLI reference for a separate approved GPU environment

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

## References
- Eldan & Li (2023), TinyStories: https://arxiv.org/abs/2305.07759
- Touvron et al. (2023), LLaMA: https://arxiv.org/abs/2302.13971
- Su et al. (2021), RoFormer: https://arxiv.org/abs/2104.09864
- Zhang & Sennrich (2019), RMSNorm: https://arxiv.org/abs/1910.07467
- Shazeer (2020), GLU Variants Improve Transformer: https://arxiv.org/abs/2002.05202

This is an independently implemented small-scale investigation inspired by those works, not an exact reproduction of their reported results.
