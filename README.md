# MicroLM Lab

A resource-constrained research engineering project investigating training dynamics of small LLaMA-inspired language models.

**Gates 1 and 2 passed on CPU.** The corrected snapshot passed all 59 tests and a separate four-command check using synthetic stories. **Gate 3 passed** with a 10-update TinyStories pilot on a Tesla T4. The full baseline and comparisons have not started. See [the evidence log](docs/STATUS.md).

## Research objective

Build a decoder-only Transformer from scratch using PyTorch tensor operations, train on a documented subset of TinyStories when an approved GPU is available, and compare training dynamics under controlled data/token budgets. The focus is reproducible experiments rather than claiming a large pretrained or production-ready model.

## Start here

1. Read [AGENTS.md](AGENTS.md).
2. Read the [PRD](docs/PRD.md), [architecture](docs/ARCHITECTURE.md), [experiment protocol](docs/EXPERIMENT_PROTOCOL.md) and [implementation plan](docs/IMPLEMENTATION_PLAN.md).
3. Check [status](docs/STATUS.md).

## Gate 2 commands

The [targeted CLI notebook](verification/gate2/MicroLM-Gate2-CLI-3bf04e0c.ipynb) verified data preparation, training, resume and evaluation via `python -m` on Colab CPU. Resuming a completed two-update fixture left the checkpoint and metrics unchanged. Standalone evaluation matched final validation exactly. The Python API tests separately verified continuation after interruption.

### CPU suite reference

These commands document the full suite for reproducibility. No rerun is needed for the current snapshot. Use a fresh, approved remote environment only. Local runtime tests remain suspended and the moved laptop environment has stale paths.

```sh
uv venv --python 3.12.14 .venv
uv pip install --python .venv/bin/python --only-binary :all: -r pyproject.toml --extra test
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
timeout 120s .venv/bin/python -m pytest -vv -ra -o junit_family=legacy --junitxml=gate2.xml
```

### Provisional real-data commands

For real data, first verify the source, terms and immutable revision. Supply two separate UTF-8 JSONL files in source order with one story per line under the `text` key. Set `SOURCE` and `REVISION` to their verified values. The preparation command reads local files only.

```sh
.venv/bin/python -m microlm.data --train data/train.jsonl --val data/validation.jsonl \
  --output data/prepared --source "${SOURCE:?}" --revision "${REVISION:?}"
```

The tokenizer learns from training stories only. Each split is packed independently. At context 128, each window supplies 129 IDs and advances by 128. Inputs omit the last ID and targets omit the first. Attention can cross EOS inside a window.

The baseline configuration is frozen for Gate 4. It requires a separately approved GPU environment and compatible PyTorch build. Run the resume command only for an interrupted run with the original configuration and data.

```sh
python -m microlm.train --config configs/baseline.json --data data/prepared --output runs/B01 --device cuda
python -m microlm.train --config configs/baseline.json --data data/prepared --output runs/B01 --device cuda \
  --resume runs/B01/checkpoint.pt
python -m microlm.evaluate --data data/prepared --checkpoint runs/B01/checkpoint.pt --device cuda
```

## References
- Eldan & Li (2023), TinyStories: https://arxiv.org/abs/2305.07759
- Touvron et al. (2023), LLaMA: https://arxiv.org/abs/2302.13971
- Su et al. (2021), RoFormer: https://arxiv.org/abs/2104.09864
- Zhang & Sennrich (2019), RMSNorm: https://arxiv.org/abs/1910.07467
- Shazeer (2020), GLU Variants Improve Transformer: https://arxiv.org/abs/2002.05202

This is an independently implemented small-scale investigation inspired by those works, not an exact reproduction of their reported results.
