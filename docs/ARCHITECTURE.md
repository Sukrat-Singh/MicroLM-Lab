# Architecture and Technical Design

## Model
PyTorch (isolated Python 3.11/3.12 environment after compatibility verification). Write original modules using tensors, linear projections, matrix multiplication, softmax and autograd. Standard optimizer and loss functions are permitted. Do not use Hugging Face model classes, nn.Transformer, downloaded weights, or copied implementations. A third-party tokenizer library is permitted; document its exact version.

For input x of shape [B,T], embedding -> [B,T,D]. Every decoder block is pre-norm:
- h = x + Attention(Norm(x))
- y = h + SwiGLU(Norm(h))
- Final norm and tied linear projection to [B,T,V].

Attention: Q/K/V shape [B,H,T,D/H], apply RoPE to Q/K only, scale QK^T by sqrt(head_dim), mask future keys before softmax, multiply by V and project. Require even head_dim and D divisible by H. Test causal isolation, finite values, and shape handling. For v0.1 use explicit attention, not custom kernels; optimized attention may be a later experiment.

RMSNorm: x * rsqrt(mean(x^2) + eps) * weight. LayerNorm alternative centers and scales with affine weights; report the resulting parameter delta. SwiGLU: down(SiLU(gate(x)) * up(x)). All attention/FFN projections bias-free, norm parameters as required.

RoPE: use paired coordinates, consistent convention for rotating each pair, inverse frequencies based on dimension and base 10000; positions start at zero for each independent fixed-length example. Verify against small analytical cases. No learned positional embeddings in baseline.

Tie token embedding and language-model output weights; exclude duplicate storage from counts. Input and target are shifted by one token; loss averages over non-padding targets (prefer full packed sequences). No label smoothing. Weight initialization explicitly specified and tested; proposed normal std 0.02 for embeddings/linear weights and unit RMSNorm scale. No dropout in baseline.

## Configurations
Shared: vocabulary actual size <=2048 (target 2048), context 128, 4 heads, RoPE, tied embeddings.
| ID | d_model | layers | FFN hidden | heads | estimate when vocab=2048 |
|---|---:|---:|---:|---:|---:|
| micro | 128 | 2 | 352 | 4 | 664,192 |
| small / baseline | 192 | 4 | 512 | 4 | 2,164,416 |
| medium | 256 | 4 | 704 | 4 | 3,737,856 |

Count formula for bias-free baseline: V*D + L*(4*D^2 + 3*D*F + 2*D) + D. Verify using unique trainable parameters after initialization. If actual vocab differs, update counts; do not silently pad the model to a fictional parameter count.

## Data and tokenizer
- TinyStories source proposed: https://huggingface.co/datasets/roneneldan/TinyStories ; verify official source, license/terms, revision and availability before accessing it.
- Select bounded deterministic subset (initial maximum 20,000 train, 2,000 official validation stories); use fixed revision, deterministic selection and record actual counts. Preserve original split, check exact duplicate hashes across splits and document exclusions; do not use validation text for tokenizer training.
- Train BPE tokenizer on training stories only, target vocabulary 2048 including BOS/EOS and UNK. Record actual vocabulary, config and artifact SHA256. Verify special IDs and round-trip expectations. Normalize consistently; document any lossy normalization.
- Join stories via explicit separator tokens and pack into context+1 token windows, preserving story boundaries with EOS. Allow attention across adjacent stories in a packed sequence and state this choice; never pack across train/validation boundary. Deterministic shuffle/sampling. Define tail handling and record dropped tokens.
- Save split manifests and cache token IDs locally/remote; do not commit full data, secrets or third-party artifacts without permission.

## Proposed repository layout (not implemented)
    src/microlm/
      config.py          # schema & validation
      model.py           # embeddings, decoder, head
      attention.py       # RoPE & causal attention
      layers.py          # RMSNorm, SwiGLU
      data.py            # tokenizer, splitting, batching
      train.py           # schedule/optimizer/checkpoints/logging
      evaluate.py        # held-out objective and samples
      analysis.py        # derive plots from raw logs
    configs/             # baseline, ablation, scaling configs
    tests/               # unit + integration correctness checks
    scripts/             # reproducible training/evaluation entry points
    runs/                # raw logs & checkpoints (ignored by default)
    reports/             # curated results and plots; no fake examples
    docs/                # planning and learning notes
    pyproject.toml       # dependency versions after verification

## Interfaces / invariants
- Train CLI accepts config, data directory, output directory, explicit device and optional resume. Fail rather than silently fall back to CPU from a requested GPU.
- Training metrics: update step, cumulative actual train tokens, train loss, LR, preclip gradient norm, elapsed seconds, recent tokens/sec, device memory when available. Eval records separate held-out loss, perplexity, number of evaluated tokens, step and train tokens.
- Checkpoint includes model, optimizer, scheduler state, RNG state and data iterator state (or exactly reconstructible position), canonical config/hash, step, cumulative tokens. Validate compatibility, atomic write, resume tests. Exact reproducibility across hardware is not promised.
- Evaluation uses model.eval(), inference/no grad, token-weighted loss, same fixed val batches for every paired run. Autoregressive sampling uses configurable temperature, top-k and seed and stops on EOS/max tokens.
- Exclude expensive run and dataset downloads from unit tests. Avoid implicit network or automatic training at import time.

## Learning checkpoints
Explain tensor shapes and causal masking; derive parameter counts, RMS normalization and RoPE rotation; explain cross-entropy/perplexity, AdamW, clipping and scheduler; explain why equal-token comparison differs from equal-compute comparison.
