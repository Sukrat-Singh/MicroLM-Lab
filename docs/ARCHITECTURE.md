# Decoder architecture

[MicroLM](../src/microlm/model.py) is a decoder-only Transformer implemented with PyTorch tensors and autograd. The four runs share the same causal attention, rotary positions, gated feed-forward layers and tied output projection. The comparisons vary normalization or model dimensions.

## From token IDs to logits

A packed window of 129 IDs supplies 128 next-token predictions. For a short example, the window `[0, 17, 23, 1]` gives inputs `[0, 17, 23]` and targets `[17, 23, 1]`. The next window starts with the last ID as context. Positions restart at zero in each window.

Let B be batch size, T sequence length, D model width, H the number of heads, d = D/H the head width, F the feed-forward width and V the vocabulary size. The two small models use these shapes for one microbatch.

| Tensor | Shape | Small model |
|---|---|---|
| Input IDs and shifted targets, each | [B, T] | [8, 128] |
| Embeddings and residual stream | [B, T, D] | [8, 128, 192] |
| Queries, keys and values, each | [B, H, T, d] | [8, 4, 128, 48] |
| Attention scores | [B, H, T, T] | [8, 4, 128, 128] |
| Gated hidden activations | [B, T, F] | [8, 128, 512] |
| Logits | [B, T, V] | [8, 128, 2048] |

Each block normalizes its input before each branch. Both branches project back to width D so their outputs can be added to the residual stream.

```text
h = x + Attention(Norm₁(x))
y = h + SwiGLU(Norm₂(h))
```

After the final block, a separate normalization feeds a linear projection using the same V × D weight matrix as the token embedding. The embedding and linear weights start from a normal distribution with mean zero and standard deviation 0.02. The projections have no biases and the decoder uses no dropout.

## Causal attention and rotary positions

[Attention](../src/microlm/attention.py) splits each projection across four heads. Each head has even width. RoPE rotates adjacent coordinates of queries and keys, leaving values unchanged. At position p, pair j (zero-based) rotates through θ = p × 10000^(−2j/d) radians.

```text
(a, b) → (a cos θ − b sin θ, a sin θ + b cos θ)
```

The query–key dot product depends on the relative rotation of the two positions. The implementation divides scores by √d and sets future scores to negative infinity before softmax. The remaining probabilities sum to one across the current and earlier positions. Each head uses those probabilities to mix values. A linear map combines the concatenated heads.

## Normalization and SwiGLU

The [layer implementations](../src/microlm/layers.py) compute statistics across the features of each token. Both norms use ε = 10⁻⁵ and learned scales γ initialized to one.

- **RMSNorm** computes `γ × x / √(mean(x²) + ε)`, without subtracting the feature mean.
- **LayerNorm** sets `z = x − mean(x)` and computes `γ × z / √(mean(z²) + ε) + β`. The bias β starts at zero. A01 uses LayerNorm at all nine normalization sites.
- **SwiGLU** computes `down(SiLU(gate(x)) × up(x))`. Two D-to-F projections produce the gate and candidate features. Their elementwise product passes through an F-to-D projection.

## Unique trainable parameters

For L blocks with RMSNorm, the count is `VD + L(4D² + 3DF + 2D) + D`. The tied embedding contributes VD once. Each block contributes four attention matrices, three feed-forward matrices and two normalization scales. The final scale adds D. Rotary positions have no trainable weights.

| Run | Norm | D | L | F | Head width | Parameters |
|---|---|---:|---:|---:|---:|---:|
| B01 | RMSNorm | 192 | 4 | 512 | 48 | 2,164,416 |
| A01 | LayerNorm | 192 | 4 | 512 | 48 | 2,166,144 |
| S01 | RMSNorm | 128 | 2 | 352 | 32 | 664,192 |
| S02 | RMSNorm | 256 | 4 | 704 | 64 | 3,737,856 |

For B01, the embedding contributes 393,216 parameters, each block adds 442,752 and the final normalization adds 192. A01 adds (2L + 1)D = 9 × 192 = 1,728 bias parameters. The normalization comparison therefore changes both centering and affine capacity.

## Training, evaluation and recovery

[Training](../src/microlm/train.py) sums next-token negative log probabilities for each of two microbatches and divides each sum by 2,048 before backpropagation. The accumulated gradient represents the mean over the whole update. The trainer records its global norm, clips at 1.0 and applies AdamW with weight decay on matrices. The [baseline configuration](../configs/baseline.json) fixes the warmup and cosine schedule.

[Evaluation](../src/microlm/evaluate.py) divides total negative log likelihood by the number of targets, weighting each token equally. Perplexity is the exponential of this mean cross-entropy. All four runs use the same validation prefix.

At validation boundaries, [checkpointing](../src/microlm/checkpoint.py) atomically saves model and optimizer states, random number generator states, the configuration and its hash, data fingerprint, step, window and target counts, and a hash and byte length for the metrics log prefix. The step and window count determine the learning rate and position in the shuffled data. Resume checks compatibility and preserves any log suffix beyond the checkpoint separately, avoiding duplicate entries. Exact numerical agreement across hardware or software versions is uncertain.
