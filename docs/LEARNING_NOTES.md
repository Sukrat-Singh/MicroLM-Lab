# Walking through MicroLM

## 1. Follow one prediction

[Data preparation](../src/microlm/data.py) learns a byte-level vocabulary on training stories. BOS and EOS mark boundaries in each split. For a toy context of three and IDs `[0, 17, 23, 1]`, inputs are `[0, 17, 23]` and targets are `[17, 23, 1]`. The next window reuses 1 as context. Each full window therefore contributes three new targets.

In [attention](../src/microlm/attention.py), four heads split the small model's width of 192 into 48 features each. RoPE rotates adjacent query and key coordinates through position-dependent angles. For a pair (a, b), the result is (a cos θ − b sin θ, a sin θ + b cos θ). The dot product then depends on relative rotation. Divide the dot product by √48 and set future scores to negative infinity before softmax. Each row becomes a distribution over the current token and its past.

**Predict before reading the code.** For eight sequences of 128 input IDs, what are the shapes of Q, the attention score matrix and the final vocabulary logits? Why must the future mask precede softmax?

## 2. Count parameters once

[Decoder blocks](../src/microlm/model.py) normalize before each branch and add each branch output back to the residual stream. [RMSNorm](../src/microlm/layers.py) multiplies x by a learned scale and divides by √(mean(x²) + 10⁻⁵). LayerNorm first subtracts the mean and adds a learned bias after scaling. SwiGLU gates the up projection by SiLU of another projection, then maps back to model width.

For vocabulary V, width D, depth L and hidden width F, the RMSNorm count is

`VD + L(4D² + 3DF + 2D) + D`.

The four attention projections contribute 4D² and the feed-forward projections contribute 3DF. The two block scales and final scale contribute (2L + 1)D. Small uses V=2,048, D=192, L=4 and F=512, giving 2,164,416 unique trainable values. The language-model head reuses the embedding matrix.

**Explain the choice.** Why tie the head to the embedding, and how much capacity would a separate bias-free head add? Where do the extra 1,728 parameters in A01 come from?

## 3. Reconstruct an update

[Training](../src/microlm/train.py) sums the negative log probability of each true next token. Each of two microbatches contributes its sum divided by 2,048, so accumulated gradients represent one full update. Global norm clipping rescales gradients above 1 before AdamW applies moving averages of gradients and squared gradients. Weight decay is separate and applies to matrices. Warmup increases the initial learning rate gradually and cosine decay makes late updates smaller.

[Checkpointing](../src/microlm/checkpoint.py) pairs model, optimizer, RNG state and progress with a hash of the committed log prefix. The schedule and shuffle position can be reconstructed. Resume preserves any uncommitted suffix separately.

[Evaluation](../src/microlm/evaluate.py) divides total loss by total targets. If two tokens each have probability ½ and a third has probability ¼, mean CE is (2 ln 2 + ln 4) / 3 ≈ 0.924 nats. Perplexity is exp(CE) ≈ 2.52. Averaging two batch means equally would overweight the single-token batch.

**Check your reasoning.** Why divide each microbatch sum by 2,048? What would an interrupted run risk counting twice? Why can equal-token runs differ in compute and elapsed time?
