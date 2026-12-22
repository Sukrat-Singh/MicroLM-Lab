# Experiment protocol · frozen 2026-12-22

The [P01 pilot](STATUS.md) completed on a Tesla T4. It is excluded from every comparison. The original baseline budget and priority order are retained. Material changes require documented approval before execution.

## Run plan
- Begin with a fresh B01 using [baseline.json](../configs/baseline.json). Never resume from P01. Check the B01 evidence and remaining quota before A01, then S01 and S02 in order. Keep the common token budget fixed and skip lower-priority runs if needed. No launch is authorized by this plan.
- Recreate the P01 subset from TinyStories revision `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64` using the same ordered 20,000/2,000 prefixes and preprocessing. Before training verify manifest SHA-256 `d84ac79bd0da1db0c30e960ddbf6481408aae74c29ce5f14616614fb988d12d6` and tokenizer SHA-256 `d4bd78d383031ae46ee6df46e387a684acc78ae8a673ceab91524fd0433eb87e`. Stop on mismatch. Reuse identical prepared artifacts for paired runs.
- Use the final checkpoint for sample generation. Fix the prompts to `Once upon a time` and `One morning, a little girl`, seed 42 per prompt, temperature 1.0, no top-k filter and at most 64 new tokens or EOS. Preserve all samples.
- Use the same GPU type and software stack for timing comparisons. Record any deviation and limit claims accordingly.

## Environment and budget
- Do not run sustained training on the laptop. See AGENTS.md. Verify provider access, GPU model, available memory, storage/quota, runtime and cost before requesting user approval. No credentials in repo or automatic paid provisioning.
- Proposed remote budget: up to 90 GPU minutes, zero expenditure unless separately approved. Stop before exceeding approved budget. Preserve checkpoints/logs on interruption; never present interrupted runs as complete.
- P01 measured 10,691 training targets/s and 155.5 MiB peak allocated on the small model. Reserve time for costs outside updates and confirm the remaining budget including previous sessions.
- For five-hour scope, reduce number of runs rather than distort comparisons, or explicitly lower the shared token budget before starting comparison. No CPU fallback.

## Shared design
| Setting | Frozen value |
|---|---|
| Corpus | Fixed, checksummed TinyStories subset |
| Tokenizer | Same train-only BPE artifact, vocab target 2048 |
| Sequence length | 128 |
| Batch | 16 sequences/update, microbatch 8 x accumulation 2 |
| Target training tokens | 1,048,576 (512 updates at 2048 tokens/update) |
| Validation cadence | Initial, every 64 updates, final; same fixed val token set, first 32,768 targets |
| Optimizer | AdamW, beta1=0.9 beta2=0.95, eps=1e-8; weight_decay=0.1, explicit parameter-group policy (exclude norm and bias) |
| Learning rate | peak 3e-4; linear warmup for 26 updates then cosine decay to 3e-5 |
| Gradient clipping | global norm 1.0; log preclip norm |
| Seeds | 42 initially; if available repeat paired runs using seed 123 |
| Precision | FP32 for all planned runs |
| Evaluation | token-weighted cross entropy, exp(loss), fixed prompts and generation settings |

Use same dataset iteration order and tokenizer across paired runs, update count, effective batch, sequence length, precision, schedule, seed and criterion. Do not cherry-pick checkpoints; primary endpoint is fixed-budget final validation loss. Report best val loss separately if relevant.

## Run matrix (priority order)
| Run | Config | Changed factor | Required evidence |
|---|---|---|---|
| B01 | small+RMSNorm+RoPE | baseline | raw logs, final held-out loss and samples |
| A01 | small+LayerNorm+RoPE | norm type only, small affine-count change | paired loss/norm curves, count delta |
| S01 | micro+RMSNorm+RoPE | parameter scale | equal-token endpoint and speed |
| S02 | medium+RMSNorm+RoPE | parameter scale | equal-token endpoint and speed |
| A02 | small+RMSNorm+learned positions | optional positional encoding | note added position table and count delta |
| L01/L02 | small baseline | optional peak LR 1e-4 / 1e-3 | comparative curves, subject to budget |

If only B01 completes, report baseline only. A paired comparison requires both complete to the same token budget; partial runs may be compared at their common observed prefix only with explicit disclosure. Three model sizes can illustrate limited empirical trends, not establish a scaling law or generalize to frontier models.

## Metrics and artifact contract
Each run has a unique directory and immutable resolved config, environment/software versions, git revision or working-tree fingerprint, data/tokenizer hashes, timestamps, seed, training and eval logs, actual tokens, hardware details, checkpoints and run outcome (complete/partial/failed/skipped; reason). Record wall time and training throughput separately from data prep/eval. Report peak allocated GPU memory when available; avoid conflating it with total board usage. Verify hashes before copying back.

Plots must be generated only from actual logs: train and val CE vs cumulative train tokens; preclip grad norm vs step; final val loss vs parameter count/compute estimate; tokens/s vs parameter count; optionally loss vs elapsed time. Label run ids, units, seed count and incomplete runs. For N parameters and T training tokens, 6*N*T is a rough dense training FLOP proxy (not measured FLOPs; ignores exact attention and other costs). Do not fit a scaling exponent from three points.

## Interpretation
Perplexity = exp(token-weighted held-out CE). Lower loss on the same tokenizer/split can be compared; loss across different tokenizers cannot be compared directly. Runtime is hardware dependent. One seed is descriptive, not statistical significance. If replicated, report mean and individual runs, not hide variance. Include anomalies, data quality, limitations and any protocol deviation.

## Report template
1. Hypothesis and experimental controls.
2. Hardware, versions, data provenance and exact configs.
3. Table of completed/partial/skipped run outcomes, actual observed metrics, runtime and budget.
4. Logs/figures generated programmatically, plus sample outputs with seed and decoding settings.
5. Interpret results, confounders and failures; propose follow-up experiments.
6. Reproduction commands and artifact locations.

Keep pilot evidence separate from all comparison tables and plots.
