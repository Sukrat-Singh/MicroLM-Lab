# Experiment Protocol — preregistered proposal

**No experiments have been executed.** Values below are candidate settings, frozen after an approved GPU pilot. Any changes are logged, justified, and approved before comparative runs.

## Environment and budget
- Do not run sustained training on the laptop. See AGENTS.md. Verify provider access, GPU model, available memory, storage/quota, runtime and cost before requesting user approval. No credentials in repo or automatic paid provisioning.
- Proposed remote budget: up to 90 GPU minutes, zero expenditure unless separately approved. Stop before exceeding approved budget. Preserve checkpoints/logs on interruption; never present interrupted runs as complete.
- First run a short, approved GPU pilot (e.g., 10–20 updates, model/data sanity checks), measure actual tokens/s and peak memory; use measured throughput to determine feasible equal token budget. Pilot excluded from reported comparative results.
- For five-hour scope, reduce number of runs rather than distort comparisons, or explicitly lower the shared token budget before starting comparison. No CPU fallback.

## Shared design
| Setting | Proposed value |
|---|---|
| Corpus | Fixed, checksummed TinyStories subset |
| Tokenizer | Same train-only BPE artifact, vocab target 2048 |
| Sequence length | 128 |
| Batch | 16 sequences/update, microbatch 8 x accumulation 2 if supported |
| Target training tokens | 1,048,576 (512 updates at 2048 tokens/update); provisional after pilot |
| Validation cadence | Initial, every 64 updates, final; same fixed val token set, proposed up to 32,768 tokens |
| Optimizer | AdamW, beta1=0.9 beta2=0.95, eps=1e-8; weight_decay=0.1, explicit parameter-group policy (exclude norm and bias) |
| Learning rate | peak 3e-4; linear warmup 5% of updates then cosine decay to 3e-5 |
| Gradient clipping | global norm 1.0; log preclip norm |
| Seeds | 42 initially; if available repeat paired runs using seed 123 |
| Precision | FP32 default; approved common precision for all comparable runs; if AMP used, unscale before clipping |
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

Until real data exists, use the status file only; do not create placeholder numerical results.
