# Product and Research Requirements — v0.1

## Goal and constraints
In approximately five hours of active work, aim to deliver a tested small-language-model implementation and, conditional on GPU access, at least one genuine training run and a compact scientific report. The time estimate is a planning target, not a guarantee.

Primary user: Sukrat, engineering student building ML research engineering depth. He must be able to explain architecture, training, experimental controls and limitations independently.

## Research questions
1. Does a small LLaMA-inspired decoder learn next-token prediction on a clean held-out TinyStories subset?
2. At equal token exposure, what happens to validation loss, gradient norms, speed and memory when RMSNorm is replaced by LayerNorm?
3. At equal token exposure, how do three parameter budgets trade validation loss against compute and runtime?

## Priorities
| ID | Priority | Requirement |
|---|---|---|
| R1 | Must | Handwritten decoder: causal multi-head attention, RoPE, RMSNorm, SwiGLU, tied token/output embeddings, residuals, logits. |
| R2 | Must | Data preparation, train-only tokenizer, deterministic splits, packing and causal next-token targets. |
| R3 | Must | Training/evaluation CLI, reproducible config, AdamW, cosine schedule, gradient clipping, checkpoint/resume, JSONL/CSV metrics. |
| R4 | Must | Model correctness tests and tiny integration test; run only on approved safe local or remote environment. |
| R5 | Conditional must | Approved GPU baseline, documented token throughput, train/val loss, perplexity, samples, environment and raw evidence. If blocked, mark experimental results unavailable rather than inventing them. |
| R6 | Should | Paired RMSNorm versus LayerNorm ablation at equal tokens; report parameter difference and limitations. |
| R7 | Should | Micro/small/medium comparison at equal tokens; report compute and runtime. |
| R8 | Could | RoPE versus learned positions or learning-rate sweep only after R5–R7, subject to remaining budget. |
| R9 | Must | README with exact commands, results report, run manifest and learning notes. |

## Non-goals
150M model or MoE pretraining, distributed training, GPU kernel engineering, model-serving product, GUI, exhaustive scaling laws, broad hyperparameter search, state-of-the-art quality. No claim of reproducing TinyStories/LLaMA paper numbers. No public release without approval.

## Acceptance criteria
- Requirements R1–R4 and R9 implemented and checked against tests/review; report any unmet item as such.
- Train/val data leakage controls: split at story level before tokenization and packing; tokenizer learned on train only; record provenance/hash.
- Baseline learns on a tiny fixture in a bounded, approved test; real held-out evaluation uses a fixed, separate validation set.
- GPU results, if obtained, have valid artifact hashes, exact configs, token counts, hardware details, seeds, loss curves and explicit partial/complete status.
- Ablations change only their intended factor, or record unavoidable differences.
- No fabricated curves, numerical results, or claim of significance from one seed.
- Report actual time, limitations, reproducibility instructions and unresolved risks. A delayed or unavailable GPU blocks empirical claims, not code verification.

## Decision authority
This document is the proposed v0.1 scope. The user approves each phase before execution. Architect may recommend changes but not silently expand scope.
