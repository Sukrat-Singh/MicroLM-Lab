# Implementation plan and approval gates

Approximate active work target: 5 hours. GPU scheduling/runs may exceed it. Global orchestration protocol applies. Each numbered milestone requires explicit permission before development moves forward; use TDD where practical, preserve changes, and record evidence.

| Gate | Target | Work | Exit evidence |
|---|---|---|---|
| 0 | 10–20 min | Lead audits repo + environment; architect independently reviews PRD, design, safety, dependencies and test plan. | Present concise plan, risks, decisions and STOP. No installation or coding before user approval. |
| 1 | 60 min | Developer builds configs, RoPE, attention, norms, FFN, decoder and unit tests. | Independent review and tests in approved safe environment; actual parameter counts, tensor-shape and leakage tests. |
| 2 | 60–75 min | Data preparation, tokenizer, training/eval, checkpointing, logging, fixture tests. | Reproducible tiny smoke test, eval weighting, train-only tokenizer and resume checks; verified commands. |
| 3 | 30 min | Design remote invocation, export run package, verify GPU availability and time/cost budget; user approves launch separately. | Approved GPU pilot, throughput/memory estimate, frozen protocol and run plan. Stop if access/quotas fail. |
| 4 | 60–90 GPU min | Execute baseline first, then norm ablation, then scale runs in order; preserve evidence after each. | Raw logs, config, outcome, artifact hashes and evaluation. Skip optional runs if constrained. |
| 5 | 30–45 min | Analysis scripts, figures, scientific report, README instructions and learning walkthrough. | Each chart matches raw logs; reviewer/tester independent sign-off; explicit gaps. No publish without approval. |

## Test acceptance checklist
- Config rejects invalid dimensions, odd head dimension, incorrect vocab/context and invalid budgets.
- RoPE known rotation, shape/device/dtype, norm finite behavior, SwiGLU output shape.
- Future-token perturbation does not alter earlier logits; shared prefix produces same earlier logits.
- Output shape, tied embeddings, unique parameter count, gradients all finite, no unintended parameters.
- Small hand-calculated next-token target and cross-entropy example; deterministic fixture batch.
- Train/val stories disjoint; no validation material in tokenizer fit; tiny cache round-trip and token IDs within vocab.
- Bounded overfit fixture lowers loss (fixed seed); skip if unsafe instead of claiming test passed.
- Eval loss weighted by target tokens, no gradient updates; perplexity computed correctly.
- Training token counters, accumulation, scheduler and clip behavior checked; exact resume on deterministic short CPU fixture if safe/approved; otherwise document what remains unverified.
- Checkpoint mismatch rejected; partial runs handled honestly; missing metrics cause clear error.
- Plot/report functions read actual logs, use common comparisons, do not fill missing runs.

## Developer and verification handoffs
Architect: inspect docs, identify ambiguities and challenge experimental validity; propose tasks and acceptance tests without modifying repo.
Developer: implement only approved gate; report changed files, commands, caveats and any new decision. No unapproved installs or jobs.
Reviewer: inspect correctness, privacy, reproducibility, research claims and PRD alignment; enumerate findings by severity.
Tester: independently run approved bounded tests; report commands, versions, exit codes, skipped tests and reasons. No resource escalation without approval.
Lead: resolve findings with developer and reverify affected checks, maximum two cycles; update docs/STATUS.md, request next gate.

## Learning commitments
After each implementation gate, explain one small source module to Sukrat, show relevant equations and a worked example, and give 2–3 short comprehension questions. Let him implement or modify at least one module/test himself if he wishes. Avoid presenting a generated repo as personal expertise.
