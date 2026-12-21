# MicroLM Lab — repository instructions

Read README.md, docs/PRD.md, docs/ARCHITECTURE.md, docs/EXPERIMENT_PROTOCOL.md, docs/IMPLEMENTATION_PLAN.md and docs/STATUS.md before changing anything. Follow the user's global engineering orchestration protocol; these instructions complement it.

## Workflow
- Lead orchestrator: assess the repo, delegate architecture assessment to the architect, present a concrete plan and stop for Sukrat's approval before implementation.
- After approval, delegate only approved work to the developer; use independent reviewer and tester agents in parallel for verification. Never let agents edit the same files concurrently. At most two correction cycles.
- Seek approval at each development-phase gate. Do not commit, push, publish, launch remote jobs, change requirements, install packages into system Python, or incur costs without explicit approval.
- When implementation is complete, explain the maths and code to Sukrat in manageable chunks. Ask him to predict tensor shapes and explain an architectural choice before moving on. Do not claim that code generation alone constitutes understanding.
- Update docs/STATUS.md with actual evidence, decisions, blockers and next step after each verified phase.

## Non-negotiable constraints
- Laptop: Intel i3-1115G4 (2 cores/4 threads), ~14 GiB usable RAM, integrated GPU only; past thermal throttling. A reading on 2026-12-20 showed 92°C CPU while preparing the project. Do not run local sustained training or stress tests.
- Before even tiny local model tests, get explicit approval, inspect temperatures and active load; if cooling is uncertain or temperature is >=95°C, defer the tests. This is a conservative project stop rule, not a hardware safety certification. Stop local tests if the threshold is reached, telemetry is unavailable, swap increases materially or throttling occurs. Limit approved tests to 1 CPU thread, tiny fixtures and short timeouts. Never disable thermal protections.
- GPU training requires a separately approved remote environment, confirmed resource/time budget and access. Do not assume free GPU availability. No local fallback training if GPU access fails.
- Use Python 3.11 or 3.12 in an isolated environment; verify compatibility before installing. Current system Python 3.14 lacks PyTorch. Do not modify system packages.
- Implement the model with PyTorch tensor operations/autograd, not imported Transformer architectures. No copied model implementation. Cite ideas and clearly document permitted library use.
- No fabricated results, benchmark claims, generated curves, or implied paper reproduction. Report completed versus partial/skipped experiments and limitations honestly. Raw metrics are the source of truth.
- Never silently change seeds, token budgets, dataset split or experiment definitions. Record deviations in docs/STATUS.md and request approval before material changes.
