# MicroLM Lab v0.1 · Project closure

23 December 2026 · Local Gate 4 and Gate 5 handover · Parent commit `5185db7`

## Decision

**GO for local engineering closure.** Independent review and offline testing passed with no unresolved P0 or P1 items. This local checkpoint includes the research report and reproduction tools. The learning walkthrough and session accounting remain open. Pushing, publishing, releasing and running new training require separate approval.

## What the project established

The hand-built decoder learned next-token prediction on the fixed TinyStories validation prefix. B01 cross-entropy fell from 7.6622 to 3.8672 nats per target. At the same 1,048,576 training targets, A01 used LayerNorm and 1,728 additional parameters and finished 0.02046 nats lower. S02 had the lowest final loss (3.6646). S01 processed the most targets per second during updates. Excluding the first update reverses the ordering of B01 against both A01 and S02.

All four runs used seed 42 and the same tokenizer and validation data. These observations support a descriptive comparison only. The four fits took 99.48 seconds in aggregate, including model initialization, batch transfers, validation and checkpointing. This sum excludes environment setup, data preparation and evidence downloads. It cannot establish total project time or GPU session duration.

## Acceptance against the [PRD](docs/PRD.md)

| Scope | Evidence and disposition |
|---|---|
| R1–R2 · Model and data | [Architecture](docs/ARCHITECTURE.md) and [implementation](src/microlm/) cover the causal decoder, training-only BPE and split-specific packing. The shared manifest records 20,000 training and 2,000 validation stories with disjoint exact hashes. Near duplicates remain possible. |
| R3–R4 · Training and tests | [Tests](tests/) and [evidence log](docs/STATUS.md) cover training, validation, interrupted continuation and the CLI. The historical repeated-token fixture fell from 1.9580 to 1.3075 training loss. |
| R5–R7 · Experiments | [Results](reports/RESULTS.md), [tables](reports/TABLES.md) and [manifest](reports/run_manifest.json) cover B01, A01, S01 and S02. P01 was a separate feasibility pilot. |
| R8 · Optional | A02 and L01/L02 skipped. Replication on additional seeds is future work. |
| R9 · Handover | [Setup and reproduction](README.md), [protocol](docs/EXPERIMENT_PROTOCOL.md) and [learning notes](docs/LEARNING_NOTES.md). Independent understanding requires the owner's walkthrough and answers. |

## Verification evidence

- **Independent sign-off.** The reviewer checked the scientific claims, archive hashes, sample handling and guarded notebook payloads. The tester independently verified 44 core artifact hashes, 2,048 updates, 36 evaluations and eight samples. The tester reproduced all 11 generated files byte-for-byte in a temporary copy, including the private sample appendix. The [offline instructions](README.md#offline-analysis) identify the required inputs.

- **Historical CPU evidence.** The corrected Gate 2 run recorded 59 passes, zero failures, errors or skips, plus a separate four-command CLI check. Both embedded 18-file snapshots matched the checkout during the audit. The original result ZIPs were unavailable for fresh review. No local model tests or remote reruns were performed in Gate 5.
- **Archive audit.** All five root archives matched their private copies and the recorded SHA-256 values. The 55 artifact entries, 59 source entries and 25 command exits checked across those archives agreed. Each core run logged 512 updates and nine evaluations on 32,768 targets each. Standalone sample scores matched the final loss. These checks establish internal consistency. They do not authenticate the provider or independently recreate the corpus or checkpoints.
- **Installation.** Fresh disposable environments resolved 27 binary packages on CPython 3.11.16 and 3.12.14 after registry access. The offline cache alone was insufficient on 3.11. The 3.12 CPU dependencies installed and `uv pip check` passed for all 27. The 3.11 dependency check was a dry run. The existing relocated environment remains untouched.
- **Offline analysis.** Five tests passed on each of CPython 3.11.16 and 3.12.14. The checks include missing and altered archives, incomplete and reordered metrics, invalid numbers, comparison controls and timing arithmetic. A separate coordinate check matched 4,144 chart observations to the logs and archived parameter counts within the SVG rounding precision.
- **Lint.** Ruff 0.17.7 passed on `scripts/` and `tests/analysis/`. The wider `ruff check --isolated src scripts tests verification` reported 49 findings outside the new analysis code. Most concern import ordering and collection syntax. The resume test uses its inner function immediately within the loop, and the Gate 1 runner checks exit codes explicitly. No evidence of a result-changing defect was found. Broad cleanup would change source fingerprints and is deferred.

## Custody and limitations

Keep the original ZIPs under `runs/<ID>/` backed up privately. Anyone with the handover alone can inspect the findings and run the synthetic analysis checks. Exact regeneration requires the private input archives. Do not distribute checkpoints, story data, generated samples or provider logs with a public snapshot. Review permissions and the selected files before any future publication.

S02 started before independent review of S01. The original scale notebooks allowed repeated preflight, so elapsed time could reset. Their separate launch lock remained exclusive. The signed-off payload hashes cover the experiment code only. Whether preflight was repeated is unknown. Use the guarded launchers only after separate approval and a fresh quota check.

Connected minutes across attempts, charges, runtime deletion and total human effort remain unverified. No claim of meeting the proposed time or cost limits follows from run timestamps. Sample quality remained weak. This is a small research exercise with no production-readiness or paper-reproduction claim.
