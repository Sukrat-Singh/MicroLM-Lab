# Project status

Last updated 2026-12-21 after Gate 2 CLI verification and independent sign-off.

## Verified
- Gate 1 decoder and unit tests exist under `src/microlm/` and `tests/`. No dataset downloaded.
- Laptop reported an Intel Core i3-1115G4 (2 physical cores / 4 logical), ~14 GiB usable RAM, integrated GPU only, ~84 GB free on the working filesystem.
- A temperature observation during the prior assessment was 92°C; no local training authorized.
- The relocated `.venv` points to uv Python 3.12.14. Its installed metadata includes torch 2.12.0+cpu and pytest 9.2.0. It lacks tokenizers 0.22.2 and has stale launchers. Do not use it for verification.

## Gates
- Gate 0 complete. Architect reviewed the design and protocol. No Git repository initialized.
- Gate 1 complete for the verified CPU snapshot. Independent reviewer and tester found no blockers.
- Gate 2 complete for the synthetic CPU snapshot. The corrected suite passed 59 tests and the separate CLI check passed all four module commands. Independent reviewer and tester found no blockers.
- Gates 3–5 have not started.

## Experiments
All planned runs B01, A01, S01, S02, A02, L01/L02 are unstarted. Only synthetic fixture results are available.

## Open decisions
- Confirm GPU provider/access, runtime, budget and artifact transfer method.
- Local runtime tests are suspended by user instruction. GPU compatibility remains unverified.
- Verify TinyStories license/terms and immutable revision.
- Freeze experiment settings only after a separately approved GPU pilot.

## Next step
Complete the Gate 2 learning checkpoint on shifted targets and packing. Obtain approval before Gate 3 planning and separate approval before launching a pilot. The private GitHub repository `Sukrat-Singh/MicroLM-Lab` was confirmed via read-only metadata on 2026-12-21. Local Git remains uninitialized. No remote connection, commit or push was made.

## Gate 2 CLI acceptance · 2026-12-21
- Sukrat supplied `~/Desktop/gate2-cli-verification.zip`, SHA-256 `ec4fe7657375a58f97d289cafb8fed483ad073463086b9ffa5ca96241ef226a0`. CRC and all 21 artifact hashes matched. The [CLI notebook](../verification/gate2/MicroLM-Gate2-CLI-3bf04e0c.ipynb) payload, returned archive identifier and 18 source files match the corrected snapshot below.
- All 11 commands exited 0. The four module commands took 17.36 seconds within a 41.74-second runner interval. Python 3.12.14, torch 2.12.0+cpu, tokenizers 0.22.2, one CPU thread. Missing NumPy warnings were non-blocking. Billing and runtime deletion cannot be verified from the ZIP.
- Synthetic preparation yielded 20 train and 19 validation windows with disjoint story hashes. Input, tokenizer, packed data and manifest hashes matched. Seed 42, FP32, two updates, eight train targets. Completed-checkpoint resume preserved the checkpoint and metrics hashes and recorded the prior attempt. The separate corrected test suite covers interrupted continuation.
- Standalone evaluation matched final validation at step 2 on eight targets, loss 5.556276321411133 and perplexity 258.85713868010015. These values verify command consistency only. No GPU or real-data evaluation. The audit used archived bytes and logs without loading the checkpoint or executing model code.

### CLI check prepared · 2026-12-21
- After preparation, Sukrat approved one fresh private free Colab CPU session, one thread, synthetic data only, at most 15 minutes. No Drive mount, GPU, TinyStories or baseline run. No job started by the lead.
- `verification/gate2/package_cli.py` produced notebook SHA-256 `cb2d81ab35f6a7d39286354be0c756ae14774bf3ac112eb012ebbe34667a0421`. Both code cells parsed statically. The embedded archive matches all 18 corrected files. The four module commands share a 120-second limit.
- Invoke the data, train and evaluate modules as separate processes. Use seed 42, context length 4, two updates of four targets and eight validation targets. Check that `--resume` at the completed checkpoint leaves the metrics and checkpoint unchanged. This checks CLI handling only. Interruption and continuation were tested separately through `fit()`.

## Gate 2 correction cycle 1 and relocation · 2026-12-21
- Recovered the 2026-12-20 Colab output at `~/Desktop/gate2-verification (1).zip`, SHA-256 `0f1d54c5142cb781fa52c8592cb07378250bc4b572257552837d083fcac1b6ca`. CRC and all seven artifact hashes matched. The earlier ZIP without the suffix covers the initial snapshot only.
- The returned archive identifier matches the payload in `verification/gate2/MicroLM-Gate2-3bf04e0c.ipynb`, SHA-256 `3bf04e0c03f000b56e930a109ef4c2e3a6c48305c3cc6a2d890236b7b1d705ae`. All 18 embedded files match the relocated tree and returned source manifest, SHA-256 `bc396161b34dfc73b8191245b39c82596f934e4ee603670300130bd0b01a1e20`.
- All eight commands exited 0. JUnit recorded 59 distinct passes in 7.61 seconds, zero failures, errors or skips. This includes 33 Gate 1 cases, seven data, four evaluation and 15 training cases. Python 3.12.14, torch 2.12.0+cpu, pytest 9.2.0, tokenizers 0.22.2, one CPU thread. One missing NumPy warning.
- The corrected tests checked AdamW beta types and elapsed time across interruption and resume. Resumed weights, optimizer state and loss trajectory matched uninterrupted training. The repeated-token fixture recorded loss 1.9579839706420898 on its first update and 1.3074963092803955 on its last, with 40 targets total. The ZIP contains JUnit and console output without raw fixture checkpoints or metrics logs. No TinyStories or GPU results.
- The integration test calls `prepare()`, `train.main()` and `evaluate.main()` directly. The interruption test calls `fit()`. Neither exercises the data argument parser or module invocation from a shell.
- Confirmed root `~/projects/MicroLM-Lab`. No Git metadata, consistent with Gate 0. No broken relative documentation links or old project paths found outside the environment. Five activation scripts and six launchers still reference the former root. Defer environment recreation until needed and approved. No local model tests, dependency changes or new jobs during recovery.
- Rechecked the Gate 1 ZIP and frozen source archive. All 14 artifact hashes and 33 JUnit passes agree with the previous record. Only `pyproject.toml` differs from that snapshot, due to the Gate 2 tokenizer pin and CPU configuration comment.

## Gate 2 implementation · 2026-12-20
- The Gate 1 decoder and four original test modules match the frozen Gate 1 archive. Dependency metadata now pins tokenizers 0.22.2. The Python 3.12 CPU dependency dry run resolved 27 packages. No installs or runtime tests were performed.
- Data preparation accepts separate JSONL exports and caller-supplied provenance. It takes the first 20,000 training and 2,000 validation rows at most, normalizes to NFC and gives validation priority on duplicate hashes. It fits byte-level BPE on retained training stories only. BOS and EOS delimit stories. Windows advance by the context length and the cache records unused tails.
- The provisional baseline in `configs/baseline.json` uses seed 42, FP32, 26 warmup updates and 512 updates of 2,048 targets each. Validation uses up to 32,768 targets in full windows. Resume uses the original output directory and preserves any log tail beyond the checkpoint separately. See README for candidate commands.
- Static tally is 59 expected cases including 33 original cases, 7 data, 4 evaluation and 15 training. The initial 18-file notebook snapshot had sorted source manifest SHA-256 `a4ebfe768d99a056e8383628cf40d64aa3eb8dfb6f4ab5db888458d245307184`. No notebook cells executed. No real dataset, training result, GPU access or billing claims.

## Gate 2 verification · 2026-12-20
- First supplied `gate2-verification.zip` SHA-256 `965a837bf943c19398f345a1553d5b29ba5d21be62bdcdb61cf1646de4379383`. CRC and seven artifact checksums matched. The embedded archive identifier `932898af7c01f3e24940f44d2a2b250614a5c117979e3873e9599f9166503689` and source manifest match the initial snapshot. Only `src/microlm/train.py` and `tests/test_train.py` differ from the corrected notebook. Independent review and test audit agree that the new timing and beta checks still need execution.
- Original snapshot only — 59 distinct passes in 7.86 s with zero failures, errors or skips. All eight recorded commands exited 0. Python 3.12.14, PyTorch 2.12.0+cpu, pytest 9.2.0, tokenizers 0.22.2 and one CPU thread. One missing NumPy warning. The synthetic repeated-token fixture recorded first and last training losses of 1.9579839706420898 and 1.3074963092803955 over 40 targets. The original resume test passed. The ZIP contains JUnit and console evidence, without raw fixture checkpoints or metrics logs. No held-out TinyStories result.
- Approved a free Colab CPU session of up to 15 minutes, synthetic fixtures only, one CPU thread and a 120-second test timeout. No authenticated Colab connection was available to the lead. Zero Gate 2 tests executed here.
- Review cycle 1 corrected elapsed-time accounting across clean interruptions and converted both AdamW beta inputs to floats in `train.py`. Existing tests in `tests/test_train.py` now cover both cases. Hard crashes can lose timing since the last durable status or checkpoint.
- The independent reviewer confirmed both fixes statically. The tester verified the regenerated archive integrity, all 18 files against disk, and the expected test counts. The corrected results are recorded above.
- Updated notebook SHA-256 `d2dc43f9599b0166ae5716319993178644efe8acdc549f349d3ddb6467cb5d67`. Current sorted source manifest SHA-256 `bc396161b34dfc73b8191245b39c82596f934e4ee603670300130bd0b01a1e20`. Expect 59 tests. The fixture calls data preparation and train/evaluate entry points directly. Module invocation, data CLI parsing and GPU commands remain unverified.

## Decision / evidence log
- 2026-12-20: chose small dense LLaMA-inspired PyTorch model rather than 150M/MoE; projected sizes 0.66M, 2.16M, 3.74M for 2048 vocab; estimates pending implementation verification.
- 2026-12-20: chose TinyStories as proposed dataset, norm ablation and equal-token scaling, with GPU-only training after approval. Protocol settings are proposed pending pilot.
- 2026-12-20 — Gate 1 setup used `uv pip install --python .venv/bin/python --only-binary :all: -r pyproject.toml --extra test` after a dry run. `uv pip check --python .venv/bin/python` found all 15 packages compatible. The developer reported successful syntax parsing of nine Python files.
- 2026-12-20 — Independent static review found no blocking decoder issues. Both norms use epsilon 1e-5. The output projection shares the embedding weight. Expected counts agree with the formula, pending runtime checks. README still describes the initial handoff and needs correction in the documentation phase.
- 2026-12-20 — Gate 1 preflight at 20:48 IST recorded an 81°C CPU package reading, triggering the 80°C stop rule. The tester separately observed 60°C, both fan readings at 0 RPM, and 313,504 KiB swap used. Cooling remained uncertain. Static inspection identified 33 expected cases. Zero tests ran, no model was imported and no pytest exit code exists. Parameter counts, numerical behavior, causal isolation and gradients remain unverified at runtime.
- 2026-12-20 — Sukrat approved changing the project cutoff from 80°C to 95°C and retrying Gate 1. All other stop conditions remain in force. During the 20:56 IST retry preflight, CPU0 package_throttle_count rose from 46,610 to 46,664 (+54). The tester subsequently saw 60–46°C over 11 samples with a stable counter and both fans reporting 0 RPM. The observed throttling triggered the independent stop rule before pytest. No model imports or tests ran. Gate 1 remains open.
- 2026-12-20 — Approved remote CPU verification only, ₹0 budget. The notebook embeds the ten-file source archive and separate verification scripts. The sorted source checksum manifest matches SHA-256 `1dafc5fca5c505f666d0a79ede3369e38400404864a77cc0fd532edfaa3b5c7c`. The reviewer checked the analytical references statically. No authenticated Colab session was accessible. No upload, remote job or local test occurred. All 33 expected cases and independent CPU probes remain unexecuted.

## Gate 1 CPU verification · 2026-12-20
- Sukrat supplied `~/Desktop/gate1-verification.zip` from Colab. ZIP SHA-256 `b8c7e8efd504a18dfb96fdf6f79f627eb46acbe4ef344239198572ac9a78e7a7`. CRC and 14 artifact hashes matched. Both scripts matched the workspace byte for byte. All ten source hashes matched the approved manifest above. The unsigned archive supports consistency checks, not independent authentication of origin.
- Recorded Linux x86-64, Python 3.12.14, PyTorch 2.12.0+cpu, pytest 9.2.0, one CPU thread. All nine commands exited 0. Runner elapsed time 33.38 s. Pytest reported 33 passed in 8.87 s (14 config, 3 attention, 3 layers, 13 model). JUnit confirmed zero failures, errors or skips. One missing NumPy warning did not block these checks.
- All 23 checks in the four seed-42 probe reports passed. Actual unique trainable counts at vocabulary 2,048 were 664,192 micro, 2,164,416 small, 3,737,856 medium and 2,166,144 small LayerNorm. Both tiny variants shared the embedding weight and had zero projection discrepancy.
- Eight suffix perturbations produced zero earlier-logit change. Maximum trimmed-prefix difference was 5.96e-8 (tolerance 1e-6). Five analytical comparisons passed at 2e-6 absolute tolerance and both decoder outputs were finite with shape [2, 5, 17].
- Shifted cross-entropy backward on tiny fixtures yielded finite, nonzero gradient norms for all 20 RMSNorm and 25 LayerNorm parameter tensors. Total L2 norms were 2.02558 and 2.00113 respectively. No optimizer step or training. Evidence review did not run local models. GPU readiness, learning, billing and session teardown remain unverified.
