# RML15 Linux Rust + current-source 232-suite verification — partial evidence

Date: 2026-11-03 Asia/Jakarta
Workspace: `G:\project\rudy-lang`, branch `master`, originally HEAD `c1bf019`, dirty/parallel development.
**Verdict: PARTIAL / full 232 NOT CERTIFIED / Rust native Linux NOT CERTIFIED / Rudy & Q15 release NO-GO**.

## Linux C source build and suite evidence

An isolated WSL Linux C binary was produced at `build/rml15-verification/c_build/rudy_test`. SHA256 `edb7f9b7bb4bd0a228a3452a0c8b11134fe46b31efa464e1475a2e79ef1222d7`. This binary is from the RML15 dirty source workspace, **not a reproducible clean-tree release**.

Shard 1–222 log: `build/rml15-verification/shard1-suites-1-222.log` includes an independently parsed final raw runner footer `ALL 222 TEST SUITES PASSED SUCCESSFULLY`, executed=222, passed=222, failed=0. Independently captured wrapper exit code is unavailable, so this is **raw-log PASS evidence**, not an independently signed complete release certificate.

Full BitNet inference suite 223 was **NOT VERIFIED in this RML15 run**. A previous E31 certificate cannot substitute for fresh-source execution.

Shard 224–232 was executed separately from the same Linux binary via `tools/ai/lfm3_e22_run_suite.py` with a 240-second timeout. Result file `build/rml15-verification/shard3-suites-224-232.json`: `INCOMPLETE_OR_FAILED`, `timed_out=true`, `exit_code=-9` after termination, executed=4, passed=3, failed assertions reported=0. The fourth was `testNativeLFM3ForwardSuite` while running the real 24-layer forward fixture. This is **INCONCLUSIVE TIMEOUT**, not a claimed numerical regression or successful completion. Full 232-suite certification **FAILS TO QUALIFY**; no 232/232 claim.

Immutable partial receipt: `build/rml15-verification/rml15-linux-regression-partial-evidence.json`. The separate SuperAgent delegate for Linux/Rust/232 exhausted its bounded run and reported `TIMED_OUT`, without a completion proof or generated audit; the evidence above was checked directly afterward.

## Rust Linux

The native WSL Ubuntu instance initially had neither `rustc` nor `cargo` on its PATH. Three Rust crates compile and the LoRA train crate's 8 tests pass on Windows offline, but **native Linux Rust build/tests not completed or certified**. The WSL C binary is not evidence of a Rust Linux build. An independent Linux toolchain install and `cargo test --offline` for tokenizer, safetensors and LoRA trainer in that Linux environment remain required. Build must preserve pinned original model/tokenizer and avoid tests running on the Cika DEV/TEST corpus.

## Decision

Do not relax existing thresholds or promote Q15. For Rudy, complete Rust Linux build, suite 223 real GGUF and 224–232 without timeout plus 256-token parity and GPU process memory/rollback evidence. Q15 also needs signed independent human gold and external safety evaluation. No worktree, reset, stash, commit or push was used for this verification.
