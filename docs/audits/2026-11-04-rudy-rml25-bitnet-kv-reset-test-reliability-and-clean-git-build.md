# Rudy Lang RML25 — BitNet KV reset concurrency and pinned Git archive verification

**Date:** 2026-11-04 (Asia/Jakarta)
**Repository:** `G:\project\rudy-lang`
**Base pushed commit:** `d1c7523fc7a3e789df934d01c72ecf12df1837bc` (`master`)
**Scope:** Native BitNet and LFM3 core verification, not Smart Seller; no new Git worktree.

## Problem and remediation

RML24 observed an intermittent Linux failure in `testBitNetKVCacheConcurrency` at `main_resets_succeeded > 0`. The old test used `volatile int` cross-thread start/stop flags and assumed that the main thread must win at least one of 200 lock races. Neither C11 `volatile` nor a sequence of `sched_yield()` calls provides such a guarantee.

RML25 modifies **only the test** (`tests/test_suite_native_inference.c`): both threads now enter and exit the contested reset phase through the existing platform-independent `TestBarrier` (mutex/condition variable on POSIX; critical section/condition variable on Windows). The worker performs 200 bounded attempts and records success/conflict counts. Once the main thread completes its own 200 attempts, it synchronizes with the worker. Both worker and main must independently **succeed resetting the same live cache after handoff**. Failed nonblocking attempts during contention are allowed and do not count as memory corruption or a liveness failure.

This is **test synchronization/liveness correction**, not a change to BitNet production KV cache runtime or a claim of starvation-free in-race acquisition. Existing quota, rollback, ownership and fail-closed checks remain.

## Fresh builds

- Windows: MSVC Release `build/rml25-bitnet-tests/win/rudy_test.exe`, isolated build, 232 suites registered.
- Linux: GCC Release `/tmp/rml25-bitnet-tests/linux/rudy_test`, SHA-256 `1b278277706148b045add8075b8ed36be0d2c8468028ae6c5259a6b92ae9ee9e`, 232 suites registered.
- The original RML23/RML24 binary paths and evidence were not overwritten.
- All real GGUF fixtures were read-only copies into Linux ext4, checked against original model hashes.

## Post-remediation evidence

| Scope | Result | Qualification |
|---|---|---|
| Linux BitNet core repetition | **30/30 PASS** | Same new binary and real I2_S GGUF; diagnostic partition only |
| Windows BitNet core | **PASS** | Same patched test on fresh Windows binary; diagnostic partition only |
| Reusable runner smoke | **PASS** | `tools/ai/rml25_bitnet_concurrency_stress.py` produces SHA-bound JSON receipt |
| Linux native full suite 223 | **PASS, numeric exit 0** | Real GGUF, actual R0–R5, complete assertions, 0 SKIP |
| Linux suites 1–222 | **222/222 PASS, exit 0** | Separate process |
| Linux suites 224–232 | **9/9 PASS, exit 0** | Real LFM3 Q4 fixture required |
| Pushed commit Git source + pinned QuickJS/llama headers | **Build PASS**, 232 registered | Git archive is not a worktree; submodules from exact pinned commits |
| Pushed commit Git archive LFM3 suite 224–232 | **9/9 PASS, numeric exit 0** | Real LFM3 Q4 fixture required |

**Total Linux RML25:** 232/232 suites passed across three disjoint runs, NOT a monolithic 232-suite process. The full BitNet suite runs against the patched test in the current working source; the Git-archive compile and 9-suite proof run against the pushed base commit.

In the 30-run Linux core stress campaign, the main thread won **0/200 in-race reset attempts on every run**, while the worker won 200/200; both successfully reset after the synchronized handoff. This explicitly reproduces why the old `main_resets_succeeded > 0` assertion could fail even though cache state remained valid. The new assertion protects the *post-contention liveness* property; it does not certify fairness inside the contention window.

### Clean source and submodules

Pure `git archive` did not include `third_party/quickjs` or `third_party/llama.cpp` because they are Git submodules; building it as-is failed for the missing headers `libunicode.h` and `llama.h`. The audit hydrated the QuickJS tree and llama.cpp public header folders via `git -C <submodule> archive HEAD` **only after confirming submodule HEAD equals the exact gitlink SHA in the main commit**. The resulting build succeeded. This is reproducibility with correctly pinned submodules, **not a statement that Git archive alone is self-contained**.

### Remaining gates

- LFM3 Q6_K and Q8_0 E33-F top-1 gates remain **9/12 FAIL** against locked minimum **10/12**. No threshold change and no independent blind human-gold certification.
- A regression suite passing does not prove fairness, starvation prevention, throughput or p95 on 4-vCPU/8-GiB Instabox hardware.
- The BitNet full-run receipt's wall-clock seconds and internal suite timer differ; treat both as diagnostics **not performance benchmark evidence**.
- Windows latest-source **full suite 223** is not part of this RML25 replay; Windows latest-source core only is verified. Previous Windows RML24 full suite 223 exit0 pertains to the earlier test version.

**Production release: NO-GO.** Source changes in RML25 are bounded to test reliability and verification only. No global CLI was replaced and no other agents' dirty files were staged.

## Evidence files

- `build/rml25-bitnet-tests/linux-core-stress30.json` — 30-run raw stress receipt.
- `build/rml25-bitnet-tests/linux-full223-verified.receipt.json` and `linux-full223-verified.log` — real BitNet full suite 223.
- `build/rml25-bitnet-tests/linux-first222.exit.txt`/`linux-first222.log`, `linux-tail9.exit.txt`/`linux-tail9.log`.
- `build/rml25-bitnet-tests/clean-git-archive-lfm3-tail9-verified.receipt.json` and `clean-git-archive-lfm3-tail9-verified.log`.
- `build/rml25-bitnet-tests/clean-archive-pinned-submodules-build.log` — source archive + pinned dependencies build.
- `build/rml25-bitnet-tests/windows-core1.log`, `generic-runner-one.json`.
- `docs/audits/2026-11-04-rudy-rml25-bitnet-concurrency-evidence.json` — portable summary with hashes/checks.
