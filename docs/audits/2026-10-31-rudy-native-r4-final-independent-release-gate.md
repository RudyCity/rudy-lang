# Rudy Lang R4 — Independent Release-Gate Re-Audit

Date: 2026-10-31 (Asia/Jakarta)
Project: G:\project\rudy-lang; branch master; source review baseline 21a8ca8

## Decision

**Native R4 functional verification: PASS. Unrestricted production certification: NO-GO.**

This is a separate review of Agy's final in-place patch, not a rerun of the implementing agent's interpretation. The verified source artifact at build/r4_final_full.stdout.log reports 224/224 regression suites PASS, 0 failed, 193.75 seconds; Agy's targeted native suite reports 1/1 PASS, exit 0, 155.53 seconds. Source inspected: include/rudy/ai/native/bitnet.h, include/rudy/ai/native/tensor.h, src/ai/native/bitnet.c, src/ai/native/tensor.c, tests/test_suite_native_inference.c.

## Confirmed improvements

- Aggregate KV quota counters are guarded by SRWLOCK on Windows and pthread mutex on POSIX. Reservation precedes heap allocation and failure rolls the reservation back; accounting reset refuses while caches are live.
- The unsized BitLinear public wrapper was removed. Checked API callers supply explicit input/output/scratch capacities.
- Public direct-layer forward now rejects positions unequal to committed KV length.
- GGUF parsing uses two passes, architecture-scoped metadata and stricter model dimensions/quantization/schema checks.
- Tests include four-thread KV admission contention and cleanup, lifecycle cases, malformed metadata, full 30-layer inference, and English/Indonesian prompts.

## Residual issues requiring closure

### P0-R1 — Lifecycle misuse can leak memory and corrupt accounting

In src/ai/native/bitnet.c, rudy_bitnet_kv_cache_init_budget unconditionally memset-zeros the caller's cache struct during first-init; invoking it on a live allocated cache instead of rudy_bitnet_kv_cache_reinit_budget loses the original K/V pointers and their reservation, so active-cache and allocated-byte counters remain inflated. rudy_bitnet_kv_cache_zero can similarly wipe a live struct; rudy_bitnet_model_load or model_init can wipe an already-bound model without unbinding. The first-init change avoids reading uninitialized C memory, but does not make incorrect reuse safe. Both structs remain public and mutable; heap create/destroy APIs are not opaque handles. Production guard: use explicit ownership API or registered/opaque handles with misuse-rejection tests and clean lifetime transitions.

### P1-R2 — Counter locking does not make a shared cache thread-safe

KV quota reservation is serialized, but simultaneous free/reinit/forward/reset on the same cache and shared scratchpad remain unsynchronized. Define and enforce per-session ownership or serialize all operations on each cache.

### P1-R3 — Quota covers KV only

set_process_kv_quota_bytes(0) disables quota. It does not cap mapped model, scratchpads, GGUF parsing, tokenizer, or worker resources. Lowering the quota does not retroactively free allocations. At 4096 tokens each F32 KV session needs 629,145,600 bytes (600 MiB). Production requires an explicit nonzero admission policy plus global RSS and fair scheduling.

### P1-R4 — Numerical parity and GGUF coverage still limited

Hamlet English prompt has 10/10 top-token order match against external oracle. Indonesian prompt top-1 token ID 42 matches: F32 top-1 logit delta ~0.038, F32 top-2 delta ~0.505, top-4/5 ranking reversal, and I8_S top-1 delta ~0.352 relative to external F32 oracle. No intermediate tensor oracle or broad multilingual corpus. Optional/missing RoPE/rms metadata can pass due to conditional checks on >0; need metadata completeness policy and fuzzing.

### P1-R5 — Portability, sanitizers, and stress

The report demonstrates a Windows Release build. Linux native C11, ASan/UBSan/TSan, runtime fault injection and deterministic high-contention repeats were not independently re-verified on this final patch. The concurrency test's assertion total_rejected>0 depends on scheduling; replace with barrier-controlled contention.

## Release and Git guidance

The improvements may be committed as scoped **R4 hardening**, not as a production certificate. Do not promote the runtime to unrestricted production until P0-R1 and the remaining release gates are closed. Staged files are restricted to the five R4 source/header/test files plus the agent's report and this independent audit. Do not stage the unrelated existing src/stdlib/builtin_stdlib_io.c or previous untracked plans/audits. No new worktree, branch, or push.
