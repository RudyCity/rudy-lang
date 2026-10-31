# Rudy Lang Native BitNet R4.3 — Linux Sanitizer, Concurrency, and Allocation-Failure Verification

**Date:** 2026-11-01 (Asia/Jakarta)
**Workspace:** `G:\project\rudy-lang`
**Verified native code HEAD:** `d6db53c` (`master`)
**Execution:** Direct, in place; no delegation, branch, or new worktree
**Decision:** Targeted Linux sanitizer gate **PASS**. Unrestricted production certification **NOT YET GRANTED**.

## What was actually verified

### Windows Release functional regression

Command: `cmake --build build --config Release --target rudy_test && ./build/Release/rudy_test.exe`

Execution ID: `cmd_1793480954337_7l2tx`.
Exit 0, all **224/224** suites passed, 0 failed, 257.77 seconds. Real native BitNet model/oracle tests passed. The Windows native source was not changed after `d6db53c`; the additional Linux-only harness is not part of `rudy_test` CMake target.

### Ubuntu WSL real sanitizer executions

Environment: Ubuntu WSL, `gcc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0`, real `models/ggml-model-i2_s.gguf` about 1.2 GB present.

Reproduction command from repository root:

```bash
bash scripts/verify-bitnet-lifecycle-sanitizers.sh all
```

Final execution ID: `cmd_1793481249582_3um59`, exit **0**.

| Sanitizer | Instrumentation | Result |
|---|---|---|
| AddressSanitizer | `-fsanitize=address` | PASS |
| UndefinedBehaviorSanitizer | `-fsanitize=undefined` | PASS |
| LeakSanitizer | `ASAN_OPTIONS=detect_leaks=1:halt_on_error=1` | PASS |
| ThreadSanitizer | `-fsanitize=thread`, `TSAN_OPTIONS=halt_on_error=1` | PASS |

All first-party source files actually linked for the harness are compiled with the sanitizer: `bitnet.c`, `model.c`, `tensor.c`, `rudy_tensor_mmap_adapter.c`, and `cpu/scalar.c`. Linux-only `-Wl,--wrap=malloc` injects deterministic registry allocation failures. The script requires a real GGUF fixture; it will fail closed instead of silently passing after skipping the model.

### Directly checked assertions in `tests/native_bitnet_lifecycle_sanitizer.c`

- Native heap KV create → free → destroy, create → zero → destroy; stack-owned repeated initialize/reinitialize/destroy.
- Heap model create/destroy and poison pointer fail-closed checks.
- 64 model-record capacity and 512 KV-record capacity: inject `malloc` failure at expansion, verify return failure, absence of false-success, exact process quota/count conservation, successful retry, and cleanup.
- Four threads, 64 rounds per thread, independent KV caches under aggregate process quota.
- Two threads, **128 rounds** of free-versus-reinit on the same caller-owned cache with barriers, checking 0-or-1 live record and exact quota after each round.
- Real GGUF binding and active model borrow: while another thread owns a borrow, free/destroy/reload are rejected; after unborrow, free then destroy succeed.
- Real GGUF caller-owned stack model: first load, reload, and free all succeed.
- Asserts remain enabled in the GCC sanitizer harness.

The last run emitted:

```
REGISTRY GROWTH OOM ROLLBACK: PASS
REAL GGUF MODEL OWNERSHIP: PASS
R4.3 SANITIZER LIFECYCLE HARNESS: PASS
PASS: address,undefined
PASS: thread
RUDY BITNET NATIVE LIFECYCLE SANITIZER GATE: PASS
```

## What is not certified

1. **Complete runtime under sanitizers:** The above is a linked lifecycle-focused harness with linker dead-section removal, **not** the entire Rudy interpreter/224-suite build under ASan or TSan.
2. **Stale raw pointers and ABA:** C APIs accept raw caller-managed pointers. A pointer used after successful heap destroy is invalid; generation bookkeeping alone cannot authenticate a stale pointer when its address has been reused. Opaque generation-tagged handles or caller-owned lifetime fences would be needed for a stronger API contract.
3. **Absolute absence of races:** TSan did not report races in tested executions; it does not prove all schedulings safe. Long-running concurrent forward/teardown, corrupt GGUF fuzzing, and memory-stress/performance certification remain outside this harness.
4. **Independent release sign-off:** This report comes from the test author. Production GO requires a separate reviewer and appropriate deployment-load proof.

## Git hygiene

Only the new harness, its reproducible runner and this verification report should be staged/committed. Original `src/stdlib/builtin_stdlib_io.c` local edit, all pre-existing untracked audit/plan files and original detached worktree are explicitly outside scope. No push authorized.
