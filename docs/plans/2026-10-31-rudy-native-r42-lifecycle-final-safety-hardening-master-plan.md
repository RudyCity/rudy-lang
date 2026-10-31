# Rudy Lang — R4.2 Native BitNet Final Lifecycle & Concurrency Safety Hardening Master Plan

Date: 2026-10-31 (Asia/Jakarta)
Status: **APPROVED FOR IMPLEMENTATION; PRODUCTION NO-GO until gates below pass**
Workspace: `G:\project\rudy-lang`
Branch: `master`
Starting HEAD: `a89f258` — `fix(native-ai): harden BitNet R4 lifecycle ownership and KV cache release gates`
Scope: Native BitNet C11 lifecycle, KV object ownership and teardown. **No R5 generation or R6 AVX2 implementation.**

## 0. Context and baseline

R4.1 delivered a working Release build and passing targeted native inference suite **1/1**, plus **224/224** full tests, recorded in `docs/audits/2026-10-31-rudy-native-r41-lifecycle-ownership-remediation-verification.md`. That demonstrates test-covered functional correctness, **not** safe concurrent teardown. This plan follows an independent source inspection of committed `a89f258`; line references below apply to that commit and may move during implementation.

The existing live-object registries protect registry/counter state but they do **not** make memory lifetime atomic. The current public C APIs expose raw, mutable pointers and several void-return functions cannot signal a rejected lifecycle operation. Do not overstate production or thread-safety certification.

## 1. P0 findings to close — reproduce before patch

### P0-01: Destroy-after-rejected-free (use-after-free)

`src/ai/native/bitnet.c`, approximately lines 442–446: `rudy_bitnet_kv_cache_destroy(kv)` calls `rudy_bitnet_kv_cache_free(kv)`, then unconditionally calls `free(kv)`. But `kv_cache_free` deliberately returns early if a different thread has an active `kv_cache_begin_op` guard (lines 508–525). Result: the cache struct can be freed while another thread still holds and accesses it.

**Required behavior:** destroy must never release the struct or its K/V buffers if another operation is active. Design an unambiguous internal checked-free/checked-destroy status or safe refcount/deferred teardown, and ensure the external ABI contract remains intentional. A detached/destroy-pending transition must reject new operations and complete teardown only when existing operations safely quiesce. Do not change void API signatures silently; if a bool-return API is added, include versioned or checked entry points and adapt every caller.

**Acceptance tests:** barrier-controlled worker holds a cache operation; foreign thread attempts destroy; no heap free or registry removal while held; after owner ends, safe destroy can complete; no use-after-free, double free, leaked quota or stale registry. Include heap-created and stack-owned cache distinctions; never free stack storage.

### P0-02: Zero-after-rejected-free and the two-step TOCTOU

`rudy_bitnet_kv_cache_zero(kv)` currently reads a registry boolean, calls `rudy_bitnet_kv_cache_free(kv)`, then unconditionally `memset(kv,0,sizeof(*kv))` (approximately lines 297–307). If free is rejected because another thread owns the cache, the zero operation still wipes fields in the live object, creating possible use-after-free, memory corruption, and corrupted quota accounting. The unlocked gap between registry check and cleanup is also a TOCTOU race.

**Required behavior:** validation, state transition and revocation of other operations must be one coherent lifecycle transaction. On a blocked zero, object and process accounting **must remain unchanged**. Consider a checked `try_zero` entry point returning false; legacy void `zero` should fail closed, never mutate a live object when unsafe, and must not inspect uninitialized bytes. Repeat for first-init, reinit, free and reset/truncate entry points wherever the same check→unlock→mutate pattern exists.

**Acceptance tests:** deterministic foreign-thread zero attempt during active forward/guard; immutable cache fields, live registry, allocations, and counters; then successful zero after quiescence; poison/uninitialized first-use object is still safe.

### P0-03: Model free reads unregistered/poison memory

`rudy_bitnet_model_free(model)` at approximately lines 874–883 unregisters `model` then evaluates `model->base.mapped_file.address != NULL` even if it was **never registered**, reading indeterminate or poisoned memory and possibly invoking the native unbind on a forged mapping. Similar risks apply to `rudy_bitnet_model_destroy`, `model_init`, `model_reload`, and failed partially bound loads.

**Required behavior:** never inspect indeterminate caller fields for ownership. Track legitimate partial-load resource ownership with a dedicated internal state, or explicitly unbind partial resources in the loading routine before any public free path. Unbind only if an internal ownership proof says it is safe, and make unregistered free a safe no-op (optionally zero only for known initialized storage). Test poisoned model structs, failed bind and metadata validation, successful repeated load/reload, and double-free, confirming no leaked mappings/handles and no crashes.

## 2. P0 cross-cutting invariants

- **Single linearization point:** guard acquisition, transition to CLOSING, registry reference revocation, quota release and free must be correctly ordered, not separate racing check/act windows. Make concurrent destroy/free/zero/init/reinit/forward behavior deterministic and fail-closed.
- **No raw-pointer identity ABA loophole:** an address reused for a different generation must not inherit an old record. Evaluate generation/owner tokens, allocated-on-heap tracking, and registry lifetime; document what raw public struct misuse cannot be guaranteed safe against.
- **No deallocate while borrowed:** full `forward_token`, `forward_prefill`, `forward_layer`, `reset`, `truncate` must respect the same lifetime guard, including nested re-entrant calls and *all error returns*. The owner cannot accidentally free itself mid-operation via nested helpers.
- **Precise accounting:** every successful cache reserve released **exactly once**, with no underflow masking, no reset while live/closing, no quota leak on alloc failure, no incorrect double decrement.
- **ABI consistency:** inspect every callsite. Retain supported exported signatures unless all callsites and compatibility are addressed. Prefer checked additions and fail-closed wrappers for void functions over an undocumented breaking API.
- **Model lifetime:** if models can be freed concurrently with inference using them, enforce model borrowing/quiescence or explicitly forbid via safe owner-state gate. Do not claim complete thread safety if only KV lifetime is guarded.
- **Protect caller data:** never infer initialized/owned by reading garbage bytes, never free arbitrary pointers, never free stack-allocated structs through a generic destroy.
- **Cross-platform:** Windows MSVC Release and POSIX C11 pthread paths must remain buildable; avoid platform assumptions in `pthread_t` representation.

## 3. Execution phases and deliverables

**M0 — Evidence and reproduction.** Capture HEAD/status, read source and actual callsites. Add deterministic *negative tests first* that fail/crash the old code in an isolated or sanitizer-safe manner; avoid destabilizing the test runner with uncontrolled crashes. Record exact original failure mechanism. No worktree.

**M1 — Ownership state machine.** Introduce an internally validated state with safe admission, use, closing and reclamation. Fix P0-01 and P0-02 across all lifecycle paths. Keep lock-order well-defined; avoid holding global quota lock over expensive forward/heap allocation. Test contention with handshakes, not timing-only sleeps.

**M2 — Model lifetime.** Fix P0-03 for invalid, poison, partial bind and successful mmap. Ensure all error paths clean up allocated native model resources once and no unregistered memory read occurs. Explicitly handle a model in use by a forward caller.

**M3 — Regression and failure injection.** Add matrix: (a) destroy foreign-owned cache, (b) zero foreign-owned cache, (c) free/reinit race, (d) repeated/poison free and model load/free, (e) allocation-failure rollback and quota conservation, (f) 4-thread deterministic contention and 100+ repeat runs where feasible. Ensure existing actual-model English/Indonesian oracle behavior does not regress; no fabricated oracle parity.

**M4 — Verification report.** Produce `docs/audits/2026-10-31-rudy-native-r42-lifecycle-concurrency-safety-verification.md` with code references, exact commands, exit codes and test logs, unsolved issues and production decision. Run at minimum:
- `cmake --build build --config Release --target rudy_test`
- `.\\build\\Release\\rudy_test.exe --filter testNativeInferenceSuite`
- `.\\build\\Release\\rudy_test.exe` — all 224 suites
- `git diff --check`
- Linux/ASan/UBSan/TSan **if tools available**, otherwise explicitly `NOT RUN`.

**M5 — Independent re-audit.** A separate review from the implementer must inspect the entire staged diff and challenge lifetime/TOCTOU, ABA, pointer ownership, and counter invariants. Save to `docs/audits/2026-10-31-rudy-native-r42-independent-reaudit.md`. Do **not** declare production GO based on implementing agent's self-assessment. In the first delegation, agent may prepare an audit-ready report and request an independent review; the separate review should run only **after** the implementer stops writing.

## 4. Release decision / exit criteria

A change may be committed as `fix(native-ai): harden BitNet R4.2 teardown and model ownership` only when: (1) every P0 reproduction test passes and is meaningful, (2) Windows Release build PASS, (3) targeted native PASS, (4) full 224/224 PASS, (5) `git diff --check` clean, (6) commit explicitly stages **only scoped files** and preserves unrelated user work, and (7) verification report states exact known limitations. No push without explicit further instruction.

**PRODUCTION GO requires additional independent sign-off** of the full safety contract, including toolchain/sanitizer and sustained load coverage. Any unresolved use-after-free or uninitialized-pointer dereference means **NO-GO**, even with 224/224 green.

## 5. Strict repository constraints for delegation

1. Work in `G:\project\rudy-lang` on `master`, starting `a89f258`. **DO NOT CREATE WORKTREE OR BRANCH.** Do not touch the existing detached `.kilo/worktrees/spangle-hoverfly`.
2. Never run broad `git reset`, `git clean`, `git stash`, `checkout` or restore operations that discard dirty state.
3. **Preserve** unrelated existing `M src/stdlib/builtin_stdlib_io.c` and every existing untracked audit/plan file. Do not stage any such file.
4. Scope code edits to `include/rudy/ai/native/bitnet.h`, `src/ai/native/bitnet.c`, `tests/test_suite_native_inference.c`, plus directly necessary native files only with documented justification; use the new R4.2 report and independent report names above.
5. At most **one writing agent** in the same main workspace. Never parallelize file edits from two agents. No push.
6. Fail closed if tools fail or tests fail. Do not fabricate PASS, commit or certification. Do not label a partial fix complete.
