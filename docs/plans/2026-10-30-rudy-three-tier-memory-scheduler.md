# RudyLang three-tier memory scheduler: M0–M2

Date: 2026-10-30
Branch: master

## Scope and guardrails

Do not call this real 3-tier streaming yet. Existing llama.cpp GPU layer mapping, CPU mmap and OS file cache remain separate from application-managed eviction. M1/M2 add deterministic accounting and residency metadata; they do not yet copy tensor bytes between devices.

## M0: baseline

- [x] Build Release `rudy`, `rudy_test` (exit 0).
- [x] Focused Trace JIT, ONNX, LSP 27/27, DAP 10/10.
- [x] Full local `rudy_test` sweep: **223/223 passed**, 30 Oct 2026.
- [ ] Sanitizer sweep.
- [ ] Real GGUF inference and low-memory stress test on current commit.
- [ ] Remote GitHub Actions successful runs.

## M1: accounting-only foundation

- [x] Standalone C11 memory budget module.
- [x] VRAM/RAM/disk quota accounting.
- [x] Reserve-before-release transitions; failed moves preserve source accounting.
- [x] Overflow and double-release checks.
- [x] Sources compiled by the main Rudy CMake target.
- [ ] Integrate accounting with the physical model allocation lifecycle.
- [ ] Real GPU->CPU copies, mapped file-backed storage, and I/O integrity checks.

The M1 API never allocates GPU/CPU memory or moves tensor bytes. A tier value is accounting metadata, not proof of physical residency.

## M2: residency safety foundation

Implemented:

- [x] Immutable tensor identity while a record is registered.
- [x] Stored content integrity tag and payload verification helper.
- [x] Generation counters for stale-transition rejection.
- [x] Owner/reference count.
- [x] Pin count.
- [x] In-flight I/O count.
- [x] Deterministic LRU eviction candidate selection.
- [x] Active, pinned, or in-flight tensors excluded from eviction.
- [x] Failed budget transition leaves tier and generation unchanged.
- [x] Dedicated Release tests for residency state transitions.

Still open before calling M2 complete:

- [ ] Cross-thread locking around manager mutation.
- [ ] Distinct owner tokens / diagnostics instead of aggregate owner count only.
- [ ] Physical buffer handles and lifecycle callbacks.
- [ ] Cryptographic content verification for persisted cold pages where required.
- [ ] Fault injection around interrupted transfer and rollback.

## M3 target: asynchronous page movement

Build a bounded, cancellable prefetch/eviction queue with:

1. source and destination physical handles;
2. transfer state machine: queued -> copying -> verified -> committed or rolled back;
3. priority based on predicted layer use;
4. checksum validation before residency metadata commit;
5. explicit maximum in-flight bytes;
6. Windows and Linux adapters;
7. fail-closed behavior on short read/write, cancellation, stale generation or OOM.

## M4 target: inference integration

Integrate the scheduler into the llama backend only through an ABI-safe adapter. Keep the current static layer-offload path as the default and provide an explicit feature flag / kill switch for the application-managed scheduler.

## M5 certification ladder

Test complete weights in this order: 0.5B -> 2B -> 7B -> 14B -> 32B. Record physical RAM, working set/RSS, VRAM, real storage I/O, TTFT, tok/s, p50/p95 token latency and recovery behavior. A 32B/70B claim requires complete weights and real constrained hardware.

## Verification commands

```sh
cmake -S tests/tiers -B build/tier-budget-test
cmake --build build/tier-budget-test --config Release
ctest --test-dir build/tier-budget-test -C Release --output-on-failure

cmake --build build --config Release --target rudy rudy_test -- /m:1 /v:minimal
./build/Release/rudy_test.exe
git diff --check
```
