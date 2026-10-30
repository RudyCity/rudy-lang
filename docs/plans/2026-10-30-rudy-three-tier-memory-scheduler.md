# RudyLang three-tier memory scheduler: M0–M3 foundation

Date: 2026-10-30
Branch: master

## Scope and guardrails

Do not call this real 3-tier streaming yet. Existing llama.cpp GPU layer mapping, CPU mmap and OS file cache remain separate from application-managed eviction. M1–M3 now provide accounting, thread-safe residency metadata, a bounded transfer state machine, managed asynchronous workers, chunked file prefetch, and an OS mmap/page-prefetch adapter. No llama tensor adapter is enabled yet; CUDA/VRAM transfer primitives are available behind the scheduler adapter boundary.

## M0: baseline

- [x] Build Release `rudy`, `rudy_test`.
- [x] Focused Trace JIT, ONNX, LSP 27/27, DAP 10/10.
- [x] Full local `rudy_test` sweep: **223/223 passed**, 30 Oct 2026.
- [ ] Sanitizer sweep.
- [ ] Real GGUF inference and low-memory stress test on current scheduler commit.
- [ ] Remote GitHub Actions successful runs.

## M1: accounting foundation

- [x] Standalone C11 VRAM/RAM/disk memory budget module.
- [x] Reserve-before-release transitions.
- [x] Overflow and double-release protection.
- [x] Sources compiled by the main Rudy CMake target.
- [ ] Wire budgets to physical llama allocation lifecycle.

A tier budget remains accounting metadata. It does not prove physical residency.

## M2: thread-safe residency safety

Completed foundation:

- [x] Immutable tensor identity while registered.
- [x] Runtime content integrity tag and payload verifier.
- [x] Generation counters reject stale transitions.
- [x] Anonymous reference ownership plus distinct owner tokens.
- [x] Pin count and in-flight I/O state.
- [x] Cross-thread manager locking on Windows and pthread platforms.
- [x] Snapshot APIs for concurrent readers.
- [x] Deterministic LRU eviction candidates.
- [x] Active, pinned, or in-flight tensors excluded from eviction.
- [x] Atomic transfer commit/abort helpers.
- [x] Concurrent acquire/release stress test.
- [x] Physical source/destination handles and lifecycle callbacks exist at the M3 transfer boundary.

Still deliberately deferred:

- [x] Persisted cold-page SHA-256 metadata and verification for the file-to-RAM adapter.
- [ ] Real device buffer ownership and llama tensor handles.
- [x] Cooperative mid-copy cancellation and short-read cleanup across real file I/O.

## M3: bounded transfer queue foundation

Implemented:

- [x] Thread-safe bounded queue.
- [x] Priority scheduling with FIFO sequence tie-break.
- [x] Explicit maximum outstanding bytes.
- [x] Duplicate active transfer rejection per tensor.
- [x] State machine: queued -> copying -> verified -> committed.
- [x] Failure path: copy/verify failure -> rolled back.
- [x] Queued cancellation.
- [x] Residency metadata commits only after payload verification.
- [x] Failed copy or verification preserves source tier and generation.
- [x] Callback-based physical source/destination handles.
- [x] Dedicated tests for byte budget, priority, cancellation, successful commit, copy failure, and verification failure.
- [x] Queue statistics snapshot for worker idle detection.
- [x] Managed worker pool consumes jobs asynchronously and preserves transfer commit/rollback semantics.
- [x] Mmap source adapter performs bounded chunk copies after OS page-prefetch hints.
- [x] CUDA adapter supports injectable backends for deterministic failure/rollback tests and the production cudaAutograd backend.
- [x] Hardware CUDA autograd/device smoke suite passed on the current machine.

Not yet implemented:

- [x] Managed cross-platform worker thread pool with wake/idle signaling and queue-stat idle detection.
- [x] Bounded chunked file reads with 64-bit offsets.
- [x] Real file/NVMe-style file-to-RAM prefetch adapter.
- [x] OS mmap/page-prefetch adapter using PrefetchVirtualMemory on Windows and madvise(MADV_WILLNEED) where available on POSIX.
- [x] CUDA/VRAM H2D and D2H copy adapter using the existing cudaAutograd backend, with chunking, cooperative cancellation boundaries, destination cleanup, and SHA-256 certification verification.
- [x] Mid-copy cooperative cancellation; failed/short reads zero the targeted destination range.
- [x] SHA-256 verification for persisted cold pages before residency commit.
- [x] Sequential transformer lookahead policy for the independent layer cache: active-layer pinning, bounded next-layer prefetch, stale-layer eviction and hard RAM budgeting.

## M4: llama integration

Foundation implemented:

- [x] Explicit opt-in via `RUDY_EDGE_LLAMA_SCHEDULER`; default remains OFF.
- [x] Per-model scheduler bridge lifecycle attached to `ObjLlamaModel`.
- [x] Optional extension ABI probe with exact ABI version gate.
- [x] Fail-closed states: `disabled`, `abi_unavailable`, `abi_mismatch`, `inventory_error`, `ready`.
- [x] Stable tensor IDs from validated name/size/layer inventory; duplicate names/IDs reject the inventory.
- [x] `model.info()` exposes scheduler status, readiness and tensor count.
- [x] Real 0.5B production probe with the current stock llama DLL reports `abi_unavailable`, `ready=false`, tensor count 0, then continues on native static offload.
- [x] Dedicated fake-provider tests cover disabled/missing/mismatch/valid/duplicate inventory paths.
- [x] Independent GGUF tensor-table inventory loader validates alignment, tensor names, layer IDs, quant types, absolute file offsets and conservative storage spans without modifying llama.cpp.
- [x] `inventory_only` bridge state exposes file-backed tensor inventory while keeping backend movement readiness false.
- [x] Layer prefetch planner selects whole tensor file ranges by layer, sorts by disk offset before applying a hard byte budget, and can issue mmap page-prefetch hints without changing residency metadata.
- [x] Bounded GGUF layer cache performs real mmap/disk -> RAM movement through the transfer queue, verifies SHA-256 before commit, obeys a hard RAM budget, and evicts RAM buffers back to the immutable GGUF disk source.
- [x] Layer-cache tests prove full-budget blocking, successful eviction, generation changes and subsequent prefetch of another layer.
- [x] Layer scheduler tests prove active-layer pinning, eviction protection, sequential lookahead, stale-layer eviction and deterministic RAM reuse across transformer layers.
- [x] Real Qwen2.5-0.5B GGUF probe validates inventory -> mmap -> bounded RAM -> SHA-256 commit -> eviction with 4/8/64 MiB RAM budgets; evidence: `docs/audits/2026-10-30-rudy-real-0.5b-layer-cache-verification.md`.
- [~] Automatic bridge selection helper is implemented: native extension ABI is tried first, then validated GGUF inventory-only fallback. Wiring that helper into the model loader remains pending because loader files currently contain separate uncommitted BitNet ABI work.

Still required before real per-layer scheduling:

1. [ ] Export the Rudy scheduler extension ABI from the ABI-matched llama build and certify tensor inventory against complete GGUF weights.
2. [~] File-backed inventory is now mapped to real mmap/RAM transfer handles in the independent layer cache; native llama/ggml tensor handles are still missing.
3. [~] The independent cache now pins the active scheduled layer and blocks eviction while pinned; a native decoder hook that identifies the actually decoding llama layer is still missing.
4. [~] Sequential lookahead prefetch + stale-layer eviction is implemented and tested; the policy is not yet driven by llama.cpp decode events.
5. [x] Deterministic fallback to current static mmap/layer-offload path.
6. [x] No scheduler residency metadata commit before physical copy and integrity validation succeeds.

The independent layer cache is evidence of real file-backed movement, not evidence that llama.cpp decoder tensors are being evicted or replaced. Do not call M4 complete until backend tensor ownership, decode pinning and native-handle movement are proven.

## M5 certification ladder

Test complete weights in this order: 0.5B -> 2B -> 7B -> 14B -> 32B. Record physical RAM, RSS/working set, VRAM, storage reads, TTFT, tok/s, p50/p95 token latency and recovery. 32B/70B claims require complete weights and genuinely constrained hardware.

## Verification commands

```sh
cmake -S tests/tiers -B build/tier-budget-test
cmake --build build/tier-budget-test --config Release
ctest --test-dir build/tier-budget-test -C Release --output-on-failure

cmake -S . -B build
cmake --build build --config Release --target rudy rudy_test -- /m:1 /v:minimal
./build/Release/rudy_test.exe
git diff --check
```
