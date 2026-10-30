# RudyLang three-tier memory scheduler: M0–M1
Date: 2026-10-30
Branch: master

## Scope and guardrails
Do not call this real 3-tier streaming. Existing llama.cpp GPU layer mapping, CPU mmap and OS file cache remain separate from application-managed eviction. No existing inference path is modified in M1.

## M0: baseline
- [x] Build Release `rudy`, `rudy_test` (exit 0).
- [x] Focused Trace JIT, ONNX, LSP 27/27, DAP 10/10 (exit 0).
- [ ] Full 223-suite run and sanitizer sweep.
- [ ] Real GGUF inference and low-memory stress test.
- [ ] Remote GitHub Actions successful runs.

## M1: accounting-only foundation
- [x] Standalone C11 memory budget and tensor residency bookkeeping module.
- [x] Reserve-before-release atomic *accounting* transitions; failed moves preserve the source state.
- [x] Budget overflow and double-release checks.
- [ ] Integrate with model loader and physical allocation lifecycle.
- [ ] Locks and concurrent tensor ownership semantics.
- [ ] Real GPU->CPU copies, mapped file-backed storage, and I/O integrity checks.

The M1 API never allocates GPU/CPU memory or moves tensor bytes. A residency record is a *requested/accounted tier*, not proof of physical residence. Never use M1 to claim 32B/70B certification.

## Next design gates
M2: immutable tensor identity and content checksum; refcounts, pinning, owners, generations; eviction candidates cannot include in-flight or currently decoding tensors.
M3: asynchronous bounded page fetch, cancellation, checksum, priority and prefetch queue; Windows/Linux fallback.
M4: layer scheduler integrated into llama backend only through ABI-safe adapter with explicit off switch and old path as default.
M5: performance on 0.5B -> 2B -> 7B -> 32B complete weights, physical RAM constrained devices, recorded tok/s, I/O, RSS, VRAM, trace evidence.
M6: OOM and fault injection, concurrency, clean-machine delivery, CI certification.

## Test commands
```sh
cmake -S tests/tiers -B build/tier-budget-test
cmake --build build/tier-budget-test --config Release
ctest --test-dir build/tier-budget-test -C Release --output-on-failure
```
