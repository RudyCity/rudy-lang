# Rudy Lang R8-E15A — Experimental FP16 and Paged KV Storage Audit

Date: 2026-11-02 (Asia/Jakarta)
Workspace: `<REPO>`; branch `master`.
Status: **FP16 storage and lazy paged-cache implementation PASS for scoped tests, full-model integration NOT DONE, production NO-GO.**

## Implementation delivered

1. `include/rudy/ai/native/lfm3_kv_fp16.h` and `src/ai/native/lfm3_kv_fp16.c`: new first-party C11 experimental binary16 K/V storage backend without llama.cpp/ggml dependencies.
2. IEEE binary16 round-to-nearest-ties-to-even conversion from FP32, signed-zero/subnormal support, reject NaN/Inf and FP16 overflow, plus inverse binary16-to-FP32 conversion.
3. Dense FP16 ring cache: budget estimator, explicit admitted initialization, transactional append after all values have been encoded, position-verified reads, live-slot scrub/reset and guaranteed free. Supports both GLOBAL and modulo-ring SWA cache.
4. **Paged FP16 KV**: fixed logical 256-token pages, pointer table allocated on init, actual K/V and positions allocated **lazily upon append**. Supports a **logical 262,144-token** global capacity with a much smaller *initial* budget; allocation of subsequent pages fails atomically when the configured budget is exhausted (no silent eviction). SWA ring overwrites and resets safely. `rudy_lfm3_paged_fp16_kv_allocated_bytes` reports charged page/table/metadata bytes.
5. The new backend is included in the project's MSVC CMake build but **NOT wired into `RudyLFM3ForwardSession` or `rudy_lfm3_attention_step`**. The real 24-layer native inference path therefore still runs F32 KV; there is no automatic memory saving from FP16 during model inference yet.
6. No GPU support, batch prefill, automatic cross-layer paging, disk spill, tenant-fair scheduling, or 256K real-model certification.

## First-party and independent tests

- `tools/ai/lfm3_kv_fp16_precision_smoke.c`: all **63,488** finite positive/negative binary16 encodings round-trip, IEEE edge cases, invalid values and exact global/SWA append/read/reset/replay; UBSan+ASan PASS.
- `tools/ai/lfm3_fp16_numpy_corpus.c` and `tools/ai/test_lfm3_fp16_numpy.py`: independent NumPy v2.1.3 test, **32,768** deterministic FP32 inputs, **zero** C11 vs NumPy bit discrepancies. Comparison includes rejected overflows and non-finite cases.
- `tools/ai/lfm3_fp16_attention_parity_smoke.c`: simulated FP16-rounded **past** K/V in existing F32 attention (does not reduce RSS). GLOBAL 48 steps max absolute attention-output delta 1.672e-7; SWA 260 steps max delta 4.731e-7. This is a controlled, limited **synthetic** numerical gate, not GGUF/official PyTorch end-to-end FP16 parity.
- `tools/ai/lfm3_paged_fp16_kv_smoke.c`: logical 256K global context with 1/2/3 allocated pages, admission denial and transactional failure at page boundaries, reset/reuse, and SWA 260-token overwrite: GCC `-Werror` under AddressSanitizer + UndefinedBehaviorSanitizer PASS. It does not prove maximum-context inference quality.
- Windows MSVC `rudy_test` target rebuilt with new backend source: PASS. Real GGUF F32 `testNativeLFM3ForwardSuite` 24-layer/3-token independent NumPy parity: PASS. Real GGUF F32 `testNativeLFM3GenerateSuite` three-token cache lifecycle: PASS. This establishes **no F32 regressions**, not a pass for FP16-based model generation.

## Memory admission math (full logical 256K)

- Existing F32 6-global/5-SWA native KV session estimate: **6,461,032,508 bytes = ~6.017 GiB** (including convolution state).
- New dense experimental FP16 K/V + position payload (6 global + 5 SWA): **3,236,440,064 bytes = ~3.014 GiB** before convolution and allocation/metadata overhead.
- With paging, **initial page-table memory is small** and physical pages grow with actual token use; maximum fill approaches FP16 full payload plus page metadata. A 256K logical capacity **does not imply 256K tokens can be generated inside a small cache budget**. The API denies writes when out of capacity.
- Neither memory projection should be presented as real **peak process RSS** or end-to-end 8-GiB Instabox certification.

## Next mandatory implementation and safety gates

1. Design opt-in `RudyLFM3ForwardSession` format policy (F32 default). Modify both per-block attention rollback and whole-model per-token rollback to snapshot the raw FP16 page contents and page allocation state; ensure failure after page allocation releases candidate pages and preserves the session exactly.
2. Route attention score/value reads to FP16 decode with invariant and finite checks; test actual official-quant GGUF 1/8/32-token logits and full 24-layer activations against current native F32 and independent NumPy/PyTorch where available.
3. Introduce strict session-wide and tenant-wide memory budget accounting for lazily added pages, including pages from all six GLOBAL and five SWA layers, their allocator metadata, and convolution state.
4. Verify repeated long context, SWA wraparound 255/256/257, reset and rollback, cancellation, OOM, multi-session isolation, sanitizer and fuzz testing before enabling the backend beyond experiment.
5. Only then benchmark true Instabox 4 vCPU/8 GiB at p50/p95, peak resident/committed memory, and long-context quality.

No new worktree, no blanket Git stage/reset/clean. Changes remain local and uncommitted unless user explicitly requests otherwise.
