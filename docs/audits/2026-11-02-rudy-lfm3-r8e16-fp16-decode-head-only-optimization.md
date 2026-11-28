# Rudy Lang R8-E16 — FP16 KV Head-Only Decode and Time-Major Attention Optimization

Date: 2026-11-02 (Asia/Jakarta)
Workspace: `<REPO>` / `master` (direct edits, NO worktree).
Status: **R8-E16 scoped performance/correctness PASS. Full-model throughput certification still PENDING; production NO-GO.**

## Problem

R8-E15B enabled paged FP16 attention but used `rudy_lfm3_paged_fp16_kv_read()` to decode an entire 4-KV-head K/V row every time a query head requested only one key head. The value-output loop placed the KV read **inside the output-dimension loop**, repeating the 512-element K/V decode up to 128 times per output head and past token. At longer contexts this needless conversion dominated the attention CPU path. The default F32 path was already more direct.

## Implemented

- New `rudy_lfm3_paged_fp16_kv_read_head()` in `include/rudy/ai/native/lfm3_kv_fp16.h` and `src/ai/native/lfm3_kv_fp16.c`: reads only the requested head with a caller-supplied output buffer, supports K-only or V-only decoding, rejects invalid head/position/buffer requests before modifying any output.
- `src/ai/native/lfm3_attention.c` now uses head-only K decode for QK scoring, then a **time-major** FP16 V accumulation with one V-head decode per past token per query head. Double-precision weighted sums retain the original chronological summation order per output element; no streaming-softmax approximation was introduced.
- FP32 attention retains its original dimension-major path, limiting numerical/compatibility impact. Causal update and failure handling still only publish the new KV after all computations have succeeded. No changes to the cross-layer or per-block rollback contracts.

## Performance: CPU-only isolated decoder A/B (NOT overall inference throughput)

`tools/ai/lfm3_fp16_decode_ab_benchmark.c` populates an authentic paged-FP16 cache with **128 tokens, 16 Q heads, 4 KV heads, 128 head dimensions**. It computes equivalent dot/weighted-sum workloads against (a) the previous full-row K/V API inside each output-dimension loop and (b) the optimized head-only and one-pass V loop. GCC C11 `-O2 -Wall -Wextra -Werror` on Ubuntu/WSL. Timing is `clock()` **CPU time**, not externally synchronized wall time. Repeated three times; numerical results are exactly equal in all samples.

| sample | old CPU ms | new CPU ms | old / new |
|---:|---:|---:|---:|
| 0 | 536.996 | 1.473 | 364.56× |
| 1 | 535.578 | 1.490 | 359.45× |
| 2 | 845.004 | 3.194 | 264.56× |

This benchmark measures the hot-path KV read/weighted-accumulation kernel **only**, and uses a fixed synthetic cache. It does NOT show that full LFM3 generation is 260× faster; broader end-to-end runtime includes model tensor matvec/FFN/conv/tokenization and host contention. Benchmark samples varied; a target-host p50/p95 and longer real-context study are required.

## Correctness and regression

- Benchmark full-row and per-head decoders have **max numerical difference = 0** for all three repetitions. All 4 KV heads' decoded K/V arrays compare exactly to the old full-row reader; invalid head, insufficient buffer, null output, and missing token calls do **not** mutate caller outputs.
- Ubuntu/WSL `-std=c11 -O1 -Wall -Wextra -Werror -fsanitize=address,undefined` integrated attention test PASS: GLOBAL 48 tokens, GLOBAL 260 tokens **crossing 256-token physical page boundary**, and SWA 258 tokens with ring wrap. Rollback and reset/replay checks PASS. Max FP32-vs-paged-FP16 absolute output deltas 2.18860805e-7 for GLOBAL and 1.33347698e-4 for SWA, matching the previous numerical results.
- Standalone paged-FP16 256K logical capacity (budget failure/retry, reset, SWA 260 steps) under ASan+UBSan PASS. GCC `-Werror` scoped syntax checks on native KV, attention, block and full forward PASS.
- Windows MSVC Release build PASS, real Q4_K_M GGUF 24-layer native eight-token F32-vs-FP16 full-vocabulary greedy IDs all equal **[0,33305,0,0,4,4,64019,7]**; maximum final normalized vector absolute delta **0.0199120045**, same as R8-E15B. Model first/late token rollback and 256K logical one-token budget gates PASS.
- Windows native F32 real GGUF three-token generation regression PASS. FP32 remains default and behavior unchanged.

## Remaining work / production gates

1. A **longer, genuinely multi-prompt 32+/256+ real-model run**, independent BF16/PyTorch logit oracle and cancellation/OOM/fault-injection at every page boundary are still required.
2. Actual full-model speed impact at 4 vCPU / 8 GB Instabox requires measured **p50/p95, peak RSS, and CPU throttling**, not the microkernel ratios above. End-to-end 256K-context inference has NOT been certified.
3. Paged KV budget charges exclude platform heap allocator overhead and GGUF model mapping; fixed-share admission across 11 layers is conservative. Fair multi-session scheduling and dynamic cgroup refresh remain pending.
4. Run full project 232-suite CI and code review before enabling paged FP16 as a default. Keep FP32 as production default, FP16 opt-in only.

No commit/push performed. Do not stage or mutate concurrent Python 3.15.2 work.
