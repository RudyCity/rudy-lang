# Rudy Lang R8-E18 — Experimental Online / Streaming Softmax for Native LFM3

Date: 2026-11-02 (Asia/Jakarta)
Workspace: `<REPO>`, branch `master`.
Status: **Experimental opt-in streaming attention correctly implemented and scoped regression PASS. Production certification remains NO-GO.**

## Problem and approach

The existing attention implementation allocates a `double scores[past+1]` scratch array (stack for up to 257 scores, heap beyond), computes all QK scores, performs stabilized softmax, then rereads all previous V. On global attention at 256K this is O(context) temporary score storage and two KV traversals.

R8-E18 introduces the online-softmax recurrence with a chronological **single KV pass** and O(head_dim) temporary accumulation. For running maximum `m`, denominator `z`, numerator `n[j]` and new score `s`:
`m'=max(m,s)`; `alpha=exp(m-m')` (zero for first valid token); `beta=exp(s-m')`;
`z'=alpha*z+beta`; `n'[j]=alpha*n[j]+beta*V[j]`.
The current token is included causally before final gated output. F32 work remains in double precision for score, sum and normalization, while storage may remain FP32 or opt-in FP16. The algorithm changes accumulation order and must not be silently enabled in production.

## Code implemented

- `src/ai/native/lfm3_attention.c`: `attention_streaming_output()` computes one head per iteration with bounded `double numerators[128]`, one read of each previous K and V and stable online max rescaling. Invalid cache positions, missing paged FP16 slots, non-finite math or oversized output reject without publishing KV or output. A successful call uses the same transactional cache-append rules as legacy attention.
- `include/rudy/ai/native/lfm3_attention.h`: `RudyLFM3AttentionState.experimental_streaming`, plus `rudy_lfm3_attention_set_streaming(state,bool)`. Only callable with an empty sequence. Reset preserves the configured algorithm, free clears it. Default remains false/two-pass.
- `include/rudy/ai/native/lfm3_forward.h` and `src/ai/native/lfm3_forward.c`: `rudy_lfm3_forward_session_set_streaming(session,bool)` atomically preflights all eleven attention layers before switching the session. Refuses mid-sequence changes. FP32 remains the default even when FP16 storage is selected.
- `tests/test_suite_native_lfm3_forward.c`: adds `RUDY_LFM3_STREAMING_REQUIRED=1` experimental test gate. When enabled, the FP16 session runs online attention while the FP32 reference remains two-pass. Available together with `RUDY_LFM3_FP16_32_REQUIRED=1`. The test also exercises 256K **logical** one-token page-on-demand admission, insufficient memory rejection, first-token and later FFN-corruption rollback, reset/reuse, and refusing algorithm changes with an active history.
- `tools/ai/lfm3_streaming_softmax_parity_smoke.c`: independent four-way sequence parity suite for old/streaming FP32 and old/streaming paged FP16.
- `tools/ai/lfm3_streaming_attention_ab_benchmark.c`: deterministic native 16-query-head/4-KV-head/head_dim=128/384-token attention A/B, GCC O2, CPU time, separate full sequences.

## Verification

- Linux GCC `-Wall -Wextra -Werror -fsanitize=address,undefined` R8-E18 parity smoke: **PASS** for GLOBAL 48, 300, 1024 steps and SWA 270 steps, including 256-token page boundary, SWA ring wrap, checkpoint/rollback, and reset/replay. In this deterministic corpus, maximum abs floating output delta **0** between the legacy and streaming algorithms in BOTH FP32 and paged FP16. FP32-vs-FP16 storage delta was <=8.883e-5 on this corpus. This observation is not proof of bit identity for all inputs.
- Linux native single-layer real-geometry 384-token A/B (C11, GCC O2, CPU clock): legacy/streaming CPU ms = **1141.685 / 913.358**, **1019.035 / 890.426**, **1050.981 / 958.669**. Corresponding ratios **1.250×, 1.144×, 1.096×**. Three paired tests had identical output checksums. **Not** end-to-end LFM3 speedups, not wall-clock p95, and not an Instabox test.
- Windows MSVC Release build: PASS. An initial compile warning C4756 due to `-INFINITY` initializer was eliminated by initializing the running max to `-DBL_MAX` and using the zero-denominator first-step predicate; rebuild afterwards produced no warning for this change.
- Windows native real GGUF 24-layer **32-token** optional streaming FP16-vs-legacy FP32 test printed PASS for all 32 causal steps, 11 sampled full-vocabulary top-1 checkpoints and maximum absolute final norm vector delta **0.142930448**, matching prior R8-E17 results. **Connector response after the long test returned exit code undefined** despite explicit suite PASS, so this is source-log evidence rather than a confirmed wrapper status for the long run. This is not an independent official BF16/PyTorch 32-token oracle.
- Windows native **8-token** streaming FP16-vs-legacy FP32 real GGUF full suite after the MSVC warning fix: explicit process exit 0, PASS; maximum final delta **0.0199120045**. Existing F32 GGUF 3-token generation and chat (upstream tokenizer/tool Jinja) suites explicit PASS with process exit 0.
- Default algorithm is still the previous two-pass stabilized softmax; no production-facing configuration or end-user default was modified.

## Remaining certification gates

1. More natural, multi-prompt, multi-quantization (Q4/Q6/Q8) and official BF16/PyTorch 32+/256+ oracle comparison. The 32-token sample uses deterministic token IDs 0..31, **not a representative chat quality evaluation**.
2. Measured **whole-model** throughput p50/p95 and peak RSS/cgroup pressure on an actual Instabox 4-vCPU/8-GiB target, across memory budgets and real 256K long context (today, only one token has been run in a *logically* 256K session).
3. Fault-injection/fuzzing of streaming cache read errors and page admission denial across all 11 layers, plus concurrency/fair scheduling; run the full 232-suite matrix.
4. Memory charge remains backend payload/metadata, not total allocator overhead or mapped model weights. Online softmax changes floating summation order; do not assume zero numerical drift outside the verified corpus.
5. Keep FP32 and legacy two-pass attention default; streaming and FP16 opt-in only. No new worktree, no blanket reset/stash/commit/push; concurrent Python 3.15.2 work untouched.
