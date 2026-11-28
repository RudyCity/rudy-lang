# Rudy Lang E34 — Native LFM3 128K sampling optimization validation, Q6_K packed AVX2 parity and ABBA

**Date:** 2026-11-03 (Asia/Jakarta)
**Workspace:** `<REPO>`, branch `master`, observed HEAD `bda06e4`.
**Scope:** First-party Rudy LFM3 native sampling, **128,000 vocabulary candidates**, Q6_K quantized GGUF. No external inference runtime. No new worktrees; no commit or push; unrelated dirty-tree LFM3/Python work retained.

## Technical verdict

1. **Rejected candidate (E34 direct LM-head row pointer):** Tested an opt-in `RUDY_LFM3_EXPERIMENTAL_DIRECT_HEAD` pointer/stride prevalidation optimization intended to eliminate per-row view metadata on the 128K greedy path. It preserved exact output, but results on two-checkpoint one-token ABBA were unstable/negative: Q6_K median sampling baseline ~68.49 ms vs candidate ~76.23 ms (ratio 0.898); Q4_K baseline ~90.06 ms vs candidate ~82.90 ms (ratio 1.086) on a shared WSL host. **Candidate implementation was removed from `src/ai/native/lfm3_sampling.c`** rather than promoted. That file's earlier cgroup-policy change belongs to other local work and was preserved. Rejected experiment evidence remains in `docs/audits/2026-11-03-rudy-lfm3-e34-{q6,q4}-1token-abba.json`, not a production feature.
2. **Validated stronger existing feature:** `RUDY_LFM3_EXPERIMENTAL_Q6_DIRECT_DOT=1`, a **previously existing, concurrently developed, uncommitted** Q6_K packed AVX2 dot path in `src/ai/native/cpu/lfm3_qk_avx2.c` and `lfm3_qk.c`. E34 did **not** author or claim to create this SIMD kernel. Instead E34 provided independent exact model-output validation, new numerical stress tests, repeatable ABBA harness and failure regression. Compared against the same binary with flag unset, while both kept the E33 dequant baseline and first-party GGUF forward engine.
3. **Keep AVX2 packed dot experimental / opt-in.** Observed sampling reductions on 8- and 32-token prompt tests, but not production certified; do not enable globally without controlled p95/cgroup/multisession, official high-precision and hardware-compatibility gates.

## Files changed by E34

- `tests/test_suite_native_lfm3_sampling.c`: new invalid/incomplete LM-head byte-span test confirms original checked 128K sampler returns failure with no mutation of public token or logit. Test remains applicable even after rejecting direct-head candidate.
- `tools/ai/lfm3_e34_q6_direct_dot_abba.py`: SHA256-pinned actual Q6_K GGUF ABBA runner, same Rudy native binary in each A/B test, accurate elapsed/sample/prefill/decode metrics, full JSON trace byte-value equality across 4 runs, exact output IDs and logits, raw logs with paths.
- `tools/ai/lfm3_e34_q6_direct_numeric_stress.c`: deterministic independent scalar dequant F32 + F64 dot oracle over **10,000** randomized Q6_K packed blocks. Checks direct AVX2 score against scalar reference (observed max abs/relative error **0** on this generated corpus), and fail-atomic response to NaN and Inf activations and FP16 scales. Under ASan+UBSan also PASS.
- Audit and raw results in `docs/audits/2026-11-03-rudy-lfm3-e34-*`. No new core sampling optimization was retained in `src/ai/native/lfm3_sampling.c`; the Q6_K AVX2 implementation remains separately owned, uncommitted work present at start of E34.

## Real Q6_K GGUF checkpoint and native oracle

Actual model: `/tmp/rudy-e28-model-run/models/LFM3-1.7B-Q6_K.gguf`, copied into WSL ext4 from project fixture. SHA256 **54e1bd947c77167823d45bf495f1c3e2d226ca7fb242f83cfa141ee3a6ab55c6**.

- Native model test: all **128,000/128,000** greedy vocabulary candidates, 1/2/4/8 worker output and independent NumPy argmax **PASS**. Test requires real GGUF instead of silently skipping. Corrupt LM-head byte span is rejected without publishing token or logit.
- Real official trace with **8 generated token IDs**: baseline and packed AVX2 output JSON **exactly identical**, including greedy top1 logits.
- Real official trace with **32 generated token IDs**: all four ABBA runs **exactly identical**, including logits at all 32 positions.
- AVX2 capability checked; scalar forced-off path continues to pass QK reference fixtures.
- Windows MSVC Release real QK fixture oracle rebuilt with AVX2 flag and **PASS**.
- Linux QK real fixtures with packed-dot flag and GCC ASan+UBSan **PASS**; exhaustive 65,536 binary16 patterns verified through the Q6_K dequant reference; late-block Inf/NaN fail atomic tests PASS.
- Dedicated 10,000 randomized AVX2 packed-dot scalar-oracle tests: **PASS**, including ASan+UBSan and negative cases.

## ABBA results, isolated by same-binary per run

Each comparison is 4 process runs in order `baseline, packed-AVX2, packed-AVX2, baseline`. Shared Windows WSL host; no core isolation and no production SLA claim. Actual 12-token natural 'Hi' prompt is tokenized by Rudy's native tokenizer and processed by the complete 24-layer LFM3 native forward. Four trace files match exactly within each A/B comparison.

| Generated tokens | Baseline sampling median | AVX2 packed-dot median | Ratio |
|---|---:|---:|---:|
| 8 | 757.6675 ms | 365.9855 ms | **2.07×** |
| 32 | 2555.5465 ms | 1297.468 ms | **1.97×** |

- 8-token structured report: `docs/audits/2026-11-03-rudy-lfm3-e34-q6-direct-dot-8token-abba.json`
- 32-token structured report: `docs/audits/2026-11-03-rudy-lfm3-e34-q6-direct-dot-32token-abba.json`
- **Each ABBA compares the same executable within its 4 runs.** The 8-token and 32-token groups used different source snapshots / binary checksums because the working tree was concurrently modified and rebuilt between groups. Do not compare *across* those two binaries as a controlled same-binary experiment, and do not attribute timing improvements solely to the core SIMD kernel; each within-group feature toggle is causal candidate, but host scheduling remains uncontrolled.
- Both ABBA scripts verify all trace data, log footer, exit code 0, checkpoint hash and generated count. No official BF16 PyTorch long-context model parity or token/s SLA is claimed.

## Final rebuilt test gate

- After removing the rejected direct-head candidate, WSL Rudy test binary **rebuilt from final working tree**, and registered native LFM3 suite range **224–232 passed 9/9**, raw exit 0, elapsed 47.785 seconds.
- Final regression: `docs/audits/2026-11-03-rudy-lfm3-e34-tail9-final.json` and matching .log. The official GGUF fixture for 9-suite tail was Q4_K; the explicit 8/32-token real Q6_K ABBA separately provides Q6_K coverage.
- Previous E30 232/232 tests do **not** certify this later dirty-tree E34 state; full Rudy regression, clean-tree Windows/Linux CI and a real 4-vCPU/8-GiB cgroup are pending.

## Next Rudy-native LFM3 development priorities

1. Make the Q6 packed-dot candidate eligible for clean source review: independently verify its quantized arithmetic for corrupt blocks and subnormal scale patterns; run real GGUF 8/32 token oracle against upstream BF16 reference within declared tolerance, then commit only audited first-party source files without collateral concurrent changes.
2. Profile Q4_K and Q8_0 matched model paths separately. No claim that the Q6-only AVX2 flag improves Q4.
3. Perform 4-vCPU/8-GiB real container CPU/cgroup quota p50/p95 prefill/decode, 1/2/4/8 concurrent calls, RSS, long context and cancellation rollback; default flag remains unset until this evidence is complete.
4. Evaluate first-party KV cache paged FP16 physical RSS and 256K context under actual host limits, without modifying sampling argmax semantics.
5. Full 232-suite (Linux and Windows) and sanitizer dynamic model test on a clean commit before production certificate.

**Disposition:** E34 Q6 direct-packed-dot numerical and real 8/32-token parity **PASS**; median sampling advantage in scoped WSL experiment **OBSERVED**; rejected direct-head candidate removed; actual 4-vCPU production certification and full repository release gate **PENDING**.
