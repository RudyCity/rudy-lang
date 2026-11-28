# Rudy Lang E33 — Native LFM3 Q6_K fused subgroup scale and exact GGUF regression

**Date:** 2026-11-03 (Asia/Jakarta)
**Workspace:** `<REPO>`, branch `master`. Initial observed HEAD `5209b1d`; during final verification HEAD advanced externally to `bda06e4` (unrelated Senopati documentation commit). E33 source remains uncommitted. Do not attribute that commit to E33.
**Scope:** First-party native Rudy LFM3 Q4_K/Q6_K row-dot and FFN/tied embedding projections. No external Ollama/llama.cpp runtime, no model retraining. No worktrees; no git reset/stash; no commit or push this phase.

## Implementation

In `src/ai/native/cpu/lfm3_qk.c`:
1. **Q6_K 16-element scale hoist:** each 32-element group consists of two 16-element subgroups, each with its own int8 scale. Compute `d * (float)scale` **once per subgroup**, not repeatedly per element. Decode packed low/high bits with unchanged indexing. Preserve the legacy explicit two-stage floating-point multiply `(d * scale) * value`, no altered accumulation order or approximate math.
2. **Q6_K single-pass scale validation:** validate each quantized block's FP16 scale immediately before computing that block rather than first pre-scanning all Q6_K blocks, removing an extra full-block traversal. Dot score lives in a local accumulator and is never published until every block completes.
3. **Q4_K preserved:** an initial attempt to fuse its scale validation was slower. Reverted the Q4_K row-dot validation path to its original preflight and kept the original Q4_K dequantizer. This experiment is not counted as a successful Q4 optimization.
4. No public API modifications, no new inference dependencies, no default feature toggle.

In `tests/test_suite_native_lfm3_qk.c`: add two-block tests for every real fixture, with Inf and NaN FP16 scale on **the second block**, confirming checked row-dot returns false and leaves the public output sentinel unchanged. Existing exhaustive 65,536 binary16 pattern oracle retained.

In `tools/ai/lfm3_e33_q6_native_abba.py`: reproducible official Q6_K SHA256-pinned ABBA comparison of a frozen before-E33 native Rudy executable and post-E33 native Rudy executable. Verifies exact JSON trace (including all prompt IDs, generated token IDs, logits) and raw success footer, writes log/trace files and structured numeric report. Uses absolute paths because Rudy model-test process cwd is the model directory; a first draft benchmark failed during output-file creation, then the harness was corrected. This was a harness issue, not inference failure.

## Local correctness gates

- Ubuntu WSL2 GCC `-std=c11 -O3 -Wall -Wextra -Werror` standalone QK reference tests: **PASS** on five real Q4_K/Q6_K block fixtures, exhaustive 65,536 FP16 bit patterns, all five late-block Inf/NaN fail-atomic checks.
- Forced scalar via `RUDY_LFM3_DISABLE_AVX2=1`: same tests **PASS**.
- MSVC Windows Release `build/lfm3_qk_smoke/Release/rudy_lfm3_qk_test.exe`: **PASS**, all real fixtures and late-block failure checks.
- Linux GCC `-fsanitize=address,undefined` with ASan leak checking and UBSan halt-on-error: standalone full QK reference tests **PASS**, no sanitizer violation observed.
- Linux native Rudy full registered **LFM3 focused suite 224–232: 9/9 PASS** with actual Q4_K GGUF, exit code 0, no timeout, 47.656 seconds. Evidence: `docs/audits/2026-11-03-rudy-lfm3-e33-native-tail-9.json` and matching .log.
- `git diff --check` on E33 modified source/tests: PASS.
- **Full 232-suite Rudy regression was not rerun for E33**; earlier E30 232/232 regression is not evidence for E33.

## Real pinned Q6_K GGUF ABBA experiment

Real Q6_K model copied to Linux ext4 and validated by exact SHA256:
`54e1bd947c77167823d45bf495f1c3e2d226ca7fb242f83cfa141ee3a6ab55c6`.

Environment: same Ubuntu WSL2, shared host with variable load, CPU matvec workers 4, 12-token `hi` prompt and exactly one generated token, 24-layer native LFM3, no external inference providers, no experimental thread/stack variant.

Source before-change executable: `/tmp/rudy-lfm3-e33-base-rudy_test` SHA256 `d5d0f6c2261fa0826e5384efe3259804f522905cd3580d1e604dee939d40a318`.
Post-change executable: `/tmp/rudy-e28-linux-build/rudy_test` SHA256 `4e9d0522fb9439012feada9fa3ee2d4cadd857c27a6138c621b234eb0d2bff73` (name of build directory inherited; binary actually rebuilt for E33).

| ABBA sequence | Variant | Prefill ms | Total wall ms | Outcome |
|---:|---|---:|---:|---|
| 1 | before | 19792.801 | 21943.535 | PASS |
| 2 | E33 | 6795.943 | 7968.999 | PASS |
| 3 | E33 | 6316.427 | 7221.092 | PASS |
| 4 | before | 15242.219 | 17679.233 | PASS |

Median prefill acceleration: **2.672x**. Median total-wall acceleration: **2.608x**. **Full JSON trace exact** in all four runs, greedy ID `35808`. Machine timings are exploratory (n=2 per binary), not controlled p95 or a measured 4-vCPU/8-GiB production SLA.

Structured provenance: `docs/audits/2026-11-03-rudy-lfm3-e33-q6-abba.json` with SHA256 of both binaries/real GGUF and individual saved logs/traces.

## Multi-token real Q6_K GGUF parity

Additional independent (one before, one after) real official Q6_K 8-token greedy native run, same model:

| Metric | Before E33 | E33 |
|---|---:|---:|
| Exit code | 0 | 0 |
| Prefill 12 tokens | 17.882 s | 6.052 s |
| Greedy sampling 8 steps | 1.889 s | 0.595 s |
| Decode 8 steps | 11.387 s | 3.988 s |
| End-to-end process | 31.725 s | 11.113 s |

Observed one-pair process time speedup ~**2.85x**. Exact full JSON output matches, including **all eight generated IDs**:
`[35808, 9, 1712, 510, 358, 1300, 509, 3507]`. Matches include logits and prompt IDs; the native GGUF processing is numerically unchanged for this case. Evidence: `docs/audits/2026-11-03-rudy-lfm3-e33-q6-eight-{old,new}-trace.json` and corresponding `.log`.

## Isolated kernel microbenchmark

A frozen before-E33 Linux QK fixture benchmark was saved as `/tmp/rudy-lfm3-e33-qk-old`; changed binary `/tmp/rudy-lfm3-e33-qk-new`. Both processed 250,000 operations per fixture on the same host. Two alternating runs after the 16-element Q6 scale change showed:

- Q6_K `blk.0.ffn_down.weight`: before **133.4 and 122.4 ms**, after **41.55 and 47.04 ms**.
- Q6_K `token_embd.weight` row 0: before **123.89 and 138.22 ms**, after **41.37 and 40.41 ms**.
- Q4_K initially became slower with one-pass validation; reverted Q4 to its original preflight path.
- Final after-Q4-revert sample Q6_K remains ~41–44 ms/250,000 operations; all checksums exactly equal (`-16304.415417835`).

## Restrictions / decision

- This is a first-party Rudy LFM3 Q6_K kernel optimization that has demonstrably improved **this** pinned model workload, and passes scoped Windows/Linux numerical tests. **Keep** the optimization as a source change.
- It is not a guarantee for all model sizes, quantizations, 32/256K-token contexts, CPU types, or concurrent tenants.
- To certify further, run 8/32 generated-token repeats with official BF16 parity oracles, host resource pinning, multicore 4-vCPU/8-GiB container and p50/p95 prefill/decode, and full 232-suite regression from a clean committed tree. Avoid changing the model tensor representations or the native API based solely on these timings.
- Next Rudy LFM3 focus: profile the FFN/GQA and 128K tied-head across Q6_K/Q4_K/Q8_0; explore safe shared block decode and reduced repeated row view parsing **only with exact token/logit parity**. Evaluate paged FP16 KV physical RSS on long prompts.
- **No commit/push** performed for E33; existing unrelated dirty Rudy Lang work preserved.

**Disposition:** E33 scoped Q6_K inference optimization, real-model 1/8 token bit-exact parity, Windows/Linux QK and Linux LFM3 focused regression **PASS**. Full production release certification: **PENDING**.
