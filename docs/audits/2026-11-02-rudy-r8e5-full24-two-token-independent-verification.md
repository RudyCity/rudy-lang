# Rudy Lang R8-E5 — Independent 24-Layer Two-Token Causal GGUF Verification

Date: 2026-11-02 (Asia/Jakarta)
Workspace: G:/project/rudy-lang, branch master
Verdict: **PASS, scope = full 24-layer two-token GGUF numerical parity and transactional state rollback. Production release is NO-GO.**

## Objective

R8-D3 established independent GGUF + NumPy parity for token0 only. R8-E5 establishes parity for two inputs [0,1] through 13 stateful ShortConv layers, 11 causal GQA layers with RoPE (6 global partial, 5 sliding full), 24 FFN blocks, output norm and three candidate logits, all using the immutable LFM3-1.7B-Q4_K_M.gguf of exactly 1,099,627,808 bytes. This reference is independent NumPy+gguf.quants and does not call Rudy's inference kernel or llama.cpp. It is **not an official LiquidAI PyTorch activation trace** and synthetic tokens [0,1] do not represent a real chat prompt.

## New verification artifacts

- tools/ai/lfm3_full24_two_token_numpy_oracle.py: independent NumPy 24-layer forward and stateful 2-token QK/V/ShortConv calculation.
- docs/audits/2026-11-02-rudy-r8e5-full24-two-token-gguf-numpy-oracle.json: per-layer norms and two-step numerical reference.
- tools/ai/lfm3_full24_two_token_emit_c.py: independent oracle -> C regression vectors.
- tests/fixtures/lfm3_full24_two_token_reference.inc: frozen 24 layer norms, first8 hidden and final outputs, final L2, three candidate logits per token.
- tests/test_suite_native_lfm3_forward.c: compares both tokens against reference and injects a late final FFN failure at layer 23.

## Numeric parity

| Quantity | Rudy native token0 | NumPy token0 | Rudy native token1 | NumPy token1 |
|---|---:|---:|---:|---:|
| final L2 | 67.2643614 | 67.2643573 | 69.8927967 | 69.8927943 |
| logit[0] | 14.6232777 | 14.6232767 | 10.0421801 | 10.0421810 |
| logit[1] | 10.9742546 | 10.9742527 | 9.4067831 | 9.4067841 |
| logit[EOS] | 6.60397959 | 6.60398006 | 7.01623392 | 7.01623297 |

All 48 layer-L2 comparisons passed the previously established 2e-4*(1+abs(expected)) tolerance. Max layer-norm absolute differences were 1.05049445e-6 at token0 and 1.5730412e-6 at token1.

## Late layer failure rollback

Following token0, mark layer23 FFN down projection invalid before computing token1. The full step fails as expected, proving:
- all 13 ShortConv layers byte-for-byte equal their previous saved state;
- all 11 attention KV slot key/value buffers, stored positions, cache counts and next positions are unchanged;
- outputs and 24 layer-norm values remain sentinel values;
- session next token count remains 1;
- restore valid weight, then token1 succeeds and matches independent oracle.

## Execution gates

- Independent Python oracle completed with exit code 0, output logged to build/lfm3_r8e5_2tok.log and exit file build/lfm3_r8e5_2tok.exit.
- MSVC Release build and testNativeLFM3ForwardSuite exit 0; new two-token numerical and late-layer rollback tests PASS.
- testNativeLFM3GenerateSuite, testNativeLFM3TokenizerSuite, QK CTest and attention CTest targeted regressions exited 0. 18/18 LFM3 and 19/19 BitNet tokenizer reference vectors remained exact.
- No full 231-suite run, official multi-token PyTorch parity, natural-language full-sequence reference, real Instabox host testing or production readiness inferred.

## Source isolation

Only R8-E5 verification source, generated reference fixture, regression test and plan are staged. Preserve unrelated Python 3.15.2 dirty state, other untracked files and existing worktree. No new worktree, no push.

## Next

Official LiquidAI PyTorch reference next-token trace, 8/32-token end-to-end parity on real chat prompts, controlled p50/p95 CPU/RSS and 4-vCPU/8-GiB deployment certification.
