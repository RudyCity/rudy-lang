# Rudy Lang R8-E6 — Three-Token GGUF Parity and Official Reference Preflight

Date: 2026-11-02 (Asia/Jakarta)
Workspace: G:/project/rudy-lang, branch master.
Gate: PASS for three-token independent full-model GGUF parity. Production and official PyTorch parity remain NO-GO.

## Independent model verification

tools/ai/lfm3_full24_three_token_numpy_oracle.py implements a separate NumPy + gguf.quants forward for synthetic token IDs [0,1,2] through all 24 LFM3-1.7B layers with causal state: 13 width-7 ShortConv layers, 5 SWA/6 global attention layers and 24 FFNs. It does not call Rudy native functions. The original 1,099,627,808-byte GGUF is read-only. Source data: docs/audits/2026-11-02-rudy-r8e6-full24-three-token-gguf-numpy-oracle.json. tools/ai/lfm3_full24_three_token_emit_c.py produces tests/fixtures/lfm3_full24_three_token_reference.inc, which is consumed by the native testNativeLFM3ForwardSuite.

All 72 per-layer output L2 comparisons, the final normalized first8 and norm, and three candidate logits for each token are checked against the separate Python/NumPy oracle, with tolerance 2e-4 * (1+abs(expected)). Token ID 2 reference final L2 ~76.6859319 versus native 76.6859307; logit[0] 12.6413212 in both; logit[1] reference 11.4619036 versus native 11.4619055; max L2 delta ~1.09e-6. Existing token0 and token1 and late layer23 rollback tests remain intact. Independent oracle exited 0. An isolated Windows MSVC Release build was created in build/lfm3_r8e6_isolated to avoid a concurrent Python 3.15.2 MSBuild CL.write.1.tlog file lock. Its first test log reported 1/1 PASS but the remote command timed out, so do not treat that invocation as exit-0 certified. The explicit asynchronous rerun has now completed: build/lfm3_r8e6_isolated_forward.exit contains **0**; build/lfm3_r8e6_isolated_forward.log reports **1/1 PASS** in 7.81 seconds, covering all one-, two- and three-token independent references. The first remote command did time out, and is not the basis for this exit-code certification.

## Official LiquidAI reference preflight

tools/ai/lfm3_official_reference_preflight.py and docs/audits/2026-11-02-rudy-r8e6-official-reference-preflight.json verify 24-layer architecture schedule, heads, vocab, embedding size, SWA and Conv, and match cached upstream config.json against the original GGUF metadata. GGUF stores KV-head count per layer (0 for conv, 4 for attention), not one global integer. Metadata architecture: PASS.

The cached official LiquidAI snapshot has config, source modeling_lfm3.py, tokenizer.json and chat_template.jinja, but NO PyTorch safetensors. Local transformers 4.57.1 differs from config target 5.12.1. Official weight-loaded model was not executed. This is NOT verified official LiquidAI PyTorch full-model parity. No unauthorized multi-GiB model download occurred.

## Performance measurements and limitations

tools/ai/lfm3_r8e6_benchmark_series.py and extended tools/ai/lfm3_r8e4_perf_probe.py run measured, sequential LFM3 Chat8 samples with a selectable isolated executable. n=3 Windows workstation samples under four logical CPU ID affinity and 4 native worker threads: 35.437s, 23.375s, 41.500s. Median 35.437s and interpolated p95 of ONLY these three samples 40.894s. Sampled RSS 1105.9-1105.96 MiB. Source: docs/audits/2026-11-02-rudy-r8e6-chat8-cpu-affinity-series.json.

Not a production p95, no statistically meaningful SLO guarantee, not the actual Instabox 4-vCPU/8-GiB host, not maximum committed RAM and not a controlled same-load A/B benchmark; shared workstation showed substantial contention.

Additional post-build targeted regression on the same isolated binary returned exit code **0** for all four suites: testNativeLFM3TokenizerSuite (18/18 official LFM3 and 19/19 BitNet tokenizer vectors), testNativeLFM3SamplingSuite (all 128000 GGUF rows, 1/2/4/8-worker exact agreement against independent oracle), testNativeLFM3GenerateSuite (cached greedy three-token smoke) and testNativeLFM3ChatSuite (3 exact HuggingFace tokenizer chat prompt vectors, UTF-8 and injection boundaries). These are focused tests, not the full 231-suite battery.

## Open release blockers

Obtain licensed official LiquidAI PyTorch weights and matching transformers version in an isolated environment; validate real chat prompt 8/32-token sequence IDs/logits with official model. Run full 231-suite battery and BitNet full native inference; test cache wrap, OOM/concurrency; benchmark actual Instabox resources and p50/p95 over larger sample sizes. No new worktree, push, branch change, reset/clean/stash or edits to unrelated Python compatibility source.
