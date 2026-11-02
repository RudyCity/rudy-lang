# Rudy Lang R8-E12 — Original LiquidAI Q6_K and Q8_0 GGUF Verification

Date: 2026-11-02 (Asia/Jakarta).
Workspace: G:/project/rudy-lang; master.
Gate: PASS for verified model sources, 21-token native inference, strict tensor admission and independent numerical oracle. Production NO-GO.

## Authenticated sources

GGUF files are authentic unmodified original LiquidAI/LFM3-1.7B-GGUF files, obtained by HTTPS and checked against the Hugging Face model-tree authoritative LFS SHA256, not the Xet ETag. Files remain in ignored build/ directories, not Git.

| Variant | Exact bytes | LFS SHA256 | Tensor census |
|---|---:|---|---|
| Original Q4_K_M | 1099627808 | 3793e1e6e2266919d6e015287221b41100175a98eddaba92e111aed3b05c93c4 | 136 Q4_K, 18 Q6_K, 133 F32 |
| Official Q6_K | 1427638304 | 54e1bd947c77167823d45bf495f1c3e2d226ca7fb242f83cfa141ee3a6ab55c6 | 154 Q6_K, 133 F32 |
| Official Q8_0 | 1846238496 | 8f6b24182258205e9e01e21f1f24a1f208c1e8115578825d202ce39976af20b6 | 154 Q8_0, 133 F32 |

Each has 287 GGUF tensors and original LFM3 architecture.

## Native implementation

Rudy first-party descriptor now accepts the original Q4_K_M and either complete high-precision Q6_K/Q8_0 layout, but NO arbitrary mixtures. Full tensor dimensions, 24-layer topology, metadata, tokenizer and norm contracts remain strictly checked. Q8_0 is already supported by checked native tensor row-dequantization and row-dot primitives; new code reuses these instead of inventing an approximate kernel. The prior Q4_K_M still remains default. Test-specific trace JSON truthfully names the loaded quantization.

Negative census regression rejects mixed Q6/Q8, wrong F32 count, and missing Q8 tensors. The default original Q4_K_M Native LFM3 suite exits 0, 1/1 PASS.

## Authentic BF16, independent NumPy and native comparison

Exactly the original LiquidAI Jinja-rendered 21-token user prompt "Berapa hasil 12 dikali 7?", thinking disabled, no system, and one generated greedy token.

| Model | First token ID | Best logit |
|---|---:|---:|
| Genuine pretrained BF16 PyTorch | 24359 | 17.500000 |
| First-party native Rudy Q4_K_M | 873 | 16.629036 |
| First-party native Rudy Q6_K | 24359 | 17.310906 |
| First-party native Rudy Q8_0 | 24359 | 17.410351 |

Independent GGUF NumPy oracle runs complete 21-token causal 24-layer prefill separately from native code and independently scores candidate IDs 873/24359/EOS. Q6_K independent logit[24359] = 17.3109054565 (native 17.3109055, absolute difference ~4e-8). Q8_0 independent logit[24359] = 17.4103507996 (native 17.4103508, rounded identical). Q6_K margin 24359 minus 873 = +0.836775, Q8_0 = +0.891727, genuine BF16 = +1.000000, original Q4_K_M = -0.255331.

Thus Q6_K and Q8_0 both restore the BF16 choice for THIS 21-token prompt; Q8_0 first-token margin is numerically closer. No 8/32-token natural-language or all-prompt model-quality certification.

Evidence artifacts:
- docs/audits/2026-11-02-rudy-r8e12-q6_k-independent-math21-reference.json
- docs/audits/2026-11-02-rudy-r8e12-q8_0-independent-math21-reference.json
- docs/audits/2026-11-02-rudy-r8e12-quantization-math21-comparison.json
- Original actual native trace JSON and raw NumPy vectors remain under ignored build/.

## Real execution and limits

- Official Q6_K and Q8_0 downloads each verified true LFS SHA256, exit 0.
- Native Q6_K and Q8_0 both report 1/1 PASS. The initial Q6_K invocation exceeded its connector timeout after printing PASS, but both variants subsequently completed under the local resource probe with **actual exit code 0**, and their native logits were independently verified against NumPy.
- Separate MSVC Release R8-E12 binary compiled successfully. Original Q4_K_M suite with new whitelist tests exit=0. R8-E10 whole 232-suite exited 0 previously; it has NOT been rerun on R8-E12 code.
- Local host 4-logical-CPU affinity, 4 native workers, 21-token prefill plus one generation step, **ONE run per candidate**, completed exit code 0 and wrote docs/audits/2026-11-02-rudy-r8e12-local-affinity-one-sample-per-quant.json. It is NOT an actual 4-vCPU Instabox performance test or a statistically meaningful p50/p95. Observed data:

| Precision | Elapsed seconds | Peak sampled RSS MiB |
|---|---:|---:|
| Q4_K_M | 134.266 | 1105.95 |
| Q6_K | 133.859 | 1418.75 |
| Q8_0 | 144.875 | 1817.98 |

Q6_K used about 399.23 MiB less observed process RSS than Q8_0. However this is Windows working set rather than committed total system memory or multi-tenant service RSS. Shared workstation contention and cold/warm page cache were not controlled; do not claim Q6_K is universally faster from these results.
- GGUF disk size is not committed memory, total application RSS, or multi-tenant KV cache.

## Recommendation and further gates

Research preference: Q6_K as default for a future controlled pilot, because it restores the previously divergent BF16 first token with less model storage/RSS than Q8_0. Q8_0 remains a quality challenger, and on the tested prompt its margin is closer to BF16. Broad multilingual prompts, EOS-complete responses, cold/warm repeated latency, real Instabox 4-vCPU/8-GiB CPU and tenant quotas, and compliance with LFM Open License v1.0 commercial restrictions remain mandatory. No production deployment approval.

Source isolation: no new worktree, no Git reset, no push, no unrelated Python 3.15.2 files or parallel performance kernel edits staged.
