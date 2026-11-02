# Rudy Lang R8-E4A — Parallel CPU LFM3 Inference Optimization Audit

Date: 2026-11-02 (Asia/Jakarta). Workspace: G:/project/rudy-lang. Branch: master.
Result: **Development performance + numerical gate PASS. Production deployment certification remains NO-GO.**

## What changed

- First-party multi-worker GGUF Q4_K/Q6_K matrix-vector projections, introduced in include/rudy/ai/native/cpu/lfm3_matvec.h and src/ai/native/cpu/lfm3_matvec.c. Shared read-only mapped GGUF source, disjoint output row partitions, per-step joined Windows threads via _beginthreadex, transactional per-projection output publication only after all worker results pass. Size_t-safe quotient/remainder partition avoids intermediate multiplication overflow. Non-Windows fallback is scalar.
- Integrated the same matvec into src/ai/native/lfm3_shortconv.c (input and output projections), src/ai/native/lfm3_attention_model.c (Q/K/V, gate, O projections) and src/ai/native/lfm3_ffn.c (gate/up/down).
- Native full-vocabulary top1 now scans independent read-only partitions of all 128000 GGUF Q6_K LM-head rows with 1/2/4/8 workers, combines candidate maxima in ascending worker range and preserves lowest-ID tie handling and output atomicity. Public explicit worker-count API supports tenant/resource scheduling. Default Windows worker count <=4 based on reported logical CPU cores. Non-Windows is serial.
- Environment RUDY_LFM3_MATVEC_WORKERS=1,2,4,8 can override matvec concurrency for deterministic benchmarking and request scheduling; unsupported values conservatively select serial.
- Experimental direct fused Q4_K/Q6_K row-dot was evaluated but did **not** provide consistent microbenchmark improvement; reverted to the previously certified scalar dequantization-plus-dot path, not committed as optimization.
- Reproducible helper tools/ai/lfm3_qk_benchmark.c builds via tools/ai/lfm3_qk_smoke/CMakeLists.txt; tools/ai/lfm3_r8e4_perf_probe.py records per-process wall time, observed RSS and Windows OS peak working set. No source GGUF weights copied.

## Hardware and workload

Windows, MSVC Release, 8 physical / 16 logical CPU cores (as observed through psutil). The source LFM3-1.7B-Q4_K_M.gguf is 1,099,627,808 bytes at G:/project/cika/build/lfm3_rudy/LFM3-1.7B-Q4_K_M.gguf; all 24 layers and 128k tied vocabulary are used. The local CPU/memory contention can change as concurrent Python 3.15.2 work runs; values below are samples, NOT statistically controlled p50/p95.

## Measured performance

| Workload | Baseline | Optimized | Approx. speedup |
|---|---:|---:|---:|
| One-token full 24-layer forward, worker1 vs worker4 (warm-run test suite) | 4.476 s | 1.774 s | 2.52x |
| Same, worker1 vs worker8 | 4.476 s | 1.434 s | 3.12x |
| Real chat 'Hi' producing 8 tokens (previous R8-E3 vs R8-E4) | 85.43 s | 36.86 s | 2.32x |
| Real chat 'Hi' producing 32 tokens (previous R8-E3 vs R8-E4) | 198.50 s | 86.594 s | 2.29x |

The 1-token full-forward numerical reference remains exactly matched: last hidden L2 14.8841554; final norm L2 67.2643614; logit[0] 14.6232777; EOS 6.60397959. All 24 layer norms and checked hidden vector entries still pass the prior independent GGUF+NumPy oracle.

One full-vocabulary top1 3-run benchmark sampled (contention-dependent):
- Earlier run: workers 1=1850.191 ms, 2=1770.669 ms, 4=905.037 ms, 8=438.339 ms.
- Later run: workers 1=649.529 ms, 2=679.091 ms, 4=358.924 ms, 8=206.633 ms.
- Both runs produced **exact same token ID 0 and F32 logit 14.623276** for 1/2/4/8 worker, matching independent 128k-row GGUF+NumPy oracle. Higher concurrency is optional, not a universal performance guarantee.

Measured single-process memory (Windows):
- Native 24-layer forward, 4 workers: sampled peak RSS **834.41 MiB**, OS peak working set **856.42 MiB**, wall **1.969 s**, exit 0; build/lfm3_r8e4_forward4.json.
- Chat 8-token, 4 workers: sampled peak RSS **1106.07 MiB**, wall **36.86 s**, exit 0; build/lfm3_r8e4_chat8.json.
- Chat 32-token, 4 workers: sampled peak RSS **1106.08 MiB**, wall **86.594 s**, exit 0; build/lfm3_r8e4_chat32.json.
- RSS measures resident pages in this Windows process and does not represent maximum committed RAM, container overhead, or actual Instabox CPU/RAM behavior. System 8 GiB deployment remains conditional on separate real-host certification.

## Validation evidence

- MSVC Release build succeeded, targeted GGUF 24-layer model suite PASS. Real GGUF layer2/global and layer4/SWA attention numerical parity and 8192 FFN reference values unchanged; deterministic ShortConv oracle PASS.
- New real Q4_K 7680-row matrix-vector test passes byte-for-byte for 1,2,4,8 workers and verifies output buffer remains untouched on invalid worker count, wrong dimension or truncated real GGUF matrix input.
- Greedy 128000/128000 token test with 1,2,4,8 workers exact F32 logit equality, independent NumPy token ID parity and invalid worker-count guards PASS.
- Final post-hardening combined test invocation included testNativeLFM3Suite, testNativeLFM3ForwardSuite, testNativeLFM3TokenizerSuite, testNativeLFM3ChatSuite (exit 0); testNativeLFM3SamplingSuite, testNativeLFM3GenerateSuite, QK and attention CTest smoke (exit 0, command cmd_1793585807478_mricb). 3-step native generation test PASS in 8.48 s.
- Post-optimization real 'Hi' 8-token and 32-token outputs are unchanged from previous stage and both exited 0; 8-token text 'Hello! How can I help you today'; 32-token output still truncated into JSON-like continuation by 32-token cap.

## Release and further optimization limits

- 231 complete test suites were NOT run in one combined full battery; only focused native and tokenizer regressions certified.
- No full-sequence comparison to official LiquidAI PyTorch logits or proof of model reliability for nontrivial multi-turn prompts. No production GO.
- No controlled p50/p95 for varied prompts, cold model page faults, server resource quotas, multi-tenant fair scheduling or contention under 4-vCPU Instabox. Repeated worker creation per projection may be further optimized with bounded persistent worker pool.
- Model GGUF remains read-only; no llama.cpp runtime added; no new worktree, no reset/clean/stash, no push. Concurrent Python 3.15.2 edits are excluded from commit.
