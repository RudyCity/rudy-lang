# Rudy Lang — LFM3 Official Architecture Review and Shared RoPE Coefficient Optimization

**Date:** 2026-11-02 (Asia/Jakarta)
**Workspace:** `G:\project\rudy-lang`, branch `master` (in-place, no worktree).
**Scope:** one targeted native C11 optimization in `src/ai/native/lfm3_attention.c` and independent verification against the existing oracle. Not a model release.
**Verdict:** **operator microbenchmark and scoped numerical parity PASS; full-model speedup, official full-sequence BF16/PyTorch parity and Instabox production release NOT CERTIFIED.**

## 1. Official source findings

Liquid AI's official LFM3-1.7B model card describes 24 tri-hybrid layers (13 gated short convolutions, 5 window-256 SWA, 6 global attention), a 256K token context and 128K vocabulary. The Rudy native GGUF adapter already implements these *topological* components, with the known quantized precision and memory quotas. Head-wise gating and separate global/SWA RoPE policy were already represented; do not rebuild them.

The official guide also specifies comprehensive chat templates (multi-turn roles, tool calls, deferred tool search, optional thinking/preserve-thinking). Rudy's current `rudy_lfm3_chat_encode_user_prompt()` only implements a verified bounded system/user subset, and native `RUDY_LFM3_GREEDY_GENERATION_MAX_TOKENS` currently caps one call to 32 generated tokens. Neither 256K end-to-end memory certification nor tool calling is implied by a metadata context-length constant.

Official reference:
- https://huggingface.co/LiquidAI/LFM3-1.7B
- https://huggingface.co/blog/LiquidAI/lfm3
- https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/modeling_lfm3.py
- https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/chat_template.jinja

Do not compare Liquid AI's heterogeneous device/GPU-offload Q4_0 edge benchmarks directly to Rudy's CPU-only Windows Q4_K_M results.

## 2. Code review and specific change

Prior native `rudy_lfm3_attention_step` calls exported `rudy_lfm3_attention_apply_rope` for every query head and every KV head, recomputing `pow/cos/sin` even though head_dim, token position, RoPE theta and attention kind are identical across all heads for this step. With 16 query and 4 KV heads, the transcendental coefficients were redundantly recomputed up to 20 times per pair.

Implemented two private helpers:
- `prepare_rope_coefficients`: computes float32-rounded sine/cosine coefficients only once per token and per attention block using the exact same FP64 angle formula and the existing full-SWA/half-global policy.
- `apply_rope_coefficients`: applies cached per-step coefficients to each local Q/K head, retains finite output rejection and state transactional semantics.

The exported `rudy_lfm3_attention_apply_rope` function remains unchanged as the independent in-tree reference. No precomputed tables are stored across sessions; no new cache ownership or thread-safety concern is introduced. The weights, ShortConv path, GGUF loader, KV allocation and generated-token API remain unchanged. Stack local coefficients are bounded by the existing max 128 head_dim and are never calculated from unbounded external sizes without the normal config gate.

## 3. Verification

- Baseline from HEAD in `build/lfm3_rope_before.c`; optimized production source in `src/ai/native/lfm3_attention.c`. Benchmark binaries independently built with MSVC 19.44, Release.
- `cmake --build build/lfm3_attention_smoke --config Release && ctest --test-dir build/lfm3_attention_smoke -C Release --output-on-failure`: PASS 1/1; 7-step standalone Python reference (global and SWA), SWA boundary 255/256/257, malformed/rollback checks.
- `cmake --build build/lfm3_f0_profile --config Release --target rudy_test`: exit 0.
- Isolated native `testNativeLFM3ForwardSuite`: exit 0; independent GGUF+NumPy 24-layer one/two/three-token outputs remain within existing tolerance. Note concurrent three-token test contribution already present in repo; this change did not author that oracle.
- Isolated native `testNativeLFM3GenerateSuite`: exit 0; sampled greedy token IDs remained `[0,0,0]` with applicable independent token0 oracle.
- `git diff --check -- src/ai/native/lfm3_attention.c`: PASS.
- Concurrent Python 3.15.2 modifications and staged unrelated test changes untouched.

## 4. Performance evidence

**Full attention oracle suite** (including SWA size-256 loops, process startup and unrelated tensor softmax code) ran 8 alternating samples each: legacy median 0.329136s; new median 0.333057s. The difference is below environmental noise; **no full attention suite performance improvement can be asserted**.

**Isolated cost-sensitive RoPE microbenchmark:** 3,000 independent global attention token-position=0 steps, 16 Q heads, 4 KV heads, head_dim 128, capacity 1, repeated in alternating A/B order for 10 processes each on one Windows host. Exact output checksums match `-36.0000003`. Median source-backed results (raw JSON at `docs/audits/2026-11-02-rudy-lfm3-rope-coefficient-microbench.json`):
- Legacy: 0.094237 seconds.
- Shared coefficients: 0.038701 seconds.
- **2.435x faster on this narrow microbenchmark**, not a model-level speedup.

The difference arises mainly from removing repeated per-head transcendental operations in a deliberately low-cache test. Whole-model prefill/decode is dominated by quantized matrix-vector operations and requires independently repeated benchmark runs; don't generalize the factor.

## 5. Next high-impact, source-grounded implementation priorities

1. **Bounded batched/multi-token prefill**, first with exact numerical reference for 8/32 prompt tokens; do not assume the 256K metadata limit means Rudy can process or serve that length within current session budgets.
2. **Native quantized matvec profiling** and optional op-specific scratch reuse, especially Windows per-operation thread creation. Previous persistent thread-pool and fused AVX2 trials were slower and reverted; no automatic reintroduction.
3. **Official chat-template coverage**: multi-turn roles, explicit tool calls and results, deferred tool declarations, thinking control, and safe ChatML boundary tests. Implement only with exact official tokenizer/chat template fixtures. Preserve untrusted-content escaping/role boundary isolation.
4. **Memory-validated growing/page-based global KV** for long context; six global layers at F32 KV consume substantial memory even when SWA stays capped. High-context claims require actual measured host memory and exact logits parity.
5. **Real Instabox 4-vCPU/8-GiB repeated benchmark** (p50/p95 TTFT and tok/s, process/cgroup memory, page faults and CPU workers 1/2/4) before production choice.

**Release gate:** NO-GO until official checkpoint full-sequence parity and host-specific performance/safety certification. No blanket git staging, no push.
