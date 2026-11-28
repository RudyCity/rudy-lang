# Rudy Lang — Second Independent Re-Audit After R4 P0/P1 Remediation

**Date:** 2026-10-31 (Asia/Jakarta)  
**Workspace:** `<REPO>`  
**Branch / HEAD:** `master` at `21a8ca8`  
**Remediation commits:** `5d5051f` (P0) and `21a8ca8` (P1)  
**Author of this audit:** Independent code/test inspection, not delegated to the implementing Agy  
**Certification decision:** **NO-GO for production/untrusted-input certification.** Real BitNet forward numerics work and original P0/P1 are substantially improved, but newly identified lifecycle UB and unbounded legacy API require correction. Passing tests does not close these gaps.

## Evidence & test scope

- Verified both commits and source changes in `include/rudy/ai/native/bitnet.h`, `src/ai/native/bitnet.c`, `src/ai/native/cpu/scalar.c`, `src/ai/native/tensor.c`, and `tests/test_suite_native_inference.c`.
- Independently rebuilt Release `rudy_test`: `cmake --build build --config Release --target rudy_test`, **PASS** (command `cmd_1793415223659_xxcn4`).
- New full-suite invocation launched separately and its stdout/stderr captured in `build/r4_independent_final.stdout.log` and `build/r4_independent_final.stderr.log`. **Final result: 224/224 PASS, 0 failures, 402.57 seconds, verified directly from the independent stdout summary.** The logs show deterministic Hamlet F32 prefill Top-1 token 1 / 20.194801, decode `41041` at pos 12 and `1169` at pos 13, Indonesian F32 top-1 token 42/logit 11.746106 and I8_S top-1 token 42/logit 12.136272. Whole-model F32 vs I8_S cosine similarity was 0.999762.
- Prior Agy report `docs/audits/2026-10-31-rudy-native-r4-remediation-verification.md` records targeted `1/1` PASS (221.91s), all 224 suites PASS (232.52s), with two English/Indonesian prompts and offline external oracle comparisons. This audit **does not** treat reported results as independent proof.

## Verified improvements from the two remediation commits

1. **Original P0-01 — materially fixed in the native R4 execution path.** `rudy_bitnet_bitlinear_checked` now validates non-null view+desc, exact I2_S rank/dims, packed span vs `byte_length`, scale tail, enum and claimed input/output/scratch capacities (`bitnet.c:391–523`); `forward_layer` calls it with actual statically-sized scratch buffers.
2. **Original P0-02 — materially fixed at top-level token entry.** `forward_token` enforces `pos == kv->current_len`, checks allocated cache and capacity, rolls back partially written K/V on failure, and commits `current_len` only after the full token pass (`bitnet.c:753–827`). Prefill prechecks all tokens/length and refuses nonempty caches (`829–877`). Reset/truncate explicitly invalidate data.
3. **Original P1-01 — main forward path now heap-free at the attention step.** `forward_layer` calls `rudy_native_scalar_gqa_causal_attention_scratch` with `scratch->attn_scores` (`bitnet.c:629–639`); that helper does not allocate (`scalar.c:622–683`). The older general helper still allocates when its score window is over 512, and the checked BitLinear API still allocates if invoked with null scratch. Thus “no malloc anywhere” would be inaccurate; **normal R4 path** is heap-free by source inspection. No independent allocator-interception test was demonstrated.
4. **Original P1-03 — improved GGUF metadata/type verification.** Schema checks reject wrong architecture `bitnet-b1.58`, block count 30, FFN 6912, Q/KV head count, embedding F16 rank-2, tied output and F32 output norm (`bitnet.c:139–191`), plus layer shapes/scale. Full metadata completeness remains open (below).
5. **Original P1-04 — bounded KV allocation is now available** via `rudy_bitnet_kv_cache_init_budget` and `max_budget_bytes` with per-session required-bytes computation (`bitnet.c:25–60`). Full 4096-token F32 KV still costs **629,145,600 bytes = 600 MiB per session**, not counting mmap model or other allocations.

## Outstanding findings / regression risks

### P0-N1 — Uninitialized lifetime flags read before initialization (CONFIRMED SOURCE; production blocker)

- `src/ai/native/bitnet.c:25–33`: `rudy_bitnet_kv_cache_init_budget` reads `kv->is_allocated` on the caller object **before** `memset(kv,0,...)`. If that flag happens to be nonzero on uninitialized storage, it calls `rudy_bitnet_kv_cache_free`, potentially freeing indeterminate pointers. `tests/test_suite_native_inference.c:1282–1283, 1325–1326` directly declare `RudyBitNetKVCache kv;` / `full_kv;` without initialization and pass them to init. Tests passing does not make this defined C behavior.
- `src/ai/native/bitnet.c:126–132`: `rudy_bitnet_model_load` likewise reads `model->is_fully_bound || model->base.is_tensor_bound` before zeroing the struct. `tests/...:1210–1211` declares an uninitialized `RudyBitNetModel model;` and calls load. Invalid old-flag values may lead to unbinding/freeing stale pointers.
- **Remediation:** Define a constructor/explicit init (requiring zeroed objects), add a stable magic/lifecycle state only if it can be verified without reading indeterminate C memory, or introduce an opaque heap-managed handle with safe `create/destroy`. Make first-initialization and reinitialization distinct APIs. Zero-initialize *all* test call sites and add robust repeated lifecycle / sanitizer tests. Do not call production-safe until fixed.

### P1-N2 — Legacy unsized BitLinear API remains publicly unsafe

- `include/rudy/ai/native/bitnet.h:157–165` exposes `rudy_bitnet_bitlinear` without input/output/scratch capacities. `src/ai/native/bitnet.c:525–543` calls the checked API but synthesizes capacities as `(size_t)k_cols`, `(size_t)m_rows`, and `(size_t)k_cols` for nonnull scratch; these are **assumptions**, not measured actual memory bounds.
- The protected production graph uses the safe new API; keep the legacy routine strictly internal/deprecated or remove the public entry point. Enforce explicit capacities and add a negative test where legacy caller-provided storage is short. The checked interface still trusts caller-provided lengths by contract.

### P1-N3 — Direct single-layer KV path permits rewrites of committed positions

- `rudy_bitnet_forward_layer` checks `pos > kv->current_len`, not `pos == current_len` (`bitnet.c:565–576`), and writes K/V immediately at `pos` (`620–624`). This is necessary for per-layer token assembly, but as a **public** API it can be invoked at `pos < current_len` to overwrite a previously committed position and leave cache current_len inconsistent with the new contents.
- Fix by making it private/internal or providing a transaction token / per-layer cursor that prevents stale-position overwrites; negative tests must invoke `forward_layer` directly, not only `forward_token`.

### P1-N4 — Metadata policy incomplete

- `rudy_native_tensor_registry_load` now parses `context_length` and `embedding_length`, and tests verify expected values on *one real* model (`tests/...:1242–1249`), but `rudy_bitnet_model_load` does **not** reject mismatched `reg->context_length` or `reg->embedding_length`; the forward graph hardcodes RoPE base and RMS epsilon.
- Require immutable architecture metadata to match the native kernel assumptions (including context length and relevant RoPE/norm hyperparameters). Add malformed GGUF negative fixture tests, not just assertions reading metadata for valid file.

### P1-N5 — Numeric certification remains limited

- Offline oracle parity for real English Hamlet prompt is useful: token Top-1 `1`, Rudy F32 logit `20.194801`, external oracle `20.246067`, delta `0.051266`; 10/10 Top-10 ID order match. Incremental next predictions include `41041` then `1169`. **No independent intermediate Q/K/V/attention/FFN tensor oracle** was added.
- On Indonesian test, F32 Top-1 `42` is close to oracle, but Top-4 and Top-5 ranking is swapped relative to oracle, and rank 9/10 also differs according to the fixed report. The test only asserts top-1 within 0.1, top-2 ID and a loose F32-vs-I8_S cosine threshold `>0.98` (`tests/...:1754–1777`). Whole-model I8_S Top-1 logit differs from external reference by ~0.352 and was not given a comparable strict acceptance limit.
- Add independent per-stage oracle dumps and wider prompt corpus; establish tolerances for F32 and I8_S separately and capture complete ranking differences. Do not claim “full 100% Top-10 oracle parity across multiple prompts.”

### P1-N6 — KV memory cap is per-session, not global runtime quota

- The default `rudy_bitnet_kv_cache_init` uses `RUDY_BITNET_KV_MAX_BUDGET_BYTES` (600 MiB) rather than the declared `RUDY_BITNET_KV_DEFAULT_BUDGET_BYTES` (75 MiB). A 4096-token session is allowed by design; it is **not** a global resident-set cap or multi-tenant fair scheduler.
- Need admission control/aggregate KV usage & max sessions before production concurrency claims. Distinguish the per-cache allocation budget from a process-wide memory limit.

### P2-N7 — R5 CLI/provider pathway is not included

- Native R4 functions are used in tests and native code, but an end-user inference CLI and streaming/generation state machine remain R5 scope. No performance benchmark or speedup over external llama runtime was independently established.

## Fresh external Indonesian oracle replay (independent)

Executed the separate offline `G:/project/cika/build/bitnet_b158_2b4t/official_logit_probe/official_logit_probe.exe` with GGUF path and prompt `Ibu kota Indonesia adalah`, topk=10 (command evidence `cmd_1793415726304_2lelh`), **PROMPT_TOKENS=13**. Direct observed oracle Top-1 ID=42, logit=11.7844334; Top-2 ID=40, logit=10.8157187; Top-3 ID=1451, logit=10.3785582; Top-4 ID=33, logit=9.37236118; Top-5 ID=64690, logit=9.36121178. Native F32 ID42 logit11.746106 (delta~0.03833), ID40 logit10.310730 (**delta~0.50499**), Top-4/5 reversed. Native I8_S ID42 logit12.136272 (**delta~0.35184**). Thus Top-1 ID parity and close F32 top-1 hold, but the broader claimed multi-prompt logit/ranking equivalence is **not** proven to tight tolerances; full top-10 order is not identical on the Indonesian prompt. The old Agy report's token-piece labels at ID 40 differ from this separately executed oracle output; do not rely on informal piece names, compare token IDs and logits.

## Audit decision / gating

**R4 real forward functionality: verified by source and reproducible numerical fixtures.**  
**R4 production security & general model certification: NO-GO** due to P0-N1 and remaining P1 issues.

Repair priority: (1) P0-N1 initialization/ownership UB + tests; (2) P1-N2 public legacy interface; (3) P1-N3 direct-layer sequence; (4) P1-N4 metadata enforcement and malformed fixtures; (5) P1-N5 broader independent numeric gate; (6) P1-N6 aggregate RAM/scheduler; only then R5 rollout.

**Workspace safety:** Existing uncommitted `src/stdlib/builtin_stdlib_io.c`, untracked prior R4/R5/R6 docs and plan were preserved. No worktree, branch, push, or production-source edits were performed by this audit. This audit note is a new untracked documentation file.

**Limitations:** Code-level proof of potentially invalid free and undersized caller-buffer paths, not exploit crash reproduction, fault injection or ASan/UBSan certification. The full-suite result for this independent run is confirmed 224/224 PASS by the final stdout summary. No allocation sanitizer/Valgrind or external intermediate oracle dumps were run.
