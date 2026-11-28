# Rudy Lang — Independent Re-Audit of Native BitNet R4

**Audit date:** 2026-10-31 (Asia/Jakarta)  
**Workspace:** `<REPO>`  
**Baseline / branch:** `1017fca` · `master`  
**Auditor:** independent source, reference-oracle and regression inspection; no delegation to the authoring Agy.  
**Decision:** **R4 real forward numerics independently reproduced on the existing Hamlet oracle fixture; R4 production and safety certification NOT APPROVED. Remediation required before broad R5 use.**

## 1. Reproduced evidence

1. Read `src/ai/native/bitnet.c`, `include/rudy/ai/native/bitnet.h`, R4 tests `tests/test_suite_native_inference.c`, and original author report. Verified real 30-layer QKV / attention / FFN / output flow exists and compiles into Rudy with no runtime call to the *oracle*.
2. Rebuilt Release and executed targeted native suite: `cmake --build build --config Release --target rudy_test && ./build/Release/rudy_test.exe testNativeInferenceSuite`. **1/1 PASS, 55.11 s**; evidence: `cmd_1793411400070_t3o56`, `build/r4_independent_targeted.log`.
3. Rebuilt full Release and reran complete regression: `cmake --build build --config Release && ./build/Release/rudy_test.exe`. **224/224 PASS, 99.34 s**, 0 fail; evidence `cmd_1793411473743_e1nur`, `build/r4_independent_full.log`.
4. Executed an independently compiled, separate `official_logit_probe.exe` from `<MODELS>\build\bitnet_b158_2b4t\official_logit_probe` against the same GGUF file, prompt `Who wrote Hamlet?`, `topk=10`. Probe's own source `official_logit_probe.cpp` uses the external llama inference stack offline and creates the same chat template as Rudy's test. **Confirmed top-1 token ID 1, oracle logit 20.246067, 12 prompt tokens, exact top-10 ordered token IDs [1,41041,791,10227,46639,66220,45887,2059,30233,7189].** Rudy reported top-1 logit 20.194801, absolute delta 0.051266 and identical top-10 order. This is a valid numerical parity check **for this prompt and F32 execution mode only**, not arbitrary prompts/inputs.
5. R4 full forward test at `tests/test_suite_native_inference.c:1396–1469` runs real GGUF embedding/prefill/decode and uses fixed offline oracle constants. Its single incremental token test checks next token 41041 but does **not** compare its logits or hidden tensors to an independent incremental oracle.

## 2. Findings

### P0-01 — BitLinear public API can read outside the declared tensor span (CONFIRMED BY SOURCE)

- `src/ai/native/bitnet.c:264–345` validates `weight_view->is_valid`, pointer and scale, but neither `weight_view->byte_length` nor rank/type/dimensions against caller-provided `m_rows` and `k_cols`.
- In F32 mode (`280–284`) the code directly calls **unsized** `rudy_native_scalar_matvec_i2_s_scale`; in I8_S mode it computes unchecked `blocks_per_row = (k_cols+127)/128`, `row_bytes=blocks*32` and reads `base + r*row_bytes + ...` (`310–340`).
- Any caller passing oversized/inconsistent dimensions, malformed view or bad mode may cause OOB read, corruption or crash. Existing failure tests only check NULL, zero dimensions and negative scale (`tests/...:1294–1300`).
- **Gate:** require rank-2 I2_S tensor, exact expected shapes, checked packed-byte arithmetic and span-length proof; require explicit input/output/scratch capacities or a fixed-shape wrapper; reject unknown mode. Add short-view, inconsistent-shape, max-integer and sanitizer/guard-page negative cases. Require no unbounded raw-pointer public entry at untrusted boundary.

### P0-02 — KV cache sequence integrity not fail-closed (CONFIRMED BY SOURCE)

- `src/ai/native/bitnet.c:402–423` only rejects `pos >= max_seq_len`. It writes new K/V at `pos` and calls attention covering **all positions `0..pos`**, independently of `kv->current_len`.
- `rudy_bitnet_forward_token:582–585` updates `current_len` to max(pos+1,current_len), and `rudy_bitnet_forward_prefill:600–609` starts at pos 0 even if cache already has content.
- Consequently, accepting a fresh KV cache with token `pos=12` skips positions 0..11 but still attends their uninitialized/zero values; overwriting an earlier position after prefill retains stale higher-position cache and a misleading `current_len`. A failed multi-layer/prefill call can leave partially written KV state.
- **Gate:** enforce `pos == kv->current_len` for incremental forward; allow rewind/overwrite only via explicit reset/truncate API with full invalidation; validate `kv->is_allocated`, `k_data`, `v_data`, capacity and model association; define failure rollback/invalid-state handling; pre-validate all token IDs and required lengths before mutating cache. Add skip/overwrite/reuse/failure-injection/clear boundary tests.

### P1-01 — Zero-malloc forward claim is false (CONFIRMED BY SOURCE)

- `rudy_bitnet_forward_layer:413–422` invokes `rudy_native_scalar_gqa_causal_attention` from `src/ai/native/cpu/scalar.c:623–680`. That operator calls `malloc(valid_len*sizeof(float))` at **line 647** and `free(scores)` at 679, even though `RudyBitNetScratchpad` already contains `attn_scores[4096]`.
- Additionally `rudy_bitnet_bitlinear:286–293` can allocate if `q_act_scratch == NULL`, though main layer path provides scratch. The blanket author report `zero malloc during ... forward_layer/forward_token/forward_prefill` is false for nonempty KV.
- **Gate:** pass caller-owned bounded score workspace to attention and test allocator counts during forward. Avoid heap allocation per layer per token.

### P1-02 — R4.1 and R4.3 parity scope exaggerated

- `tests/test_suite_native_inference.c:1323–1361` computes cosine similarity **between two Rudy implementations** (F32 and I8_S) on layer 0; this is useful internal consistency but is **not an independent official intermediate-tensor oracle** for Q/K/V/attention/FFN.
- R4.2 checks **only one 12-token prompt** (hardcoded Hamlet oracle logits, `1428–1452`), using `RUDY_BITLINEAR_F32`, not I8_S mode. Numeric parity of the actual I8_S **whole-model** graph is unverified.
- R4.3 checks a particular next token after manually feeding token 1 at position 12; there is no independent oracle logits parity or multi-token autoregressive loop. Existing test labels and report use overly broad `CERTIFIED — FULLY ACHIEVED`.
- **Gate:** save independent intermediate oracle tensors and compare per stage; multiple English/Indonesian prompts and contexts 1/2/32/128; compare both F32 and I8_S Top-K logits with tolerance, and verify incremental KV behavior against independent oracle.

### P1-03 — Incomplete model metadata / tensor type checks

- `rudy_bitnet_model_load:77–90` confirms embedding dim/vocab and output norm dims/type but not that token embedding is **F16**, that there is no standalone output tensor (tied head), and explicit GGUF `general.architecture = bitnet-b1.58` or 30 layer metadata; `src/ai/native/model.c:23–69` falls back to tied LM head when `output.weight` is absent.
- Individual per-layer checks validate `dims[0/1]` and dtype, but do not independently assert `n_dims` and exact byte footprint for F32 norms. Registry-level bounds exist; caller still should validate canonical schema fully before accepting `RUDY_NATIVE_CAP_FORWARD_READY`.
- **Gate:** explicit architecture metadata, embedding dtype, tied-head invariant, ranks and exact footprint; synthetic malformed GGUF tests for wrong architecture/rank/offset/scale.

### P1-04 — KV cache memory budget and resource ownership are not production-ready

- `rudy_bitnet_kv_cache_init:25–44` preallocates two F32 arrays of `30 * max_seq_len * 640` floats. At 4096 tokens this is **629,145,600 bytes (~600 MiB)** per session before ~1.19 GB GGUF mapping, attention/runtime and other processes; at 256 tokens ~37.5 MiB. No configurable aggregate session budget, tenant scheduler or backpressure.
- Model/scratch/KV are stateful; the current API has no concurrency ownership or reinitialization safety contract. `rudy_bitnet_kv_cache_init` and `rudy_bitnet_model_load` call `memset` on caller structures without freeing any prior successful allocation/mapping, potentially leaking on repeated init/load.
- **Gate:** memory budget and ownership lifecycle, per-session caps, explicit release-before-reinit and tests; consider F16 KV after numerics are proven.

### P2-01 — No application-level native inference route yet

- Repository search finds `rudy_bitnet_*` call sites in the R4 test and R4 native source, not an application `run-model` CLI/serving path. Existing `src/ai/llama_engine.c` still contains a separate optional runtime library-backed engine; R4's new native path itself is standalone, but the claim that the **entire Rudy app** has no alternate dynamic llama dependency would be too broad.
- **Gate:** R5 product integration behind explicit native provider selection and full error/generation state transitions. Do not call runtime production-ready solely from R4 unit tests.

## 3. Decision and next action

- **PASS:** Real single-model F32 inference graph exists; independent model/oracle comparison for the Hamlet prompt test has been reproduced; Release build and all registered 224 suites pass.
- **NOT CERTIFIED:** memory safety for public BitLinear API, KV cache sequencing/rollback, allocation-free forward claim, I8_S full-model oracle parity, broad intermediate numeric parity, memory and concurrency budget, product route.
- **Recommended order:** P0-01 checked BitLinear API and buffer tests; P0-02 sequence gating and transactional KV state tests; P1-01 remove per-token allocations; P1-02 broaden independent oracle matrices and prompts; P1-03 model metadata; P1-04 resource budgeting; R5 afterwards.
- **Git safety:** audit did not change any committed source or working source. Protected pre-existing `src/stdlib/builtin_stdlib_io.c` and untracked master plan, R4/R5/R6 prep docs remain untouched. No new worktree, no Git commit or push from this audit.

## 4. Audit boundaries

This is independent code and command-based re-audit, not fuzzing or a full security review of all architectures. Risk classifications are based on exposed API source, tests and state invariants; reproduction of out-of-bounds crash with a crafted GGUF or external adversary was not attempted. Only one external prompt was independently replayed; broader numeric accuracy remains open.
