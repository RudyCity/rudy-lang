# Rudy Lang R8-E15B — Opt-In Full-Model Paged FP16 KV Integration Verification

Date: 2026-11-02 (Asia/Jakarta)
Workspace: `<REPO>`, branch `master`; in-place edits, no new worktree.
Status: **Scoped functional/rollback/numerical PASS; production NO-GO.**
Baseline: native LFM3-1.7B GGUF Q4_K_M with FP32 KV. FP32 remains default.

## Implementation

- Added optional paged-FP16 ownership to `RudyLFM3AttentionState` without changing existing `rudy_lfm3_attention_state_init` default. New `rudy_lfm3_attention_state_init_paged_fp16` initializes only page-table backing until actual tokens are appended.
- `rudy_lfm3_attention_step` now reads previous K/V from the actual paged FP16 backend with on-demand FP32 decode, while keeping the existing RoPE/head-wise attention math. It publishes a newly encoded KV slot only after successful attention computation and budget checks.
- `rudy_lfm3_attention_checkpoint`/`rudy_lfm3_attention_rollback` unify F32 and FP16 snapshots. The FP16 snapshots include the previous absolute position, unmodified binary16 KV of a displaced SWA slot, and whether the target page existed before the attempted token.
- `rudy_lfm3_paged_fp16_kv_checkpoint`/`rudy_lfm3_paged_fp16_kv_rollback` implement raw-bit restoration and release newly allocated pages when a token fails, including refunding page budget. Both block-level attention projection failure and whole-forward late-layer failure call these APIs.
- `rudy_lfm3_forward_session_init_paged_fp16` creates 11 FP16 paged attention layers and 13 ShortConv state sets using a **conservative per-attention-layer fixed share** of the session cache budget: `(max_cache_bytes - sizeof(shortconv_state))/11`. No layer can borrow another layer's unused share.
- `rudy_lfm3_forward_paged_fp16_charged_bytes` reports the internal cache payload/table/page-metadata accounting plus ShortConv struct size, **not** process RSS or allocator bookkeeping overhead. FP32 initialization stays unchanged and is the production default.

## Numeric verification and memory evidence

On native Windows MSVC Release, `testNativeLFM3ForwardSuite` executed real Q4_K_M GGUF, full 24-layer forward with two independent session modes:
 
| Step | Max abs final FP16 vs F32 | delta logit token 0 | full-vocab greedy ID |
|---|---:|---:|---|
| token 0 | 0 | 0 | F32=FP16=0 |
| token 1 | 0.00961208344 | 0.00389003754 | F32=FP16=33305 |
| token 2 | 0.00947040319 | 0.00176620483 | F32=FP16=0 |

- The original three steps passed a permissive 0.25 maximum-delta gate. The test was extended to **eight consecutive causal GGUF tokens** (input IDs 0..7). All eight F32/FP16 full-vocabulary greedy IDs matched **[0, 33305, 0, 0, 4, 4, 64019, 7]**, with largest observed final normalized vector absolute delta **0.0199120045** at t=4. Additional per-step deltas t=3..7: 0.0152039826, 0.0199120045, 0.0141448975, 0.0161221027, 0.0170369148. All values were observed in the Windows native real-GGUF test on 2026-11-02. This is **not** a proven error bound for long contexts, different prompts, or other GGUF formats; it is one real-model input sequence.
- Corrupted FFN at layer 23 was injected **before the first token**, testing cleanup of all 11 newly allocated pages. Token position, cached counts, memory charges, and outputs remained unchanged.
- A second injected late-layer failure was tested **after one successful token**, verifying rollback of previously existing page data, all 11 attention caches, ShortConv state, output isolation, and exact memory charges. After restoration, retry matches FP32 within the scoped numerical thresholds.
- `rudy_lfm3_forward_session_reset` returned internal charged bytes to their pre-token level; the first post-reset token matches F32 exactly.
- Logical capacity **262,144** was admitted with **16 MiB** session cache budget and actually completed its **first real 24-layer token** using page-on-demand storage. A separate constrained budget accepted page tables but correctly denied the first token when the page would exceed its fixed share; output and position remained unchanged. This is not evidence of **262,144-token processing**.
- An 8-token-capacity FP16 session's reported charged cache bytes after first page allocation were **3,476,428 bytes**, including the ShortConv state; not peak RSS. Expected 256K payload accounting still approaches ~3.014 GiB before paging overhead.

## Linux sanitizer and other regression

- Ubuntu/WSL GCC C11 `-Wall -Wextra -Werror` syntax checks on the changed FP16 backend, attention, attention model and forward: **PASS**.
- GCC AddressSanitizer + UndefinedBehaviorSanitizer real paged-attention integration: **PASS** at 48 GLOBAL and 258 SWA steps, including SWA ring wrap, rollback and reset. Max independent native F32 vs paged FP16 attention-output absolute deltas: **2.18860805e-7 (GLOBAL)** and **1.33347698e-4 (SWA)**.
- GCC ASan/UBSan backend standalone 256K logical page allocation/denial, SWA 260-token lifecycle: PASS.
- Windows MSVC Release build and existing F32 full-model independent NumPy three-token regression, native generation three-token, and chat template/tool calling suite: PASS.

## Explicit remaining gates / risks

1. **No independently derived 8/32-token official BF16/PyTorch parity** for FP16 paged inference, no >258 token real-model proof, and no verified 256K real-model quality/throughput.
2. The current naive FP16 decode repeats full KV row decompression per attention head, potentially regressing long-context CPU throughput. Profile, optimize and compare p50/p95 against F32 before production use.
3. Fixed per-layer budgeting is conservative and may reject tokens with capacity remaining in other layers. The page metadata/payload accounting **excludes** general allocator overhead, model mapping and other runtime memory.
4. Process-wide multiple-session fairness and dynamic cgroup quota enforcement are not in scope. No Instabox 4-vCPU/8-GiB end-to-end benchmark yet.
5. Repeated rollout/cancellation, allocator failure injection at each page boundary, state-corruption fuzzing, and full 232-suite regression are still pending.

**Do not silently enable FP16 as the default. Do not claim 256K production support.**
No commit or push performed in this session; concurrent Python 3.15.2 changes remain untouched.
