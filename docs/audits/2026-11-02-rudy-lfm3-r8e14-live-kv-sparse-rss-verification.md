# Rudy Lang R8-E14 — Live-Slot KV Cache Reset/Free Memory Safety

Date: 2026-11-02 (Asia/Jakarta)
Workspace: `<REPO>`, branch `master`, in-place edits only.
Scope: first-party native LFM3 FP32 attention state lifecycle. Not a change to model weights, KV precision, forward math, or chat API.

## Defect and remediation

Before this change, `rudy_lfm3_attention_state_reset()` performed a `memset` across the full configured KV capacity and positions array, and `rudy_lfm3_attention_state_free()` performed a volatile write across the same full capacity. With a very large **virtual** F32 cache admission and a conversation of only a few tokens, those writes unnecessarily faulted previously untouched zero pages into physical RSS. Full 256K native F32 session KV admission is still **6,461,032,508 bytes (~6.017 GiB)** excluding weights and the broader process.

`src/ai/native/lfm3_attention.c` now scrubs **only published resident KV slots** as a verified causal range of `cached_tokens` slots, including modulo-wrap for SWA. Initial `calloc` memory is already zeroed; all successful steps publish exactly one slot. On reset: validate every candidate position before writing any KV, scrub keys/values/position metadata with a volatile byte store, then set `cached_tokens=0` and `next_position=0`. On free: perform the same live-slot scrub, but **fall back to full-buffer clearing** if the state is corrupt to avoid leaving potentially sensitive KV uncleaned. The state is still caller-owned and cannot be concurrently mutated. A redundant size check on the uint32 capacity was removed since `config_valid` bounds it to 262144, so the file builds under Linux GCC `-Werror`.

`include/rudy/ai/native/lfm3_attention.h` documents the lifecycle. Additional independent tests were added to `tests/test_suite_native_lfm3_attention_core.c`. `tools/ai/lfm3_sparse_kv_rss_smoke.c` independently measures the Linux process high-water RSS after three live tokens, reset, one reuse, and free.

## Verification

- Ubuntu/WSL GCC `-std=c11 -Wall -Wextra -Werror -fsanitize=address,undefined`: standalone attention suite PASS, **including** both independent seven-step Python-oracle attention vectors (global and SWA), 256/257 ring boundaries, live-slot reset/replay and invalid metadata transactional rejection.
- Ubuntu/WSL normal `-O2 -Werror` sparse-KV RSS smoke PASS: global capacity 32768, configured virtual KV budget **134,479,872 bytes** (about 128.25 MiB). Test used only three tokens, then reset/reuse/free. Observed Linux `getrusage` **peak RSS delta = 0 KiB** on this host in the run; test enforces delta <=16 MiB. This is a **single development-host observation, not a p95 memory benchmark or proof of an OS independent exact saving**.
- Windows MSVC Release `rudy_test` rebuild PASS; test log shows `testNativeLFM3ForwardSuite` PASS for 24 real GGUF layers, 1/2/3-token NumPy GGUF causal/activation/logit parity, ShortConv/KV rollback, and F1 lightweight prefill state. `testNativeLFM3GenerateSuite` log reports PASS for three-token GGUF generation and cache lifecycle. The connector wrapper returned `Exit Code undefined` after the completed logs, so the above evidence is the explicit suite output, not a confirmed return code from that composite invocation.

## Limits and future work

- **No physical cache size reduction for a full context**: F32 KV footprint still about 6.017 GiB at 256K (plus weights and runtime), making 4-vCPU/8-GiB serving NO-GO without further design/proof.
- **No FP16, paged KV, recompute-based context, online softmax, or scheduler integration yet**. Those require explicit APIs, independent numerical comparison, rollback failure injection and full model parity.
- Metadata check is linear in `cached_tokens` and full scrub is still proportional to the number of *live* tokens: optimized for short histories with large preallocated capacities, not for fully populated 256K attention.
- Run actual Instabox 4-vCPU/8-GiB memory+CPU-pressure tests and p50/p95 cold/warm inference. Full 232-suite test matrix and official long-context BF16 vs GGUF quality certification remain pending.
- Scope isolation: **no new worktree, no blanket reset/stash, no commit/push in this step**; do not include concurrent Python-compat source modifications.
