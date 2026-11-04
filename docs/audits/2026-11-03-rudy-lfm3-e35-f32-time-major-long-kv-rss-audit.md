# Rudy Lang E35 — Native LFM3 long-history F32 attention time-major and 256K KV physical-memory audit

**Date:** 2026-11-03, Asia/Jakarta.
**Workspace:** `G:\project\rudy-lang`, branch `master`, starting HEAD `05e397a`.
**Scope:** First-party native Rudy LFM3 CPU attention, long-history performance, memory accounting and failure atomicity. No model training, Smart Seller, or other applications. **No commit/push/worktree/reset/stash** performed. Existing concurrent uncommitted changes in `lfm3_attention.c` and other files preserved.

## E35 implementation and guardrails

**Source:** `src/ai/native/lfm3_attention.c`.

Added the **opt-in** setting `RUDY_LFM3_EXPERIMENTAL_F32_TIME_MAJOR=1`. It only affects default **FP32 two-pass attention**; paged-FP16 remains unchanged. For each attention head, the original kernel iterated output dimension `j` outside cached token `t`, re-reading the same time-major KV history for each output dimension. E35 uses a local 128-element F64 accumulator, loops through each cached token once and updates all dimensions. Scores and V elements are multiplied in **the same chronological order for each dimension**. No approximations, no change to GGUF weights, input/output APIs, KV write location, or transactional commit/rollback.

After a first A/B study showed short-prompt variability and one 32-token series 6.4% slower, selection was restricted as follows:
- Global F32: only when the previous KV history has **at least 512 tokens**.
- Sliding-window F32: only when previous KV history has **at least 128 tokens**.
- Less than these thresholds: original F32 kernel, even if the environment variable is set.
- Flag unset/malformed: original kernel.
- Paged FP16: original FP16 path, regardless of flag.

This guards common short chats against performance regressions; it is an experimental heuristic, **not** certified universally optimal. Per-call option read happens once, outside the per-head loop; no shared mutable state is introduced.

## E35 bounded deterministic full-geometry kernel A/B

New `tools/ai/lfm3_e35_f32_attention_time_major_ab.c`: constructs actual LFM3 geometry (16 query heads, 4 KV heads, dimension 128), populates deterministic synthetic KV history, exercises 8 ordered passes (4 each), and **memcmp-compares 2048 F32 outputs byte for byte**. It verifies fail-atomic rejection of a corrupted *late* cached position (neither output nor state changes) and handles SWA ring overwrite.

The final GCC `-O2 -Wall -Wextra -Werror` results after the long-history threshold:

| Sequence / KV history | Old FP32 mean ms | E35 mean ms | Speed ratio | Exact output |
|---|---:|---:|---:|---|
| GLOBAL 128 | 0.703 | 0.695 | 1.01x | PASS; unchanged path below threshold |
| GLOBAL 512 | 3.070 | 1.601 | 1.92x | PASS |
| GLOBAL 2,048 | 19.503 | 10.488 | 1.86x | PASS |
| GLOBAL 8,192 | 217.570 | 66.857 | **3.25x** | PASS |
| SWA 256 | 2.113 | 1.781 | 1.19x | PASS |

These are **synthetic-KV, single-attention-step isolated kernel measurements on shared WSL**, not model-wide tokens/s, not true 8,192-token natural-language prefill, and not a production SLA.

Same attention benchmark rebuilt with `-fsanitize=address,undefined`, leak-check enabled: **PASS** with no reported violations. The independent attention primitive Python-oracle suite passed in both flag-off and flag-on modes, including RoPE policy, ring wrap, reset/reuse, and invalid-cache guards.

## 256K logical KV memory — virtual vs real resident

New Linux-only `tools/ai/lfm3_e35_256k_kv_rss.c` measures `VmRSS` and `VmSize` from `/proc/self/status`, creates one real-geometry global attention state with **262,144-token declared capacity**, appends ONE token, resets, frees, and compares default sparse F32 to paged FP16. The first-token output was exact between modes, because no historical KV was yet read.

Non-sanitized Linux probe:
- **One global attention layer** F32 virtual cache charge: **1,075,838,976 bytes** (~1.002 GiB).
- Initial F32 `calloc` RSS delta measured **0 KiB** on this WSL host: virtual reservation **does not** mean physical RAM consumed, although OS overcommit, cgroup and allocator behavior vary. Full 256K *populated* context would consume substantially more.
- Experimental paged FP16 initial pointer table charge: **8,192 bytes**; after one page of 256 possible token slots is allocated: **534,568 bytes**.
- Reset refunds the paged allocation to table-only charge; both states free without errors. Sparse F32 remains the production default.
- ASan/UBSan version also **PASS**, but ASan reserves exceptionally large virtual address space, so its `VmSize` must **not** be interpreted as real runtime footprint.

**This is one layer, one-token activity, not a 256K-token full-model forward.** Six global attention layers, SWA, ShortConv, GGUF mappings, OS and other runtime allocations require a separate full-session memory budget. The 256K advertised context is not a 256K-quality/performance certification.

## Real 24-layer LFM3-1.7B-Q6_K GGUF

Pinned real Q6_K GGUF SHA256:
`54e1bd947c77167823d45bf495f1c3e2d226ca7fb242f83cfa141ee3a6ab55c6`.

New reproducible `tools/ai/lfm3_e35_time_major_gguf_abba.py`: runs *the same executable* in baseline/time-major/time-major/baseline order, each with the same real Q6_K model, `hi` chat template, 12 input tokens and 8 or 32 generated token IDs, compares complete official JSON trace including logits and checks exit code, test footer and model hash.

- **8-token exploratory A/B before threshold:** complete trace exact in all 4 runs. Baseline median process 10,023.533 ms, time-major 9,839.738 ms, ratio 1.019x (small). Stored in `docs/audits/2026-11-03-rudy-lfm3-e35-q6-8token-abba.json`.
- **32-token exploratory A/B before threshold:** complete trace exact in all 4 runs; process median baseline 20,903.577 ms, time-major 22,341.276 ms, ratio **0.936x** (slower). Stored in `docs/audits/2026-11-03-rudy-lfm3-e35-q6-32token-abba.json`.
- **32-token final guarded-code A/B:** complete trace exact in all 4 runs. Stored in `docs/audits/2026-11-03-rudy-lfm3-e35-q6-32token-final-abba.json`. In this final guarded configuration **the prompt length plus generated history remains below the 512-token global threshold**. Thus both variants execute the legacy global F32 path and **all timing differences are host noise**. Do **not** attribute apparent 1.294x median process ratio to the E35 kernel in this test; no E35 long-history operator was selected.

Real GGUF evidence establishes short-context *correctness*, not E35's full-model long-context throughput. To establish that, the model must be run with a real 512–8192-token contextualized prompt and matching official trace; this is still pending.

## Final cross-platform gates

- Linux native `rudy_test` rebuilt after threshold guard.
- Registered suites 224–232 with the opt-in flag: **9/9 PASS** with actual Q4_K GGUF, no timeout, exit 0, 39.39 seconds. Evidence: `docs/audits/2026-11-03-rudy-lfm3-e35-final-native-tail9.json` and .log.
- Windows MSVC Release `rudy_test` rebuilt **PASS**.
- ASan+UBSan on E35 GQA kernel A/B and 256K RSS probe **PASS**, as well as standard GCC strict builds.
- `git diff --check` needed to be verified for final E35 files.
- **No clean-tree full 232-suite Rudy CI** rerun on E35. All results are scoped; avoid confusing the earlier E30 suite certificate with an E35 one.

## Next Rudy LFM3 improvements / pending release gates

1. Reproduce full-model 512/2048/8192-token context inference and check complete logits/token trace, cancellation and per-layer KV correctness. Synthetic-KV test alone is insufficient.
2. On a controlled 4-vCPU/8-GiB Linux cgroup, measure long-context TTFT, decode p50/p95, throttling, process RSS and active multi-session memory. Test 32K and 256K admission rejection/overcommit with actual model and allocator under memory limits.
3. Compare FFN Q6 direct packed AVX2 and F32 time-major simultaneously at large context; make gating contextual, portable and explicit. Preserve default numerical oracle.
4. Verify release gates on an isolated **clean commit** with Linux + Windows full suite and dynamic sanitizer checks, without mixing concurrent unrelated Rudy/LoRA or Python work.
5. Do not enable E35 as default without the above; no asynchronous work or background testing is implied.

**Disposition:** E35 optional F32 time-major attention long-history kernel correctness and speedup **PASS in scoped synthetic KV benchmark**; 256K one-layer resident-memory accounting PASS; full-model short-context trace PASS; long-context real-GGUF and production 4-vCPU/8-GiB certification **PENDING**.
