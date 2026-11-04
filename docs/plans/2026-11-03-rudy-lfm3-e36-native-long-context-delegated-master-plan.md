# Rudy Lang E36 — Native LFM3 long-context model benchmark and production-memory readiness

Date: 2026-11-03
Project: `G:\project\rudy-lang`, branch `master`
Owner: delegated AGY coding agent via SuperAgent CLI Bridge
Status: DELEGATION REQUESTED — evidence pending

## Scope
**Only Rudy Lang first-party native LFM3 inference runtime.** Specifically, validate and improve the correctness/performance of E35 F32 time-major attention at real 512–8192-token context and assess actual process RSS and CPU quota under 4 vCPU / 8 GiB. No Smart Seller, Senopati, generic Python compiler, training pipelines or unrelated model serving.

## Canonical evidence / entry points
- `docs/audits/2026-11-03-rudy-lfm3-e35-f32-time-major-long-kv-rss-audit.md`
- `docs/audits/2026-11-03-rudy-lfm3-e34-direct-q6-128k-sampling-8-32token-audit.md`
- `tools/ai/lfm3_e35_f32_attention_time_major_ab.c`
- `tools/ai/lfm3_e35_256k_kv_rss.c`
- `tools/ai/lfm3_e35_time_major_gguf_abba.py`
- `src/ai/native/lfm3_attention.c`, `src/ai/native/lfm3_forward.c`, `src/ai/native/lfm3_generate.c`
- `tests/test_suite_native_lfm3_official_trace.c`
- Native Q6_K GGUF `/tmp/rudy-e28-model-run/models/LFM3-1.7B-Q6_K.gguf` on WSL if it exists, or `build/lfm3_r8e12_official/LFM3-1.7B-Q6_K.gguf` on Windows. Expected SHA256 `54e1bd947c77167823d45bf495f1c3e2d226ca7fb242f83cfa141ee3a6ab55c6`.
- Existing WSL development build `/tmp/rudy-e28-linux-build/rudy_test` may be reused, but treat as dirty/shared and rebuild before use.

## Mandatory repository safety
1. **Do not create any worktree, branch, stash, reset, clean or force-push.** No broad checkout or git add -A, no commits or pushes. The active tree contains other ongoing Rudy/LoRA/Python work and must remain intact.
2. Snapshot `git status --short`, HEAD and checksums of files you intend to change. Prefer add-only tooling and tests under `tools/ai/`, `docs/audits/`. A narrow native source patch is permitted only if it is demonstrably beneficial and does not overwrite prior E33–E35 or concurrent changes.
3. Avoid modifying AGENTS.md, credentials, unrelated models. No model downloads needed if canonical checkpoint exists. Do not delete model files.
4. Protect measurements: no invented benchmark timings, no claiming 256K actual model proof from allocated virtual KV, no claiming kernel synthetic speedup as real model speedup.

## Tasks and completion criteria

### M1: Inspect current runtime and build a truthful long-prompt oracle harness
Inspect the real chat tokenizer/template and APIs for native multi-token prefill. The previous official suite uses ~12 prompt tokens, so it cannot certify the E35 ≥512 global-KV threshold. Implement a bounded, reproducible first-party *model* harness for real context sizes beginning at 512 tokens, ideally 2048 then 8192 if feasible. Tokens must be produced from an actual tokenizer or a documented tokenized prompt, not inserted directly into an impossible state. No fake cached context. Capture complete input token IDs, generated token IDs, greedy logits, effective KV mode, capacity, full or hashed per-position state evidence and executable/model SHA. Validate prompt length and E35 branch execution, including a deterministic instrumentation or branch counter **under test-only build flag** if necessary.

### M2: Measure full-model performance and numerical equivalence
A/B same binary with `RUDY_LFM3_EXPERIMENTAL_F32_TIME_MAJOR` unset and 1, fixed model, prompt and seeds, measuring end-to-end TTFT, prefill, decode, sampling and total wall. ABBA or equivalent balanced repetition. Compare all token IDs/logits and report exact or quantified tolerance. Start with 512 prompt tokens. Expand to 2048 and 8192 only after an actual run-time budget assessment; if too slow, report PENDING rather than pretend it passed. Existing 8/32 generated-token tests with 12-token prompts do not satisfy M2.

### M3: KV memory / admission and cgroup capacity
Collect /proc VmRSS/VmHWM, mapped GGUF VmSize, cgroup quota/cpuset/memory.current/memory.max where available, alongside Rudy per-session charged FP32 vs opt-in paged FP16. Validate reset/rollback and budget rejection. Distinguish virtual capacity, real committed RAM and charged bytes. If a 4-vCPU/8-GiB cgroup is available, test it; otherwise label that certification BLOCKED and provide reproducible commands. Do not allocate a fully dense 256K global KV on an 8-GiB machine just to claim context support.

### M4: Any narrow Rudy-native improvements
Implement a small, evidence-driven improvement only after profiling demonstrates a real shortcoming in native LFM3. Preserve opt-in flags, no default behavior changes, maintain exact-scoring and rollback. Add deterministic regression for negative/corrupt input. If no safe improvement is measured, keep the code unchanged and deliver a conclusive evidence-backed NO-GO instead of changing code superficially.

### M5: Test and audit
Run strict GCC / MSVC as relevant, ASan+UBSan on targeted first-party primitives, native LFM3 registered suites 224–232 with GGUF fixture, and `git diff --check`. Do not report 232/232 unless actually executed for current final tree. Preserve raw stdout/stderr, return codes, timeouts, complete settings and SHA.
Write **`docs/audits/2026-11-03-rudy-lfm3-e36-native-long-context-delegated-audit.md`**, including completed/blocked gates, actual measured outputs, changed files, external state changes, before/after git diff, and next priorities. Update this plan checkbox/status with truthful results if safe.

## Priorities
P0 do 512 real-GGUF context with correct parity and profile; P1 memory/cgroup; P2 2048/8192 if feasible; P3 end-to-end improvement and cross-platform. Absolutely no unbounded auto-loop consuming hours without progress logs.

## Output contract
- New reproducible tool(s) under `tools/ai/` (or a justified minimal patch elsewhere).
- Audit under `docs/audits/2026-11-03-rudy-lfm3-e36-native-long-context-delegated-audit.md`.
- Clear `PASS | FAIL | PENDING | BLOCKED` per test, actual artifacts and commands.
- No commits or push; communicate actual changes only.
