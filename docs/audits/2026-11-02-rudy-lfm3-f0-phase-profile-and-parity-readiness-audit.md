# Rudy Lang — F0 Native LFM3 Phase Profile & F1 Readiness Audit

Date: 2026-11-02 (Asia/Jakarta)
Workspace: `G:\project\rudy-lang`, branch `master`.
Verdict: **F0 instrumented and exploratory single-run benchmark PASS. Repeated-p95, official PyTorch multi-token parity, live Instabox 4-vCPU, CUDA/tiered production approval remain NO-GO.**

## Scope and source of truth

Target: verified immutable `LFM3-1.7B-Q4_K_M.gguf`, 1,099,627,808 bytes, SHA-256 `3793e1e6e2266919d6e015287221b41100175a98eddaba92e111aed3b05c93c4`. The 8-token benchmark explicitly recomputed and validated this digest before launching the timed process. This verification warms some OS cache; **neither result represents an independently certified cold file cache**.

Previous source truth: `docs/plans/2026-11-01-rudy-lfm3-r8d-native-forward-operators-plan.md` and its R8-E4A/B/C and R8-E5 audits. R8-E5 two-token native/NumPy real GGUF parity was already established *before* F0. The concurrent R8-E6 three-token code and benchmark series were not touched or attributed to F0.

## F0 changes (all opt-in)

1. `src/ai/native/lfm3_generate.c`: `RUDY_LFM3_PROFILE_PHASES=1` activates monotonic timing markers for prompt prefill (all input token forwards), full-vocabulary top1 sampling and post-sample state decode. Flushes a single `[LFM3_PROFILE_V1] section=generation` record on success. No logging when disabled; token/state math is unchanged.
2. `tests/test_suite_native_lfm3_chat.c`: opt-in markers for tokenizer loading, native descriptor bind, session initialization and entire user-chat generation. `section=model_bind` includes descriptor parsing/validation and mmap binding, not only operating-system mmap open time. This **test harness** instrumentation is not the serving API.
3. `tools/ai/lfm3_f0_profile_benchmark.py`: independent process launcher + strict phase parser, fail-closed test exit/code/counted tokens, per-run sampled memory telemetry, CPU affinity option and optional validated SHA-256. Reports unsupported memory fields as null; does not invent memory quotas. Saves raw sample traces and summary to explicit JSON.
4. `tools/ai/test_lfm3_f0_profile_benchmark.py`: marker parser negative tests including duplicate/missing phases and inconsistent timing.
5. Results: `docs/audits/2026-11-02-rudy-lfm3-f0-phase-baseline.json` and `docs/audits/2026-11-02-rudy-lfm3-f0-eight-token-baseline.json`.

## First measurements — Windows development host, 4 native matvec workers

| Measurement | 12 prompt → 1 generated | 12 prompt → 8 generated |
|---|---:|---:|
| Tokenizer load | 76.716 ms | 72.792 ms |
| Native model descriptor bind | 647.829 ms | 608.838 ms |
| Session init | 1.378 ms | 2.838 ms |
| **Prompt prefill** | **8,619.443 ms** | **8,091.503 ms** |
| Greedy sampling (sum) | 292.022 ms | 2,070.825 ms |
| Forward of generated tokens (sum) | 823.661 ms | 6,565.332 ms |
| Chat generation total | 9,735.410 ms | 16,727.941 ms |
| Whole measured process | 10,806.206 ms | 17,843.328 ms |
| Peak sampled Windows RSS | 1,106.008 MiB | 1,106.016 MiB |
| Observed Windows private bytes, if available | 76.031 MiB | 76.020 MiB |

Both runs: **n=1**, exit 0, same GGUF and Windows host; no 4-vCPU affinity was applied. There is an earlier separate direct 1-token smoke (prefill 9,383.795ms, chat 10,527.476ms) which also passed, but it was under a different workstation load. These numbers do **not** prove p95 or relative speedup.

At 1 generated token the prefill dominates chat generation (approx 88.5% of measured phase total). With 8 generated tokens prefill still contributes ~48.4% of chat time, and generation-token forwards contribute ~39.2%. The inference hot spot is **model compute across 12 prompt tokens**, not established to be mmap I/O. Before implementing F2 or F3 tuning, profile faults/CPU per op and compare repeated samples under fixed workload.

Private committed bytes are not total model memory: the OS maps the 1.1-GB GGUF. RSS and private memory are complementary metrics, and neither alone proves a hard memory limit.

## Execution evidence

- An attempt to link `build/Release/rudy_test.exe` failed with `LNK1104` because two other `rudy_test.exe` processes were active. No competing process was terminated.
- A unique build directory `build/lfm3_f0_profile` was configured using Visual Studio 2022/MSVC x64 Release. Connector invocation timed out after linking, but output shows `rudy_test.vcxproj -> .../Release/rudy_test.exe`, and repeated actual executable tests returned 0.
- `RUDY_LFM3_PROFILE_PHASES=1 LFM3_CHAT_E2E_REQUIRED=1 LFM3_CHAT_E2E_TOKENS=1 ./build/lfm3_f0_profile/Release/rudy_test.exe testNativeLFM3ChatSuite`: exit 0, first token ID 35808 and decoded `Hello`.
- `python tools/ai/lfm3_f0_profile_benchmark.py --tokens 1 --samples 1 --workers 4 ...`: exit 0; strict JSON output.
- `python tools/ai/lfm3_f0_profile_benchmark.py --tokens 8 --samples 1 --workers 4 --verify-sha256 ...`: exit 0; model digest verified.
- Isolated Release `testNativeLFM3GenerateSuite`: exit 0. `testNativeLFM3TokenizerSuite`: exit 0 (18 LFM3 vectors and 19 BitNet vectors). `testNativeLFM3ForwardSuite`: exit 0, 24-layer parity for 1/2 plus *concurrently added* three-token GGUF/NumPy case; `testNativeLFM3SamplingSuite`: exit 0, 128k-row top1.
- `git diff --check` on F0 changed native/test files: exit 0.
- Full 231-suite sweep, Windows ASan, Linux CI and native Instabox deployment: **not run in this F0 audit**.

## F1 independent official reference checkpoint status

The local official Hugging Face cache at `C:\Users\USER\.cache\huggingface\hub\models--LiquidAI--LFM3-1.7B\snapshots\ac2586a34f1a1c03329dbdcdefabd8b6478ddaa7` has the modeling/configuration Python source, chat template and `tokenizer.json` (approximately 17 MiB), **but no official checkpoint weight file** was visible in that snapshot. This is sufficient to inspect reference architecture and verify tokenizer ID vectors, not to execute official PyTorch BF16 model forward. Do not claim official PyTorch 8/32-token logits parity until the checkpoint and exact revision are available, tested, and independently compared. Concurrent GGUF+NumPy three-token verification is helpful but is **not** an official-model replacement.


## Exploratory CPU worker sweep — 12-token prefill, 1 output

Same isolated test binary, one run per setting, 8-core/16-thread Windows host, no CPU affinity:

| Workers | Whole process | Prefill | Generated-token forward | Peak sampled RSS |
|---:|---:|---:|---:|---:|
| 1 | 31,951.338 ms | 27,930.473 ms | 2,568.935 ms | 1,105.914 MiB |
| 2 | 18,771.441 ms | 16,083.354 ms | 1,378.123 ms | 1,105.930 MiB |
| 4 | 10,806.206 ms | 8,619.443 ms | 823.661 ms | 1,106.008 MiB |
| 8 | 7,063.837 ms | 5,265.136 ms | 495.633 ms | 1,106.160 MiB |

Single-run direction: higher matvec worker count corresponds to shorter forward time on **this 8-core developer workstation**. Greedy sampling stayed around 281–294 ms regardless of the matvec-worker setting; investigate sampling separately. Sampling uncertainty, shared workload, thermal behavior, cache state and independent process launch prevent a certified scaling claim. **Do not automatically set workers=8 on 4-vCPU Instabox**. Control artifact JSON files: `docs/audits/2026-11-02-rudy-lfm3-f0-{single-worker-control,two-worker-control,phase-baseline,eight-worker-control}.json`. CPU controls were created without rehashing the immutable verified GGUF for each run.

## Follow-on gates

- [ ] F0 repeated 10+ samples and 30 samples when asserting p95; controlled cold/warm cache and 4-vCPU container host measurements.
- [ ] Separate mmap parse/open, metadata validation and first-touch page faults from combined descriptor-load stage.
- [ ] F1 pinned official LiquidAI weights and independent multi-token PyTorch trace (IDs, top-k, per-layer norms, exact prompts and tolerances).
- [ ] Profile projection/FFN/attention/ShortConv QK hot loops and thread create/join before attempting F3 optimization. Previously slower pooled-thread/fused AVX2 trials must not be reintroduced without a passing A/B.
- [ ] Keep existing Python 3.15.2 work, concurrent R8-E6 files, and model weights untouched. No new worktree/branch; no blanket git staging; no push.

**Status:** F0 initial observability DONE; F0 statistical/host certification PENDING; F1 official checkpoint parity PENDING; production NO-GO.
