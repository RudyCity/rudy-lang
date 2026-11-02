# Rudy Lang R8-E9 — ChatML Build Recovery and Multilingual Official BF16 Diagnostics

Date: 2026-11-02 (Asia/Jakarta)
Workspace: G:/project/rudy-lang
Branch: master
Verdict: **PASS scoped build/7 native regression suites and reproducible BF16 comparison instrumentation; multilingual full-ID parity remains INCOMPLETE. Production NO-GO.**

## Build blocker resolution and provenance

The earlier failure was caused by two simultaneous ChatML type definitions for RudyLFM3ChatMessage in lfm3.h and lfm3_chat.h. Upon independent re-inspection, the concurrently developed ChatML work had **already renamed its new type to RudyLFM3ChatTurn**, leaving RudyLFM3ChatMessage as the older, independent basic chat-template type in lfm3.h. This distinction preserves both old and new features, including bounded multi-turn and tool-calling fields; **R8-E9 did not replace, reset, or claim authorship of that concurrent fix**.

Current MSVC Release isolated build output: build/lfm3_r8e8_isolated/Release/rudy_test.exe. Direct rebuild passed. Direct testNativeLFM3ChatSuite passed, covering 6 official upstream Jinja references from R8-E7, 5 added upstream multi-turn/tool prompt references, safe ChatML injection handling and 40-token decode. testNativeLFM3OfficialTraceSuite also passed. All tests here are real executed runs, not inferred from saved logs.

## Official BF16 multi-prompt comparison

Actual official BF16 LiquidAI/LFM3-1.7B, original 3,457,635,448-byte checkpoint (SHA256 135922caef64e81e52af88ede8b7c3ddaa9d6da220a9737fb3065275dbfb4330), loaded as true official Lfm3ForCausalLM from the isolated Transformers 5.22.1/Torch 2.6.0+cu124 environment. Rudy native uses the original 1,099,627,808-byte Q4_K_M GGUF. Both consume identical token arrays derived independently from genuine upstream LiquidAI Jinja and official HF tokenizer.json. Model weights themselves remain outside Git.

| Source prompt | Real input tokens | Official BF16 result | Native GGUF result | Certified scope |
|---|---:|---|---|---|
| user Hi, no system | 12 | first 10 tokens end with 124900 (EOS) | exact same 10 tokens | 10/10 greedy through EOS PASS (R8-E8) |
| Indonesian arithmetic: Berapa hasil 12 dikali 7? | 21 | token0 ID 24359 = Has... / Hasil, best score 17.5 | token0 ID 873 = 12, best score 16.6290359 | 0/8 common prefix; full parity NOT established |
| Indonesian system + emoji: Jawab singkat, gunakan bahasa Indonesia. / Apa kabar? 😊 | 33 | token0 ID 41 | token0 ID 41 | 1/1 exact first token PASS; not full-response certification |

### Same-context ranked logits: math prompt

Both runtimes receive precisely the same 21 prefix token IDs. Independent BF16 and Rudy native Q4_K_M candidate logits:

| Token ID | Official BF16 | Rudy GGUF |
|---|---:|---:|
| 24359 | 17.5000000 | 16.3737049 |
| 873 | 16.5000000 | 16.6290359 |

Official margin (24359 minus 873) = +1.000000; native Q4 margin = -0.255331; shift = -1.255331. **Rank flip confirmed**. This is consistent with the effect of low-bit quantization on the argmax, but **does not prove quantization as the sole cause**; a per-layer BF16/GGUF numerical reconstruction for the longer 21-token prompt is still required to exclude native operator drift. Native text starts '12 dikali 7 adalah 84'; official text starts 'Hasil dari 12 dikali...' in the 8-token trace.

Evidence:
- docs/audits/2026-11-02-rudy-r8e9-math-id-official-bf16-native-gguf.json (original 8-step official run, native source build/lfm3_r8e9_math_native8.json)
- docs/audits/2026-11-02-rudy-r8e9-math-id-firststep-diagnostic.json (independent official BF16 first step/top5)
- docs/audits/2026-11-02-rudy-r8e9-math-id-ranking-diagnostic.json (deterministic offline candidate margin comparison)
- docs/audits/2026-11-02-rudy-r8e9-utf8-system-official-bf16-native-gguf.json and docs/audits/2026-11-02-rudy-r8e9-utf8-system-diagnostic.json
- docs/audits/2026-11-02-rudy-r8e9-hi-eos-diagnostic.json, grounded original 10-token EOS outputs

## Code changes and negative checks

- tests/test_suite_native_lfm3_official_trace.c: opt-in user-case selection hi / math_id / utf8_system / system_halo, max_new=1/8/32, optional same-prefix first-token native logit probes for IDs 873,24359,124900; no changes to production kernel or chat tokenizer, no raw user-supplied uncontrolled prompt schema.
- tools/ai/lfm3_official_bf16_parity.py: fixed Python syntax error in custom-case validation; added top-5/candidate BF16 scores and rank margin summary, requires supplied native comparison trace to exist and verifies literal input token IDs. Prior weights and source unchanged.
- tools/ai/lfm3_r8e9_compare_traces.py: deterministic offline reproducer for recorded official-versus-native traces, verified original BF16 checksum, fail-closed mismatched prompt/case labels, reports exact common prefix and candidate score reversal. Negative test confirms a deliberately mutated prompt ID is rejected before logits comparison.
- All scripts compile with Python py_compile; compare script directly emits three JSON reports from prior genuine model runs.
- No model weights, venv binaries, GGUF, or native trace files in Git.

## Native regression gates (actual direct execution)

Rebuilt MSVC Release isolated executable and ran seven focused native suites, each exit code **0**:
- testNativeLFM3Suite 21.73s
- testNativeLFM3TokenizerSuite 11.61s
- testNativeLFM3ShortConvSuite 1.06s
- testNativeLFM3ForwardSuite 42.71s
- testNativeLFM3SamplingSuite 12.49s
- testNativeLFM3GenerateSuite 6.32s
- testNativeLFM3ChatSuite 0.39s

This is **7 of 7 selected LFM3 suites**. The full Rudy Lang 232-suite battery, native BitNet full model, sanitizer/OOM and real Instabox still remain unverified; a focused PASS is not a full-release GO.

## Next release gates

1. Actual independently reconstructed GGUF numerical oracle for the longer 21-token Indonesian input (not only [0,1,2]) and BF16-vs-Q4 layerwise trace if model math drift is suspected.
2. Full BF16 and GGUF generative EOS comparison for Indonesian system and English/multi-turn/tool conversations; check where ranking diverges.
3. Controlled CPU latency / RSS on real Instabox 4 vCPU/8GiB and full 232-suite regression plus concurrent session isolation.
4. Review LFM Open License v1.0 commercial threshold before SaaS deployment (revenue condition: below USD 10m in section 5 absent alternate licensing).

No new worktree, no push, no reset/stash/clean or modification of other agents' Python 3.15.2 code.
