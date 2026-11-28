# Rudy Lang R8-E29 — Original LiquidAI Q6_K vs Independent BF16, Six Verified Chat Scenarios

Date: 2026-11-02 (Asia/Jakarta). Workspace: `<REPO>` on `master`.
**VERDICT: scoped multi-case native Rudy quality PASS, official BF16 43/43 first-party Rudy Q6_K greedy tokens across six exact upstream-Jinja prompts. Production NO-GO.**

## What changed

- `tests/test_suite_native_lfm3_official_trace.c` now supports the already-existing independent official Jinja fixture cases `multiline` and `empty_system` (plus `system_halo` already present), without adding any hardcoded logits or expected output tokens. `multiline` exercises a system instruction, user newline and thinking mode; `empty_system` tests the distinction between a null/empty system prompt. Existing `hi`, `math_id`, and `utf8_system` are unchanged.
- `tools/ai/lfm3_official_bf16_parity.py` now accepts the two additional upstream cases, using real official LiquidAI HF Jinja/tokenizer prompts. The offline BF16 evaluator is **only** a reference; **all model runtime execution is first-party native Rudy GGUF**.
- `tools/ai/lfm3_quality_preset.py` accepts the same case identifiers for explicit future cases. Existing SHA-pinned official BF16 quality policy still refuses new unsupported references until audited/pinned; this independent R8-E29 tool handles them.
- `tools/ai/lfm3_r8e29_extended_quality.py`: independently executes original Q6_K GGUF using fresh native Rudy 24-layer full-model traces for each new case, verifies actual BF16 checkpoint SHA, upstream Jinja oracle **full file SHA** (`b4c4509ef07fdaa1d86a81a24e04fa622b84f8c7dc5a9b8e4ca2da41cbbd42f2`), first-party executable and model SHA, exact canonical prompt tokens, case/thinking/EOS policy, original suite exit 0, success log, and complete eight-token results. Saves an auditable per-case JSON+native log, explicitly records first divergence.
- `tools/ai/lfm3_r8e29_six_case_certify.py`: independently re-opens all six original native trace JSON files, all original first-party suite logs, source manifests, upstream official Jinja tokenizer reference and genuine BF16 model file. It requires the **same exact binary SHA** for all six and rejects missing or altered source evidence. Produces the canonical 43-token scoped certificate.
- `tools/ai/test_lfm3_r8e29_extended_quality.py`: **12/12 unit/negative tests PASS** on real original traces (wrong tokens/prompt, fake BF16 output, wrong quant, thinking flag, early EOS, forged suite PASS, missing reference, mismatched executable or model SHA and truncated old trace). `tools/ai/test_lfm3_r8e29_six_case_certify.py`: **10/10 independent six-case combiner negative/positive tests PASS**, including duplicate/forged provenance rejection. **Combined 22/22 tests PASS**.

## Evidence and exact results

One current Rudy C/Windows MSVC Release executable built in `build/r8e29_quality/Release/rudy_test.exe`: SHA256 `94d7479a8424a822a8f7a9e9131a8c277c2c5c934053e7a26335416eb5f2221e`. Original Q6_K model 1,427,638,304 bytes, SHA256 `54e1bd947c77167823d45bf495f1c3e2d226ca7fb242f83cfa141ee3a6ab55c6`. Independent genuine LiquidAI BF16 original checkpoint 3,457,635,448 bytes, SHA256 `135922caef64e81e52af88ede8b7c3ddaa9d6da220a9737fb3065275dbfb4330`.

| Official upstream Jinja test case | Native Rudy Q6_K vs BF16 | Relevant feature |
|---|---:|---|
| `hi` | **10/10** | English greeting, EOS correctly ends generation |
| `math_id` | **8/8** | Indonesian multiplication (previous Q4 first-token divergence) |
| `utf8_system` | **1/1** | Indonesian system instruction, emoji/UTF-8 |
| `system_halo` | **8/8** | system instruction, thinking prompt |
| `multiline` | **8/8** | newline across user input, thinking, system instruction |
| `empty_system` | **8/8** | empty system prompt, non-thinking |
| **Total** | **43/43** | **six prompts; intentionally small, NOT a production-scale corpus** |

All six results use the SAME native Rudy executable SHA. Original BF16 output was freshly generated for the three new cases in this milestone, and previously generated/pinned BF16 traces were reused for the original three cases after verification. Each new case was run through the full 24-layer native Rudy inference engine with exit code 0 and proper suite PASS summary. No logits, prompts, token IDs, or model weights were rewritten to force agreement.

Primary evidence:

- `docs/audits/2026-11-02-rudy-r8e29-six-case-q6-vs-bf16-certified.json` — canonical `SCOPED_SIX_CASE_BF16_PARITY_PASS`, production gate `NO_GO`, includes SHA of each primary evidence file.
- `docs/audits/2026-11-02-rudy-r8e29-extended-native-vs-bf16.json` — three new native traces; eight greedy tokens per prompt, all match BF16.
- `docs/audits/2026-11-02-rudy-r8e29-official-bf16-system_halo8.json`, `...-multiline8.json`, `...-empty_system8.json` — actual independent BF16 GPU runs.
- `docs/audits/2026-11-02-rudy-r8e29-q6-hi-same-build.json`, `...-math_id-same-build.json`, `...-utf8_system-same-build.json` — original three cases rerun with this same new native executable.
- `build/r8e29_quality/quality-traces/` — original new per-case native trace JSON and suite logs (local build artifacts, not committed).

## Targeted native regression

- Native CMake/MSVC Release build PASS.
- Targeted `testNativeLFM3Suite`, `testNativeLFM3TokenizerSuite`, `testNativeLFM3ShortConvSuite`, `testNativeLFM3ForwardSuite`, `testNativeLFM3SamplingSuite`, `testNativeLFM3GenerateSuite`, `testNativeLFM3ChatSuite`, `testNativeLFM3OfficialTraceSuite`, `testVersionSync`: **9/9 PASS** with exit 0 and full per-suite logs.
- Scoped evidence manifest `docs/audits/2026-11-02-rudy-r8e29-lfm3-tail-9-suites.json`, same first-party executable SHA.
- **R8-E29 full local regression 232/232 PASS on the NEW E29 executable** SHA256 `94d7479a8424a822a8f7a9e9131a8c277c2c5c934053e7a26335416eb5f2221e`. Suites **1–222: 222/222 PASS**, suite **223 BitNet native 30-layer forward + R5: 1/1 PASS (777.49 process CPU seconds, rollback and overflow preserved)**, suites **224–232: 9/9 PASS**. All 232 exact names verified by same-binary SHA, exit code zero, complete per-suite PASS marker and logged full summary; no missing/duplicate suite evidence. Canonical `docs/audits/2026-11-02-rudy-r8e29-full-232-native-regression.json`. All six native Q6/BF16 cases (43/43 generated tokens) also use this exact executable SHA; E28 was a different binary and was not reused.

## Explicit release limitations

1. Six short synthetic prompt cases and 43 generated tokens are a useful targeted regression but **NOT representative multilingual quality**. Add a larger natural corpus, more task types, long-context teacher-forced comparisons and post-divergence analysis.
2. Genuine 256K context full sequence, paged FP16 streaming quality, memory/CPU throttling, and 4 vCPU / 8 GiB Instabox live benchmark remain open. Do not claim local Windows/GPU host performance proves Instabox behavior.
3. Current test builds may contain uncommitted concurrent Python compatibility code. Clean pinned-source CI 232/232 rerun is a separate gate.
4. LFM Open License v1.0 commercial restrictions require independent compliance review.
5. No new worktree, no unrelated process/service killed, no package manager model runtime, no commit or push was performed in R8-E29.

Overall release: **NO-GO**, even though **targeted native Q6/BF16 quality certificate = PASS**.

## Concurrent repository revision boundary

After the E29 executable was built and tested, HEAD in the shared `master` workspace advanced from `898c662` to **`5209b1d`** (`feat(native-bitnet): bound parallel inference and Linux cgroup admission E24-E29`) from concurrent work. **This new commit was NOT part of the already-built E29 executable**. The 232/232 PASS and six-case BF16 PASS are fully verified for immutable executable SHA `94d7479a...` only; they do **not** certify the subsequently changed HEAD's BitNet runtime code. A fresh rebuild and regression of the new HEAD is required before claiming source-head GO. No concurrent changes were reverted or staged by this E29 task.
