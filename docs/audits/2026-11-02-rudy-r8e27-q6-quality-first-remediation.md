# Rudy Lang R8-E27 — Q6_K quality-first remediation, independent BF16 and native queue verification

Date: 2026-11-02 (Asia/Jakarta)
Workspace: `<REPO>`, branch `master`.
Status: **SCOPED QUALITY REMEDIATION PASS** for original LFM3-1.7B 21-token Indonesian math prompt, **full production gate NO-GO**.

## Root cause (do not falsify model output)

The original prompt `Berapa hasil 12 dikali 7?` is encoded as 21 identical official LiquidAI Jinja/HF token IDs. Prior R8-E11 independently demonstrated that native Rudy Q4_K_M agrees with independent dequantized NumPy GGUF math, but Q4 quantized model weights lead to a different top token from genuine official LiquidAI BF16:
- Official pretrained BF16 first greedy token: **24359**.
- Original Q4_K_M first greedy token: **873**.
- Quantized Q4 margin (24359 minus 873) is **-0.255331** versus official BF16 **+1.0**.
That is a **real weight precision/quantization accuracy difference**, not a demonstrated bug in native Rudy matvec/attention. Altering logits to force ID 24359, hard-coding answers, or pretending Q4 equals BF16 would corrupt quality measurement.

## Actual remediation implemented, with original official weights

Added `tools/ai/lfm3_quality_preset.py`, a strict first-party **Rudy native 24-layer** test launcher:
- Selects `--preset quality` (default) -> original official **Q6_K**; `--preset maximum` -> original Q8_0; `--preset compact` -> original Q4_K_M. These are **explicit model choices**, not a silent global change to other Rudy applications.
- Confirms exact official GGUF byte size and SHA256 **before loading**, verifies executable SHA256, generates fresh native Rudy trace with exact prompt token IDs, asserts first-party suite exit 0 and full PASS summary, validates actual trace quantization, and independently compares against previously re-executed official BF16 reference. On divergence returns **QUALITY_DIVERGENCE and process exit code 1**.
- Strict no-use-of-stale-native-output: the output trace file is deleted before an inference subprocess launches. No model weights are modified, no score/logit correction, no Ollama/llama.cpp/vLLM inference.
- Original GGUF model SHA256: Q6_K `54e1bd947c77167823d45bf495f1c3e2d226ca7fb242f83cfa141ee3a6ab55c6`; Q8_0 `8f6b24182258205e9e01e21f1f24a1f208c1e8115578825d202ce39976af20b6`; Q4_K_M `3793e1e6e2266919d6e015287221b41100175a98eddaba92e111aed3b05c93c4`.

Added `tools/ai/lfm3_quality_queue.py`, a production-adjacent first-party Rudy **queue startup wrapper**:
- Uses `quality` -> Q6_K as default, `compact`/ `maximum` explicit; refuses wrong model bytes, SHA256, non-native binary name, nonexistent files, and unsupported token capacity. Local `--verify-only` mode checks without launching inference.
- Starts the existing native `rudy_lfm3_queue` via `os.execve`, preserving stdin/stdout protocol and real native process exit code. The Python code is only a verified **launcher**; **all inference is native Rudy**.
- No HTTP API, new port, service restart, model download or deployment changes. It does not alter existing global Rudy model defaults; actual adoption requires launching with `--preset quality` or configuring model path to the verified Q6 file.

## Independent proof on a fresh current-source Rudy build

Created separate CMake/MSVC Release binary `build/r8e27_quality/Release/rudy_test.exe` without touching existing other-agent binaries or worktrees. SHA256 of that executable for all three comparisons begins `003b9b88ae1b68ff`. All three executions have identical official 21-token prompt IDs and use the same real 24-layer native Rudy forward and full-vocabulary greedy path. Offline genuine LiquidAI BF16 math reference has eight generated token IDs.

| Native GGUF variant | Original model status | BF16 greedy sequence match | Rudy suite exit | Quality verdict |
|---|---|---:|---:|---|
| Q4_K_M (compact) | Official SHA verified | **0/1**, first Rudy 873 vs BF16 24359 | 0 | **QUALITY_DIVERGENCE**, launch test correctly exits **1** |
| **Q6_K (quality)** | Official SHA verified | **8/8**, first Rudy 24359 | 0 | **SCOPED_BF16_PARITY_PASS** |
| Q8_0 (maximum) | Official SHA verified | **8/8**, first Rudy 24359 | 0 | **SCOPED_BF16_PARITY_PASS** |

Evidence:
- `docs/audits/2026-11-02-rudy-r8e27-compact-q4-negative-quality.json`
- `docs/audits/2026-11-02-rudy-r8e27-quality-q6-current-bf16-parity.json`
- `docs/audits/2026-11-02-rudy-r8e27-maximum-q8-current-bf16-parity.json`
Each manifest records the native binary SHA, model SHA, runner exit, actual native trace, and checked BF16 source file; sibling `.native.json` and `.rudy.log` hold full evidence.
Fresh BF16 reference (previous stage): `docs/audits/2026-11-02-rudy-r8e25-math-id-bf16-official-rerun.json`, official pretrained model SHA `135922caef64e81e52af88ede8b7c3ddaa9d6da220a9737fb3065275dbfb4330`.

**Do not claim that Q8 is universally faster**: elapsed Q6 53.36 s and Q8 13.625 s are only one uncontrolled host run each with shared CPU and disk cache. Q6 GGUF is 1,427,638,304 bytes versus Q8 1,846,238,496 bytes, saving about 399 MiB on disk. Runtime RSS per session and target-host throughput require independent measurement.

## Live first-party Linux/WSL native queue

Direct execution, real original Q6_K GGUF:
`python3 tools/ai/lfm3_quality_queue.py --preset quality --exe build/lfm3_persistent_queue/rudy_lfm3_queue --workers 2 --max-new-tokens 1`, with stdin containing a single synthetic tenant's `Berapa hasil 12 dikali 7?`, followed by `FLUSH` and `QUIT`.

Actual output:
- `READY model_load_seconds=5.938 cache_budget_bytes=12302396 worker_env=2`
- `RESULT ordinal=0 tenant=tenant_a input_tokens=21 output_tokens=1 first_id=24359 seconds=68.808`
- `BATCH_OK jobs=1 model_reloads=0`
- `PEAK_RSS_MiB 1411.75`
- `EXIT_OK served=1 model_loads=1`

Raw logs: `build/r8e27_quality_queue.out` and `build/r8e27_quality_queue.stderr` (ignored build path).
**This was Linux/WSL, NOT the Instabox 4-vCPU/8-GiB container**. Only one tenant/request was tested with the queue wrapper, not multi-tenant fairness or serving performance certification.

## Guardrails and regression

- `tools/ai/test_lfm3_quality_preset.py`: **11/11 PASS**, including real Q6 8/8 and real original Q4 first-token mismatch (fail-closed), incorrect quant spoof, wrong engine, prompt mismatch, forged BF16 SHA, wrong token count, post-EOS token, corrupt file bytes.
- `tools/ai/test_lfm3_quality_queue.py`: **6/6 PASS**, strict native binary name, argument construction, unsupported token counts and preset mapping.
- New MSVC Release `testNativeLFM3ChatSuite`: **PASS**, exact upstream HF/Jinja tokenization, input boundaries and tool parser.
- New MSVC Release `testNativeLFM3GenerateSuite`: **PASS**, real GGUF, cancellation, cache rollback and native streaming behavior.
- Q4 global model selection and FP32 KV default **remain unchanged** for existing users; quality-first explicit preset is available for pilot workflows.
- R8-E23 previously passed **232/232** from another pinned Rudy executable; **full 232-suite matrix was not rerun on this new E27 executable**.

## Remaining release gates

1. Expand independent multi-prompt ID/EN text/knowledge/math/instructions, EOS and tool-call comparison to 32/256+ steps, use teacher-forced BF16 contexts after a model's first autoregressive divergence. One prompt/8 tokens is not representative task quality.
2. Run current Q6 quality preset in **real Instabox** with strict cgroup 4 vCPU / 8 GiB readback and 30+ controlled repetitions, container peak RSS, CPU throttling, OOM and per-tenant concurrent fairness. Instabox authenticated terminal was not available to this session.
3. Freeze source and build for reproducible release, run 232/232 full suite from one E27 binary and independent audit; do not conflate R8-E23 older cleanly hashed binary with E27's limited targeted regression.
4. LFM Open License v1.0 commercial restrictions must be checked before commercial deployment.
5. No source reformatting of unrelated dirty Python compatibility work, no new Git worktree, no blanket reset/stash and **no commit or push**.

Overall production verdict: **NO-GO**; narrow quality bug report is **REMEDIATED by selecting Q6_K, without falsifying Q4 output**.
