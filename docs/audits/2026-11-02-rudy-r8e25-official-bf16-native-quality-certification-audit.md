# Rudy Lang R8-E25 — Official BF16 independent quality re-run and Q4 native trace triage

Date: 2026-11-02 (Asia/Jakarta)
Canonical workspace: <REPO> / master; last observed HEAD 898c662.
**VERDICT: INDEPENDENT OFFICIAL BF16 REFERENCE RE-RUN PASS, QUALITY GATE NO-GO (Q4 mismatch on Indonesian math; limited corpus).**

## Scope and independence

This audit checks actual upstream LiquidAI/LFM3-1.7B **BF16** checkpoint using independent PyTorch/Transformers only as an **offline evaluator**. Actual production inference remains **native Rudy** using original official Q4_K_M GGUF. The BF16 results were freshly regenerated this turn from the original 286-tensor Lfm3ForCausalLM checkpoint; cached first-party Rudy Q4 native traces were loaded for comparison (they were generated in previous R8-E8/E9 runs, not regenerated from today's binary). A new clean same-build runtime parity claim is NOT made.

The actual BF16 `build/lfm3_r8e8_official/model.safetensors` has **3,457,635,448 bytes**, and its full SHA256 was re-computed this turn and matched the official original LFS SHA256 `135922caef64e81e52af88ede8b7c3ddaa9d6da220a9737fb3065275dbfb4330`. Independent environment used the pinned official `transformers 5.22.1`, PyTorch 2.6 CUDA, original upstream Python model and real original tokenizer/Jinja chat token IDs. No model download or changes to Rudy inference runtime.

## Fresh independent BF16 vs recorded native Rudy Q4 comparison

All cases checked exact **prompt token ID identity** before comparing any generation. Every BF16 model generation had a successful subprocess exit code 0.

| Case | BF16 reference | Recorded native Rudy Q4 | Matching prefix | Verdict |
|---|---|---|---|---|
| English, 'Hi', stop at official EOS | 10 tokens ending `124900` | Original first 10 IDs identical, stored native trace continues to 32 | **10/10** | **SCOPED EOS PREFIX PASS** |
| Indonesian, 'Berapa hasil 12 dikali 7?' | first ID **24359** | Q4 first ID **873** | **0/8** | **DIVERGED at first token** |
| UTF-8/system, 'Apa kabar? 😊' | first ID **41** | first ID **41** | **1/1** | **SAMPLED one-token PASS only** |

Important: Old 32-token Q4 'Hi' traces continue after the EOS token at step 9, while the independent `--stop-on-eos` BF16 reference deliberately stops at step 9. Thus 10/10 to EOS is the valid bounded greedy prefix comparison; output after EOS is not scored as a normal answer. If the serving API is not stopping on EOS, that separate operational behavior must be tested, not hidden.

The Indonesian math Q4 mismatch is **real**, not a prompt/tokenizer mismatch. Q4 quantization may reverse near-tied candidate ranks, but the root cause and actual task quality must be tested against independently validated GGUF math and higher precision Q6/Q8. Prior original Q6_K and Q8_0 first-token tests on real prompt selected ID 24359; they were **not freshly rerun this turn**.

Raw newly generated BF16:
- `docs/audits/2026-11-02-rudy-r8e25-hi-bf16-official-rerun.json`
- `docs/audits/2026-11-02-rudy-r8e25-hi-stop-eos-bf16-rerun.json`
- `docs/audits/2026-11-02-rudy-r8e25-math-id-bf16-official-rerun.json`
- `docs/audits/2026-11-02-rudy-r8e25-utf8-bf16-official-rerun.json`

Original native first-party Rudy traces, already on disk in ignored build path:
- `build/lfm3_r8e8_native_trace32.json`
- `build/lfm3_r8e9_math_native8.json`
- `build/lfm3_r8e9_utf8_native_first.json`

New independently computed matrix:
- `docs/audits/2026-11-02-rudy-r8e25-official-bf16-vs-native-quality-matrix.json`

## New verification code

- `tools/ai/rudy_r8e25_bf16_quality_matrix.py`: fail-closed source verification; SHA256 checks entire official BF16 model file; exact identical prompt IDs, valid step indexes/token ranges and finite logits; checks native first-party engine, sequence count and previously emitted common-prefix comparison, records source file SHA256, and enforces EOS-aware comparison. Does NOT recalculate expected outputs or silently treat Q4 divergence as PASS.
- `tools/ai/test_rudy_r8e25_bf16_quality_matrix.py`: **9/9 unit tests PASS**, including negative controls for swapped prompt token ID, falsified BF16 checkpoint SHA, false common-prefix claim, missing EOS, NaN logit, non-Rudy engine, and incorrect native output count.

Observed result: `EOS_PREFIX_PARITY_PASS 10/10`, `FIRST_TOKEN_DIVERGENCE 0/8`, `SAMPLED_PREFIX_PARITY_PASS 1/1`, **QUALITY_GATE=NO_GO**.

## Remaining R8-E25 / R8-E26 blockers

1. Regenerate all **native Rudy** Q4/Q6/Q8 traces on the **current pinned source + first-party model binary**, with hash, tokenizer and actual model mapping verified, rather than relying on old Q4 records. Test multiple authentic ID/EN chat messages and EOS/length scenarios; append/replay KV/rollback.
2. Run independent official BF16 32/256-step reference with matching *same-prefix* logits and layer residuals; after first divergent generation token, use **teacher-forced prefix** for further logit comparisons rather than falsely aligning divergent contexts.
3. Q4 mathematical first-token difference must be recorded as a quality gap (or explicitly accepted tradeoff with task-focused evaluation). Native GGUF vs independent dequantized NumPy parity can distinguish runtime correctness from quantized-weight accuracy differences.
4. The actual **Instabox 4-vCPU/8-GiB** dashboard terminal was absent from CDP target list this turn. The new strict cgroup/health R8-E24 Q6 probe passed local validation but **WAS NOT executed on Instabox** in this turn. Prior Instabox evidence remains a different source/build and a small pilot sample.
5. Target throughput p50/p95, peak container RAM, service/API impact, fair multi-session serving, and 256K full-context production workload remain uncertified. **Overall production NO-GO** even though local R8-E23 232/232 regression passed.

No new worktree, no broad reset/stash/commit/push, no unrelated Python 3.15.2 edits, and no production service restart.
