# Rudy Lang R8-E10 — 21-Token BF16 vs GGUF Full-Layer Norm Trace and Regression Audit

Date: 2026-11-02 (Asia/Jakarta)
Workspace: G:/project/rudy-lang
Branch: master
Status: **PASS: 24 layer L2 telemetry from true pretrained official BF16 vs first-party GGUF native under identical 21-token prompt.** Root cause is *not conclusively isolated*. Full 232-suite result must be separately verified from build/lfm3_r8e10_full232.exit; no implied production release.

## What was actually implemented

- `tests/test_suite_native_lfm3_official_trace.c`: under explicit diagnostic flag `RUDY_LFM3_OFFICIAL_TRACE_DIAGNOSE=1`, replay exact original prompt token IDs and collect the **last input token's full 24 post-FFN layer output L2 norms**, using existing transactional `rudy_lfm3_forward_token` per-layer numerical instrumentation. Does not modify the first-party inference kernel or production outputs. It continues to record token logits for IDs 873 ("12"), 24359 ("Hasil" prefix) and EOS 124900.
- `tools/ai/lfm3_official_bf16_parity.py`: added opt-in `--layer-trace` with upstream `Lfm3ForCausalLM.model.layers[i].register_forward_hook` to capture the exact last input token's post-layer hidden-state norms for each of the **24 official decoder blocks**. All hooks removed after first model prefill. This executes **real pretrained BF16 weights**, not a simulated NumPy model.
- `tools/ai/lfm3_r8e10_compare_layer_norms.py`: independently checks identical prompt input token IDs, case label, official checkpoint SHA256, exactly 24 finite layer L2 values and writes per-layer absolute and relative differences. It **fails closed** on different prompts, missing layers and non-finite values; these three negative cases were directly exercised and passed.
- `docs/audits/2026-11-02-rudy-r8e10-math-official-layer24.json`: authentic official pretrained GPU prefill trace with source hash 135922caef64e81e52af88ede8b7c3ddaa9d6da220a9737fb3065275dbfb4330 and all 24 layer norms.
- `docs/audits/2026-11-02-rudy-r8e10-math-24-layer-norm-comparison.json`: public-reproducible numerical comparison (small output only; no model weights). Original native trace is in ignored build/lfm3_r8e10_math_native_layer24.json.

## Numeric result (last of identical 21 prompt tokens)

| Layer (zero-indexed) | Native Rudy Q4_K_M L2 | Official BF16 L2 | Relative delta |
|---|---:|---:|---:|
| 0 | 0.837384284 | 0.841201060 | -0.4537% |
| 1 | 0.895822048 | 0.918344989 | -2.4526% |
| 5 | 1.184314370 | 1.224342560 | -3.2694% |
| 11 | 2.387740140 | 2.271572505 | +5.1140% |
| 14 | 3.740101100 | 3.899897438 | -4.0974% |
| 18 | 4.660603520 | 4.893117748 | -4.7519% |
| 21 | 8.572783470 | 8.596774398 | -0.2791% |
| 23 | 12.060787200 | 12.250287296 | -1.5469% |

Maximum absolute relative layer L2 delta **5.11397434%**, at layer11. The difference exists at layer0 and varies in both directions through the network; there is no uniquely identified layer where the norm suddenly becomes nonfinite or explodes. This is consistent with BF16 vs Q4_K_M numerical quantization accumulating and occasionally changing the greedy top-ID selection, but **NOT proof of quantization as the only cause**: L2 scalar telemetry cannot establish per-component vector parity or rule out subtle operator differences.

Same full 21-input-token prompt top two candidates from R8-E9:

- Upstream BF16 score ID 24359 = 17.500000; score ID 873 = 16.500000; margin +1.000000.
- Rudy GGUF score ID 24359 = 16.3737049; score ID 873 = 16.6290359; margin -0.255331.
- The 1.255331 relative margin shift reverses the first generated token. BF16 selects 24359, GGUF selects 873. Separate real prompt `Hi` remains certified 10/10 BF16/GGUF IDs through EOS; the separate 33-input-token Indonesian system/emoji case matches its first token. The three observations are not equivalent to full multilingual certification.

## Runtime and test proof

- Local native MSVC Release isolated compilation succeeded and `testNativeLFM3OfficialTraceSuite` printed 1/1 PASS after reading the real GGUF and producing 24 diagnostic norms. Combined remote command hit connector time threshold after producing PASS logs; do not claim a reliable exit-0 from that invocation.
- Official BF16 model loaded as real `Lfm3ForCausalLM` using isolated Transformers 5.22.1/PyTorch 2.6.0 CUDA on RTX 3070 Ti, executed real full-model 21-token prefill and produced output JSON. Prompt tokens were checked equal before comparison.
- `python -m py_compile` and offline comparison script generated comparison JSON; negative checks rejected mutated prompt IDs, truncated norm arrays, and NaN norms.
- Source GGUF and ~3.46 GB BF16 checkpoint are unmodified, read-only, ignored under build/. There is no new worktree or push.

## What remains open

1. For a causal diagnosis rather than merely correlated norms, capture complete **2048-component per-layer** hidden-state vectors on the same 21-token sequence and compare: true BF16 model, an independent gguf.quants/NumPy Q4_K_M reconstruction of the full sequence, and native Rudy. Distinguish quantization drift from kernel drift before changing output logits or sampling.
2. Re-run the full 232-suite regression and certify the actual process exit code separately, not merely a log excerpt. Build concurrency with Python 3.15.2 can cause non-representative latencies.
3. Validate additional real prompts and EOS, quantization alternatives, full SWA wrap, budgeted KV and 4-vCPU/8-GiB actual Instabox deployments, plus LFM Open License commercial conditions.
4. Do not assume model quality can be made equivalent with token-ranking adjustments alone; never add heuristic per-token bias to force the official BF16 response without evidence.

Worktree and other parallel Python 3.15.2/ChatML edits remain untouched; stage only explicitly scoped R8-E10 audit tools, source and tests.
