# Rudy Lang R8-D2A — Native GQA, RoPE, and Bounded SWA Core Verification

Date: 2026-11-02 (Asia/Jakarta)
Workspace: `G:\project\rudy-lang`, branch `master`, in-place; **no new worktree, reset, stash, clean or push**.

## Decision

**R8-D2A operator-core PASS, LFM3 complete-attention-layer / production readiness remains NO-GO.** A first-party C11 experimental core was written directly via @s89. It does not call llama.cpp or llama.dll and is not wired to the real GGUF QKV/O-projection weights yet.

## Model contract and independent numerical oracle

Official LiquidAI LFM3 architecture describes 16 query heads, 4 key-value heads, head dimension 128, head-wise sigmoid output gating, **global partial RoPE** (rotate only highest-frequency half) and **sliding-window full RoPE** with window 256. See https://www.liquid.ai/blog/lfm3 and https://huggingface.co/LiquidAI/LFM3-1.7B/tree/main .

Python reference code `tools/ai/lfm3_attention_reference.py` independently implements causal query-key dot products, stable softmax, grouped KV-head mapping, RoPE and sigmoid gate in Python, and emits the deterministic `tests/fixtures/lfm3_attention_reference.inc` oracle vectors. **The Python oracle is authored independently of the native C, but is not an upstream LiquidAI PyTorch activation trace.** C/native regression compares 32 output floats for each of seven positions for each attention type (448 comparisons total). The 7-position small fixture uses 4 query heads, 2 KV heads, dimension 8 and a deliberately small SWA window of 4, with 1e6 and 1e4 RoPE theta to exercise gating/mapping/eviction.

## Files and API

- `include/rudy/ai/native/lfm3_attention.h`: independent attention configuration, allocated per-layer/per-sequence cache, checked state init/reset/free, partial/full RoPE, causal head-wise GQA step.
- `src/ai/native/lfm3_attention.c`: explicit memory-admission limit (including KV + positions), stable causal softmax, per-head sigmoid on the attention output before the unimplemented output projection, checked absolute token positions, SWA ring buffer without overwriting until step success, global bounded cache. Query and key tensors are expected to be **already QK-normalized**, as mandated by the upstream model's QK norm.
- `tests/test_suite_native_lfm3_attention_core.c`: independent numerical oracle tests, negative input/rollover capacity checks and 16-query/4-KV/128-dim real-geometry SWA ring simulation for tokens 0..257; assertions enabled in MSVC Release.
- `tools/ai/lfm3_attention_smoke/CMakeLists.txt`: isolated standalone MSVC native build, intentionally does not alter the shared CMakeLists while concurrent Python 3.15.2 work has uncommitted CMake changes.

## Commands and evidence

1. `python tools/ai/lfm3_attention_reference.py` — exit **0**, generated 7×32 F32 reference output values each for full and sliding attention; command `cmd_1793568095377_4myh9`.
2. `cmake -S tools/ai/lfm3_attention_smoke -B build/lfm3_attention_smoke -G "Visual Studio 17 2022" -A x64 && cmake --build build/lfm3_attention_smoke --config Release` — exit **0**, MSVC 19.44, command `cmd_1793568146603_rtci8`.
3. `./build/lfm3_attention_smoke/Release/rudy_lfm3_attention_test.exe` — exit **0**, command `cmd_1793568161278_2003y`. Verified: 7/7 global oracle steps PASS, 7/7 SWA oracle steps PASS; partial global tail unchanged while sliding rotates all 128 dimensions; invalid gating/positions/out_capacity reject transactionally; SWA at positions 254,255,256,257 with oldest positions 0,0,1,2 and numerical mean oracle match; bad configs, insufficient allocation budget and oversized global KV admission rejected.
4. `ctest --test-dir build/lfm3_attention_smoke -C Release --output-on-failure` — 1/1 PASS, observed output from command `cmd_1793568212660_od7cm`.

## Risk boundaries and future gates

- These are **pre-projection** attention primitives; Q/K/V weights, QK RMS norms, output gate projection, O projection, sandwich residual and real-model layer 2/4 activation parity are **not yet implemented or verified**.
- Default model specifications are available as constants; small dimension/window configurations are test-only. A real LFM3 adapter must enforce **16/4/128** and **SWA=256**, theta per block and 5 SWA / 6 global layer mappings, and bind tensor views from validated model metadata.
- No multi-thread sharing of mutable cache and no authentication or user-supplied input parsing in this module; sequence ownership is required.
- Adversarial NaNs, wrong token order and truncated output capacity are tested. ASAN, allocation fault injection, live global-cache memory pressure and end-to-end reference PyTorch parity are pending.
- Full R8-D2 will require real GGUF projection and attention-layer output parity, R8-D3 feedforward and 24-layer composition, and R8-E 1/32-token greedy generation. Capability remains `RUDY_NATIVE_CAP_TENSOR_BOUND`.
- Unrelated dirty Python 3.15.2 files and preexisting worktree `.kilo/worktrees/spangle-hoverfly` are preserved untouched.
