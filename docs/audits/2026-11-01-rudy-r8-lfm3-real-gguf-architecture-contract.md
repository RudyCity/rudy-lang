# Rudy Lang R8 — Verified LFM3-1.7B GGUF Binary Architecture Contract (Phase R8-A)

Date: 2026-11-01 (Asia/Jakarta)
Scope: Independent read-only byte inspection of existing Cika model assets after BitNet native R5 regression passed. **No LFM3 native execution is claimed.**
Runtime repo: `G:\project\rudy-lang` (master)
Asset repo: `G:\project\cika`.

## Exact source artifacts (not copied)
Primary: `G:\project\cika\build\lfm3_rudy\LFM3-1.7B-Q4_K_M.gguf`
- Size: **1,099,627,808 bytes**
- SHA-256: `3793E1E6E2266919D6E015287221B41100175A98EDDABA92E111AED3B05C93C4`
- Parsed with local Python `gguf.GGUFReader`: **287 tensors, 48 metadata fields**
- Mixed tensor quantization types: 136 Q4_K (12), 18 Q6_K (14), 133 F32 (0).

Secondary candidate: `G:\project\cika\build\lfm3_rudy\LFM3-1.7B-QAD-Q4_0.gguf`
- Size: **1,049,615,680 bytes**
- SHA-256: `43A7D09A0E9CBA91B63EB7052488B9564569BDDFD65754D2E426465E572A7452`
- Secondary candidate NOT YET validated for detailed topology or output parity.

## Binary-verified architecture
- `general.architecture=lfm3`, `general.name=LFM3 1.7B`; `lfm3.block_count=24`
- `lfm3.context_length=262144`
- `lfm3.embedding_length=2048`, `lfm3.feed_forward_length=7680`
- `lfm3.attention.head_count=16`, head_count_kv metadata per-layer array with 4 heads on attention blocks and 0 on conv blocks
- `lfm3.attention.key_length=128`, `lfm3.attention.value_length=128`, `lfm3.rope.dimension_count=128`
- `lfm3.rope.freq_base=1000000.0`, `lfm3.rope.freq_base_swa=10000.0`
- `lfm3.attention.layer_norm_rms_epsilon≈1e-5`
- **Attention blocks 11:** layer indices `2,4,6,8,10,12,14,16,18,20,22`
- **Sliding-window attention blocks 5:** `4,8,12,16,20`
- **Global attention blocks 6:** `2,6,10,14,18,22`
- **Actual sliding window size: 256 tokens**, from `lfm3.attention.sliding_window`, not assumed 4096
- **Short convolution blocks 13:** `0,1,3,5,7,9,11,13,15,17,19,21,23`
- **Actual convolution cache/kernel width 7**, from `lfm3.shortconv.l_cache=7` and `blk.0.shortconv.conv.weight` GGUF shape `[7,2048]`; earlier R8 readiness speculation of k=3 or 4 is refuted by current model bytes
- Example tensor names: `blk.0.shortconv.conv.weight`, `blk.0.shortconv.in_proj.weight`, `blk.0.shortconv.out_proj.weight`; attention uses `blk.2.attn_q.weight`, `blk.2.attn_k.weight`, `blk.2.attn_v.weight`, `blk.2.attn_gate.weight`, `blk.2.attn_q_norm.weight`, `blk.2.attn_k_norm.weight`.
- Native operator graph must reflect actual binary schema, gated attention and pre/post normalization rather than a hypothetical generic decoder graph. GGUF shape ordering must be handled as stored; no false transpose assumptions.

## Tokenizer contract
- `tokenizer.ggml.model=gpt2`; **`tokenizer.ggml.pre=lfm2`**: requires explicit pretokenizer-profile parity before reuse of existing BitNet/Llama3 BPE regex.
- `bos_token_id=124894`; `eos_token_id=124900`; `padding_token_id=124893`.
- `add_bos_token=false`, `add_eos_token=false`; do not auto-insert BOS/EOS by importing BitNet defaults.
- Full special token/chat-template behavior and exact token ID parity NOT YET CERTIFIED. Compare against official LFM3 reference and existing Cika ChatML test prompts.

## State of runtime
- BitNet first-party native greedy R5 runtime is committed and its independent P0-G6 follow-up regression verified. This **does not mean** native LFM3 operator execution is present.
- The Cika LFM3 experiment previously used `llama.dll` through Rudy. That experiment cannot serve as proof of native LFM3.
- For R8 implementation, use primary GGUF via read-only shared path, do not duplicate/re-quantize a 1GB model under the source repository. No copying from user workspaces without need.

## Implementation gates (one writer, master, no worktree)
1. R8-B: Native GGUF metadata/schema parser and fail-closed LFM3 architecture descriptor with 287-tensor inventory checks, strict width/window/layer mapping, quant-type dispatch for Q4_K, Q6_K, F32. Include corrupt-input/unsupported-type tests.
2. R8-C: LFM2-profile tokenizer parity on Indonesian/English prompts and proper ChatML markers, no invented IDs.
3. R8-D: Scalar Q4_K/Q6_K kernels, gated conv (width 7), 256-token SWA, full attention, gated attention, dual-state cache and SwiGLU according to actual tensor names.
4. R8-E: First-layer and all-24-layer real GGUF oracle parity, 1/32-token greedy generation without llama.dll, measured latency/RAM, checked error paths.
5. Only declare LFM3-native ready after verified actual model forward and generation parity; full production GO requires wider sanitizer/stress/security gates.

## Evidence commands
- Hash: Windows PowerShell `Get-FileHash <file> -Algorithm SHA256`; source command ID `cmd_1793490365049_e2nvi`.
- GGUF parsing: `python -c 'from gguf import GGUFReader; r=GGUFReader("build/lfm3_rudy/LFM3-1.7B-Q4_K_M.gguf"); ...'`; command IDs `cmd_1793490406158_za881`, `cmd_1793490424499_3if6h`, `cmd_1793490442807_p7lxj`, `cmd_1793490466862_18snv`.
- Earlier 2026-10-31 R8 readiness audit incorrectly concluded no local binary was available; the subsequent Cika asset exists and has now been verified. Preserve the historical report, update decisions based on this newer contract.
