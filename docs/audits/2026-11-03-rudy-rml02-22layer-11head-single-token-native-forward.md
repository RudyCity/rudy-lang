# RML-02 — Native Rudy one-token full-depth mmBERT forward and eleven heads

**Date:** 2026-11-03 (Asia/Jakarta). **Project:** `G:\project\rudy-lang`, existing `master`.  
**Status:** **Technical PARTIAL PASS: 22/22 layers + 11/11 original Q15 heads for ONE TOKEN ONLY.** Multi-token attention, actual RoPE/mask, full native training, GPU and human-gold validation remain **NOT COMPLETE / NO-GO**.

## What was actually executed

- Offline read-only oracle `tools/ai/rml02_one_token_22layer_oracle.py` loads the immutable original Q15 v5 mmBERT-small **22-layer pretrained checkpoint**. The model hash is pinned to `cff7069f6308a4de749347e20d29f6f570d90387753bd69853269662b4295fb6`.
- A genuine input token ID **64573**, attention mask `[1]` is forwarded through the official PyTorch encoder only to collect independent layer-hidden ground-truth tensors. This is technical numerical reference data, not a Q15 classification benchmark and never used as human gold.
- Oracle outputs **178** F32 tensors, including embeddings output, 22 layer outputs, all layer weights needed for this subcase and the final norm; local SHA256 `79f8d9852105ed2579882429c3784d2b9c49d0e7d0850287ed8352658f4f47ed`.
- `tools/ai/rml02_one_token_native_22layers.rdy` runs with actual `build/Release/rudy.exe` native C11 tensor operators; it does not call Python/Transformers at inference time. It loads a frozen F32 subset of original layer weights using native `safetensors.load`. For all 22 layers it executes:
  - real LayerNorm and, for layer 0, the original initial Identity attention norm;
  - value-projection plus Wo (correct for **single token** because the softmax has only one permitted key, with attention weight exactly 1);
  - attention residual addition;
  - second LayerNorm, gated two-way `Wi`, GELU activation, `act(input) * gate`, output Wo and residual;
  - original final encoder LayerNorm.
- `tools/ai/rml02_eleven_head_oracle.py` extracts the original Q15 11 head weight and bias tensors, with SHA256 `721db3a89a9cdf0974cf065b2a9b258ea2430bc7648bd3b3d57189d775744906` for the local head fixture.
- `tools/ai/rml02_generate_11head_native.py` composes a Rudy-native verification script `tools/ai/rml02_one_token_22layers_11heads.rdy` that applies the **same 11 original classifier heads** after the native encoder output.
- **Neither encoder nor heads were trained or changed** for this test. Python is not used for math during Rudy execution; it generates frozen reference weights and tests the result only.

## Verified results

Ran `build/Release/rudy.exe tools/ai/rml02_one_token_22layers_11heads.rdy`, exit code **0**, with per-layer and per-head numeric assertions:

| Measurement | Actual result |
|---|---:|
| Encoder layers compared to reference | **22/22** |
| Max layer hidden MSE | **1.3027955218284e-05** (layer 21) |
| Final encoder LayerNorm hidden MSE | **4.1656228706613e-06** |
| Classifier heads compared | **11/11** |
| Max 11-head MSE | **6.6867371471879e-06** |
| Frozen base checkpoint modified | **No** |
| Runtime actually used | **Native Rudy C11** |
| Multi-token attention proven | **No** |

Why the small nonzero error? GPU/PyTorch FP32 vs Rudy host tensor math and potentially different GELU approximations; exact operator-by-operator attribution has not yet been measured. The current single-token acceptance check is MSE below 2e-5 per encoder layer and below 1e-5 per head, not a claim of bitwise identity.

`python -m unittest tools.ai.test_rml02_one_token_native -v`: **3 tests passed**, exit code 0. Tests validate original model and frozen fixture SHA256, complete 22-layer/11-head output counts and numerical thresholds, and prevent mislabeling the one-token case as full attention coverage.

## What is NOT yet done, and how to finish

Real ModernBERT has a fused `Wqkv`, RoPE and **local/global attention**. This native subcase deliberately simplifies attention to its mathematically exact single-token identity `softmax([score]) V = V`. Therefore:
- **No** Q/K logit score generation, no multi-token softmax, no sliding window / global mask and no rotary position mixing were executed by this native script.
- **No** backpropagation from any task head through all 22 layers to last-four-layer LoRA was performed; native LoRA training proof still applies only to isolated projections.
- **No** real Q15 TRAIN dataset, precision/VRAM scaling or full model quality is proven.
- **No** production approval.

Next P0 implementation: add native **multi-token** QKV reshape + attention position RoPE, local-vs-global mask, mixed lengths and padding; lock per-layer intermediate traces first for 2/16/64 tokens, then 128/256; only after exact forward parity extend tape to full gradient and LoRA training.

**End state: PARTIAL-PASS (single-token depth and all heads), NO-GO for complete native mmBERT training.**
