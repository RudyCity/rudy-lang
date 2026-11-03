# Rudy Lang RML-02/RML-04 — Real multi-token mmBERT, sliding-window attention and differentiable LoRA Q/K

**Date:** 2026-11-03 (Asia/Jakarta)  
**Repository:** `G:\project\rudy-lang`, existing `master` worktree.  
**Base implementation:** `05e397a41bef2a8e383f782fd01de0b6a73672c4`.  
**Overall:** **PARTIAL RESEARCH PASS / PRODUCTION NO-GO**. No installed native full 22-layer Q15 training feature or human gold.

## 1. What actually changed

The previous stage had a single-token proof for 22 encoder layers / 11 Q15 heads, and eight isolated LoRA projection optimizer steps. This stage runs **real two-token fused-QKV-derived attention and RoPE in native Rudy across all 22 layers**, then **8-token 1-pad attention** for every layer, plus a **129-token local-vs-global attention comparison** on a real pretrained local layer. Finally, a differentiable manual attention construction verifies the **Q/K gradient through RoPE, softmax, and trainable Q15 LoRA** against PyTorch.

All heavy model weights and numerical fixtures reside under ignored `build/rudy_mmbert_lora/`. Original v5 checkpoint SHA256 `cff7069f6308a4de749347e20d29f6f570d90387753bd69853269662b4295fb6` never overwritten; original Q15-U is also untouched. Python scripts extract *read-only* real pretrained tensors and generate frozen independent reference traces. The forward and actual backward/AdamW math is executed by existing `build/Release/rudy.exe`, not Python.

## 2. Verified two-token 22-layer, 11-head forward

`tools/ai/rml02_two_token_attention_oracle.py` freezes a true 2-token PyTorch encoder reference and original normalized LayerNorm, all **six heads × Q/K/V**, RoPE rotation per position, residual/MLP pretrained weights and 11 classifier heads. The native Rudy program `rml02_native_two_token_22layers.rdy` performs `Q,K,V = h @ W`, applies exact position-specific RoPE via explicit Rudy matrix multiplication, evaluates `F.scaled_dot_product_attention`, concatenates head outputs and executes residual + gated GELU MLP throughout 22 layers.

Verified exit code 0:
- **22/22** hidden states matched, max per-layer MSE **4.6702077735072e-05**.
- Final encoder hidden MSE **1.790926775501e-05**.
- **11/11** original classifier heads matched, maximum head MSE **9.2894568381377e-06**.
- This exercises genuine **bidirectional two-token** Q-K softmax and RoPE, unlike single-token `softmax([s])=1`.

A concrete Rudy compatibility gap was discovered: **`tensor.mean(0)` computes a global scalar mean**, not a column-wise mean (reproduced by `tools/ai/rml02_probe_pooling.rdy` on a 2×2 tensor). The research script uses an explicit `[1,2] @ [2,384]` weighted matrix product for correct masked pooling. We did **not** modify the shared runtime's tensor reducer because it requires a targeted ABI/gradient review and clean rebuild; this bug remains open.

## 3. Verified eight-token padded forward

Same full native graph upgraded with frozen **8-token** input and **last token masked**. Python oracle `rml02_two_token_attention_oracle.py --masked-eight` generates the *same frozen real checkpoint* and exact additive padding mask; `rml02_generate_masked_eight_native.py` creates `rml02_native_eight_token_masked.rdy`. Native Rudy:
- applies additive attention mask on each of **132 head SDPA calls**;
- calculates masked-average pool using exact frozen pooling weights;
- verifies **22/22** layer hidden states and **11/11** logits.
- Max per-layer MSE **0.00017381100016051**; final MSE **7.7629451193125e-05**; worst head MSE **2.8057498207378e-05**. Exit code 0.

**Negative control:** independently removing all padding mask arguments makes the test fail at an encoder parity assertion, proving the mask materially changes output. The original source generator used the generic schema string `two-token` even when `--masked-eight` is enabled; this is a metadata naming limitation, not evidence that the executed fixture contained only 2 tokens. The locked manifest records `sequence_length=8`, the eight token IDs and `padding_tested=true`.

## 4. Verified long-window local versus global at 129 tokens

`rml02_window129_oracle.py` extracts real Q15 **layer-1** inputs and **post-RoPE Q/K** at 129 tokens (129 > local radius 64), plus the exact 4D-masked local/global attention matrices. It verifies its own composed PyTorch local projection against the real loaded ModernBERT layer: max absolute difference **5.96e-07**.

The native `rml02_native_window129_sdpa.rdy` calculates actual attention weights, masks and output projections for all 6 heads. Numerical results:
- Native vs PyTorch **local** attention MSE **9.5172862978103e-15**.
- Native vs PyTorch **global** attention MSE **7.7851786084819e-15**.
- Native local-vs-global MSE **0.0089736528868513** (they are demonstrably different).
- Negative control replacing *local* mask with *global* fails, as expected.

**Scope limit:** PyTorch supplied the *rotated Q/K values* for this long-window operator test. It does not prove native RoPE at 129 tokens, 129-token 22-layer execution, or long-context training. RoPE itself ran in Rudy for **2- and 8-token** full encoder probes.

## 5. Real Q/K LoRA backward through differentiable Rudy attention

`rml04_attention_gradient_oracle.py` extracts real frozen **layer21 Wqkv [1152,384]**, real Q15 previous-layer hidden state, the actual pretrained LayerNorm and RoPE matrices, and V values held fixed for a two-token **head0** test. A *synthetic numeric perturbation* target (not a security label) is used to isolate gradient flow via **Q and K only**.

`rml04_native_qk_attention_gradient.rdy`:
- runs native Rudy `nn.LoRALinear(384,1152,r=8,alpha=16)` with original pretrained Q15 weights;
- uses native differentiable `matmul -> RoPE -> QK^T -> softmax -> V -> MSE` rather than native SDPA, which presently has **no registered autograd backward**;
- computes actual LoRA-B gradients, performs **five native AdamW steps with LR 1e-6**, exports adapter A/B and the first native gradient snapshot as safetensors;
- source weights remain frozen, no original Q15 checkpoint changes.
- Forward oracle MSE **1.5417566626133e-12**.
- Small-step TRAIN-only numerical loss **0.0015106278655971 -> 0.0015100201234982**.

Higher learning rates **1e-4 and 1e-2 overstepped**, with objective worsening. The small-step result is a *technical differentiability proof*, not a demonstrated improvement to Q15 model quality or a tuned recipe.

`rml04_compare_gradient_oracle.py` reconstructs the exact initial LoRA A/B tensors in independent PyTorch float64 autograd, then compares native Rudy first-step gradient for all **1152×8** LoRA B entries:

| Metric | Result |
|---|---:|
| Gradient cosine similarity | **0.9999999999999993** |
| Max absolute gradient difference | **3.8106765919837526e-10** |
| Relative L2 gradient error | **4.1018086325857246e-08** |
| Original checkpoint unchanged | **Yes** |
| Classifier head / full-model supervised training | **Not done** |

Replacing the differentiable Q/K attention path with the existing forward-only native SDPA is a negative control that correctly **fails backward**. Keep this distinction explicit until native SDPA backward is implemented and tested.

## 6. Automated tests

`python -m unittest tools.ai.test_rml02_multitoken_native -v`: **5/5 passed**, including padding-mask and sliding-window negative controls.  
`python -m unittest tools.ai.test_rml04_attention_gradient -v`: **4/4 passed**, including reproducibility and independently recomputed PyTorch gradient parity.  
Combined independently verified regression: **19/19 tests passed**, exit code 0, across the original 10 single-token/PEFT tests plus 5 multi-token/masking tests and 4 native Q/K gradient parity tests. Earlier 10/10 tests were re-run within this completed combined command.

**No full Python 3.15 compatibility suite, LFM3 native inference suite, clean CMake build or GPU training benchmark was run in this stage.** Existing `build/Release/rudy.exe` provides the running native C11 implementation; do not describe this as a clean build of the current dirty worktree. Do not push unless asked.

## 7. Remaining gaps (blockers)

1. **RML-02:** complete native architecture-specific loader and **full 129+/256/8192-token 22-layer** implementation with efficient RoPE, local/global attention and dynamic masks; current tests rely on fixed, pre-extracted F32 tensors and explicit per-head scripts.
2. **RML-04:** native SDPA backward plus full 22-layer gradient graph; the verified native Q/K gradient is currently **only layer21 head0** with frozen V and frozen preceding layers, and is not yet a genuine task-head supervised training loop.
3. **RML-05:** Q15 TRAIN-only dataset loader, sequence batching, supervised 11-head / SunGuard risk-aware loss, freezing eight old heads, parent Q15-U consistency, and full four-layer LoRA training.
4. **RML-06:** already demonstrated 16/16 LoRA PEFT tensor interop for isolated eight projections; full real native supervised adapter still missing.
5. **RML-07:** proper GPU 8-GiB memory and throughput benchmark with full training graph, multiple sequences, activation checkpointing, dynamic resizing and deterministic restart. Native execution here was CPU.
6. **RML-08:** licensed independent human-adjudicated Indonesian/English gold data and one-shot blind evaluation, no consumption of old synthetic tests.
7. **RML-09:** clean-build tests and broad regressions across Rudy Python compatibility, LFM3/BitNet inference; avoid the 359 pre-existing dirty files.

**Release decision: NO-GO.** The new result is verified true multi-token forward and **native LoRA Q/K gradient numerical parity**. It is **not** yet full production Rudy-native mmBERT Q15 training.
