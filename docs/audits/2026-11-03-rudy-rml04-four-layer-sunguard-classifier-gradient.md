# Rudy RML-04 — Actual last-four-layer Q15 LoRA gradients from SunGuard verdict logits

**Date:** 2026-11-03, Asia/Jakarta. **Workspace:** `G:\project\rudy-lang`, existing `master`.  
**Status:** **Research partial PASS; supervised full Q15 training and production NO-GO.**

## Summary

Following verified real checkpoint multi-token attention and Q/K gradient parity (commit `8040687`), Rudy **now executes the last four pretrained ModernBERT layers [18,19,20,21] with rank-8 LoRA on each packed Wqkv and Wo**, calculates the final frozen Q15 `sunguard__verdict` logits, and backpropagates a *synthetic numeric logit target* through the entire four-layer attention/FFN graph.

This is genuinely running through the **native Rudy C11 executable**, not a wrapper invoking PyTorch training. The **first 18 frozen layers** are represented by their verified original model output (`trace.layer17`). The original base model was not overwritten, no Q15 human data or previously consumed DEV/TEST was used, and no user/business effects are possible. This is an engineering **gradient path proof**, not new AI classifier quality evidence.

## Implementation

1. `tools/ai/rml04_last_layer_classifier_fixture.py` + `rml04_native_lastlayer_classifier.rdy` first verify a complete layer21 with all six QKV attention heads, RoPE, softmax, residual, two LayerNorms, gated GELU MLP, final encoder norm, pooling and original frozen Q15 SunGuard verdict classifier. Wqkv+Wo LoRA are updated from the classifier output.
2. `tools/ai/rml04_fourlayer_classification_fixture.py` freezes layer17 input and all true model tensors needed for layers18–21, plus the exact selector/scatter matrices for fused QKV attention reconstruction, without training in Python.
3. `tools/ai/rml04_generate_fourlayer_native.py` emits `rml04_native_fourlayer_verdict.rdy`—an **entirely Rudy-executed** four-block differentiable transformer with `nn.LoRALinear`, native LayerNorm, attention `QKᵀ → row softmax → V`, RoPE, residual, gated GELU FFN, and head output. It uses an explicit scatter matrix instead of `torch.cat` to retain a reliable autograd graph. **No full Q15 dataset read or fitted**.
4. The model starts from actual Q15 v5, checkpoint SHA256 `cff7069f6308a4de749347e20d29f6f570d90387753bd69853269662b4295fb6`. Only LoRA A/B for four layers×two projections are trainable; all base weights, 11 heads and Q15-U remain unchanged. Eight adapters: **73,728 parameters**, exported to **16** PEFT-compatible tensors.

## Actual numeric results

| Probe | Result |
|---|---:|
| Single layer21 native Q15 verdict-logit parity MSE | **4.9808705866227e-08** |
| Single layer21 synthetic logit loss | **0.001653683990767 → 0.0016161071371284** |
| Four-layer [18–21] native Q15 verdict-logit parity MSE | **2.5872908671665e-07** |
| Four-layer initial synthetic target MSE | **0.0016389604401039** |
| Four-layer after 5 small native AdamW steps | **0.0013534567862093** |
| Trainable LoRA parameters | **73,728** |
| Modules with nonzero native LoRA B after training | **8/8** |
| Frozen source v5 checksum changed | **No** |
| Distinct native runs with fixed seed 2188 | **Identical adapter hash** |
| Native trained adapter PEFT tensor roundtrip | **16/16 exact** |
| PEFT oracle active target modules | **8/8**, manual forward max diff 0 |

Native last-four adapter is ignored local artifact:
`build/rudy_mmbert_lora/rml04_fourlayer_native_peft.local.safetensors`, SHA256 `c552eed8056e21fa3f25bdd9b2d0149720d56a4fbe22a2cadae3b238da1f3700`.

PEFT verification uses the already-existing `rml03_peft_roundtrip_oracle.py` with the real original Q15 encoder. It reads the exact native weights, exports valid PEFT adapter config and verifies all 16 tensor names/values and all eight active modules. This confirms interoperability only; it **does not** make the synthetic LoRA model a qualified security classifier.

## Tests

`python -m unittest tools.ai.test_rml04_fourlayer_classifier -v`: **5/5 passed**, exit code 0. Tests include native repeat runs/identical checksum, nonzero B for all eight target modules, original weights unchanged, PEFT exact roundtrip, data provenance/no gold, and single-layer comparator.

**Combined regression** against original checkpoint/PEFT + 1/2/8/129 token attention + native Q/K gradient + four-layer classifier:
`python -m unittest tools.ai.test_rml_mmbert_native tools.ai.test_rml02_one_token_native tools.ai.test_rml02_multitoken_native tools.ai.test_rml04_attention_gradient tools.ai.test_rml04_fourlayer_classifier -q` → **24 tests passed, exit code 0**.

No broader 232-suite Rudy clean build or Git-wide regression was run, due to hundreds of pre-existing unrelated dirty files. All execution used the available native `build/Release/rudy.exe`.

## Milestone truth

- **RML-02:** original Q15 encoder 22-layer forward fully tested only at 1/2/8 tokens; masked 8 token parity and 129 token genuine local/global attention module tested. Still no complete 129+ token native 22-layer runtime, general ingestion API or efficient streaming RoPE.
- **RML-03:** all 8 LoRA projections trainable with real original weights; native PEFT export verified.
- **RML-04:** **four last layers / all six heads / SunGuard task-head gradient and AdamW established** from a frozen original layer17 input, but only a tiny synthetic two-token target. Native fused `F.sdpa` still lacks backward; training uses differentiable matmul/softmax.
- **RML-05:** **NOT COMPLETE**: actual licensed Q15 TRAIN-only text/tokenization/batching/labels, asymmetric risk loss, multiple samples, real 11-head training objective, Q15-U full checkpoint conditions, independent dev/test split and model comparison remain outstanding.
- **RML-06:** 16/16 adapter PEFT interop PASS, but new real supervised LoRA checkpoint is not yet available.
- **RML-07:** no GPU training benchmark or 8GB memory proof (the native run used CPU); no mixed precision/activation checkpoint validation.
- **RML-08:** independent human gold absent, no independent model qualification.
- **RML-09:** no clean build or broad cross-feature Rudy release gate.

**Production / full Q15 training release: NO-GO.** The truthful advance is real differentiable four-layer LoRA with original Q15 verdict-head supervision *in the mathematical sense* on synthetic numeric target—not training on genuine labeled customer examples.
