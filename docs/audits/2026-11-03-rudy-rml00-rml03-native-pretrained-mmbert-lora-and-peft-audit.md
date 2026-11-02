# Rudy Lang RML-00–03 — Real mmBERT Q15 pretrained LoRA native proof and PEFT interoperability

**Date:** 2026-11-03 (Asia/Jakarta). **Workspace:** `G:\project\rudy-lang`, `master`.  
**Plan:** `docs/plans/2026-11-03-rudy-native-mmbert-small-lora-training-master-plan.md`.  
**Scope:** Native Rudy C11 LoRA math, real frozen Q15 projection weights, checkpoint integrity, PEFT checkpoint export. No LFM3 changes, no Q16 or Smart Seller changes, no additional worktree.

## Executive result

**RML-00, RML-01 partial, RML-02 single-token 22-layer+11-head forward partial, and RML-03 projection-level kernel/interoperability achieved. RML-02 multi-token attention, RML-04 whole encoder backward, RML-05 full supervised training, RML-07 GPU scaling, RML-08 independent gold, RML-09 release NOT COMPLETED. Production and full native mmBERT LoRA claims = NO-GO.**

This work demonstrates something stronger than random `nn.LoRALinear` shape tests: 8 distinct Q15 pretrained mmBERT `Wqkv/Wo` matrices from actual frozen v5 checkpoint loaded into Rudy, trained only via Rudy native autograd/AdamW, exported by Rudy into standard safetensors, and loaded exactly into genuine Hugging Face PEFT encoder for numerical verification.

## 1. Model provenance / RML-01 checkpoint contract

`tools/ai/rudy_mmbert_checkpoint_contract.py` examines SafeTensors **header, tensor bounds, shape, dtype, offset overlap, exact file hash and tensor whitelist** (no modifying/re-writing original model).

- Original Q15 v5 `model.safetensors`: SHA256 `cff7069f6308a4de749347e20d29f6f570d90387753bd69853269662b4295fb6`, **156 F32 tensors**, encoder **22 layers × 384 hidden, 6 heads**, vocab 256000, **11 task heads**; all relevant frozen tensor shapes validated.
- Q15-U research adapter SHA256 `b3acc7921665b63cb3e2c1037c37ece4e5ebdbd81731bf16aebcd9b3e404588a`; original parent verified unchanged.
- Exact eight target projections: layers **18–21** × `attn.Wqkv [1152,384]`, `attn.Wo [384,384]`. Rank 8, alpha 16: **73,728 trainable LoRA parameters**. Source checkpoint F32, so BF16 compatibility is NOT certified by this run.
- Local immutable manifest: `build/rudy_mmbert_lora/rml01_model_contract.local.json`.
- **Limitation:** the manifest parser is an offline independent oracle, **not** a full native Rudy model loader. It confirms source integrity and gives an executable input contract.

## 2. Native Rudy real-weights training

`tools/ai/rml02_pretrained_projection_fixture.py` extracts a real Q15 layer-21 Wqkv base weight from pinned source, transposes HF `[out,in]` to Rudy `[in,out]`, and creates a fixed synthetic math loss. `tools/ai/rml02_pretrained_qkv_rudy_smoke.rdy` runs via **`build/Release/rudy.exe`**, not a Python training wrapper.

Single real Wqkv:
- FP32 Rudy-vs-PyTorch forward MSE **8.9621353930753e-16**.
- Synthetic math loss **0.0012495935534453 → 0.0003396102189371** after six native AdamW steps; original frozen weight unmodified.
- No Q15 DEV/TEST, natural data or human labels used.

`tools/ai/rml03_eight_projection_fixture.py` freezes all **eight** original Wqkv/Wo projections, with PyTorch used *only offline to compute expected base projection outputs*. The actual training code is `tools/ai/rml03_real_mmbert_native_8proj.rdy`:
- Real pretrained Q15 base weights loaded via native Rudy `safetensors.load()` into native `nn.LoRALinear`.
- All **8/8** base projections match oracle (MSE below 1e-8 per projection).
- Native Rudy autograd backpropagates into all eight LoRA-B tensors, native AdamW applies **three steps**, base weight remains exactly unchanged.
- With `random.seed(2011)` the synthetic TRAIN-only loss is **0.010115726760724 → 0.00085815931061077**.
- Two independent Rudy interpreter executions produce the **exact same 16-tensor adapter SHA256** `d601fc3cb4032c3867aa81dbf1126ab00324598ab1e003ee6d6fcf35ca17a010` with identical loss metrics.
- These are **linear projection objectives**, NOT genuine 22-layer ModernBERT classification forward or Q15 TRAIN corpus optimization. Do not report generalization/performance/unsafe-ALLOW improvements.

### Correct orientation, no fake PEFT pass

Rudy internally represents LoRALinear:
- base W `[in,out]`, LoRA A `[in,r]`, LoRA B `[r,out]`; `ΔY=(alpha/r)×(X×A×B)`.
- PEFT uses HF W `[out,in]`, A `[r,in]`, B `[out,r]`. The native script **transposes A and B** when exporting, with canonical names `base_model.model.layers.{18..21}.attn.{Wqkv,Wo}.lora_{A,B}.weight`.

`tools/ai/rml03_peft_roundtrip_oracle.py` packages Rudy-generated weights without modifying their bytes, saves PEFT config and calls actual `PeftModel.from_pretrained` on the original **Q15 encoder**:
- **16/16 tensor keys and tensor values exact** after loading PEFT.
- Eight targets active in real PEFT modules, PEFT output agrees with manual `W+2BA` with **maximum absolute delta 0** under this test's FP32 inputs.
- Native adapter SHA equals packaged PEFT adapter SHA `d601fc3cb4032c3867aa81dbf1126ab00324598ab1e003ee6d6fcf35ca17a010`.
- Checkpoint and packaging local ignored: `build/rudy_mmbert_lora/rml03_peft_seed2011_package/`.

## 3. Test evidence

`python -m unittest tools.ai.test_rml_mmbert_native -v`: **7 tests passed**, exit code 0, including:
1. pinned real model/all 156 tensors/11 heads;
2. exact 16 native-trained PEFT tensor shapes and values;
3. corrupt/invalid SafeTensors header rejection;
4. forged checkpoint hash rejection;
5. repeat twice using **real Rudy** binary, identical SHA256 outputs;
6. standard safetensors reader compatibility;
7. original v5 and Q15-U checkpoint unchanged.

**Known limitations:** the tested Rudy executable is an existing `build/Release/rudy.exe` binary, not clean-built from current dirty working tree. The reference oracle code is external Python; this is permitted only as offline verification. Torch and PEFT warnings about configuration lookup do not indicate model weights were downloaded during this test; all model weights loaded from Cika's pinned local files.

## 4. Critical gap to true full native mmBERT training

Inspection of local Hugging Face implementation (`ModernBertEncoderLayer.forward`, `ModernBertAttention.forward`, `ModernBertMLP.forward`) shows each encoder layer requires:

- embedded token features, local/global attention mask and padding semantics;
- pre-norm `attn_norm` (first-layer nuance), fused QKV projection `[hidden,1152]`;
- 6-way multi-head reshape, RoPE position encoding, local-vs-global SDPA attention kernel;
- Wo, residual add;
- separate `mlp_norm`, `Wi [2304,384]` split `input,gate`, GELU `act(input)*gate`, `Wo [384,1152]`, residual;
- output `encoder.final_norm`, masked average pooling and **11 classification heads**;
- full backward through layers 21→18 and all dependencies including the frozen layers 0→17 forward.

**Rudy current proof does not execute this 22-layer computation.** The existing generic `torch.nn.LoRALinear` and RMDL trainer are not equivalent to a ModernBERT encoder. For the next milestone, implement `src/ai/native/mmbert_model.c`, `mmbert_forward.c`, and a **real padded masked attention CPU forward** with per-layer hidden-state oracle. Avoid implementing a superficially similar transformer and claiming exact mmBERT semantics. First test layer 0 + 21 and masked/unmasked contexts, then all 22. Only after full forward parity, extend reverse-mode graph for LoRA and train real Q15 TRAIN-only classification loss.

Potential issue found for future BF16 rollout: the generic `src/ai/nn_extra.c` standard safetensors reader dispatches both `F16` and `BF16` through a function named `rmdlFp16ToFloat`; this suggests an unverified BF16 conversion correctness problem, and it silently zero-fills truncated payloads. The pinned Q15 v5 model here has all **F32**, so this experiment did NOT exercise BF16. Address separately with tiny BF16 golden fixtures and strict reader tests before supporting mixed precision. Do not edit unrelated shared kernel code without isolated regression.

## 5. Milestone truth table

| Plan milestone | What is actually proven | Status |
|---|---|---|
| RML-00 | Existing Rudy autograd/LoRA exposed and native binary exercised | **PASS for projection subset** |
| RML-01 | Model SafeTensors manifest/shape/hash/target validation, offline | **PARTIAL** — native full loader not implemented |
| RML-02 | Real Q15 projections **plus 22/22 layers and 11/11 heads verified for 1 token**; see separate RML02 audit | **PARTIAL** — multi-token RoPE/local/global attention missing |
| RML-03 | All 8 target LoRA forward/backward/AdamW/freeze + 73,728 params, native Rudy | **PASS for isolated projections**, not full model |
| RML-04 | Three native steps on synthetic target projections | **PARTIAL** — no full backward from 11-head loss |
| RML-05 | Full 432 TRAIN corpus and proper SunGuard source-aware loss in Rudy | **NOT STARTED** |
| RML-06 | Exact PEFT adapter export/import and forward of 8 target modules | **PASS for adapter interop**, not complete Rudy model inference |
| RML-07 | BF16/mixed precision, GPU memory and benchmarks against equivalent PEFT | **NOT STARTED** |
| RML-08 | Genuine newly adjudicated human gold and independent qualification | **BLOCKED on real independent data/review** |
| RML-09 | Clean reproducible build, full regression and native-training release gate | **NOT STARTED** |

**NO-GO overall:** do not merge this proof into a default native-mmBERT training feature; keep all new behavior opt-in and all numerical artifacts local, never commit weights or independent gold source content.

## 6. Next direct tasks

1. **RML-02a:** extract frozen layer-0 and layer-21 attention + MLP intermediate PyTorch oracle traces at lengths 1/16/64, implement the exact Rudy native input/padding/normalization and packed-QKV pipeline, then local/global RoPE SDPA; demand per-layer numeric agreement.
2. **RML-02b:** scale to 22 frozen layers and all 11 heads; test 1/16/64/128/256 tokens, batch 1/2, source hashes fixed.
3. **RML-04:** backprop through 22-layer graph with LoRA 18–21 and frozen weights, validate gradient and AdamW against PEFT on identical TRAIN-only data.
4. **RML-05/07:** actual supervised TRAIN and GPU 8 GB benchmark, gradient checkpointing and deterministic resume.
5. **RML-08/09:** independent genuine gold evaluation, CI/sanitizers/clean build and production decision. Do not invent reviewers or results.

No worktree created; existing dirty CMake/LFM3 edits must remain untouched. Commit only source tools/tests/audit.
