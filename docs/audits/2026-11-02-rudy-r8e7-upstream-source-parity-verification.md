# Rudy Lang R8-E7 — Upstream LiquidAI Source Parity (Scoped)

Date: 2026-11-02 (Asia/Jakarta)
Workspace: G:/project/rudy-lang, branch master
Gate: **PASS for official upstream Jinja chat/tokenizer ID parity and PyTorch operator-level attention cross-check. NO-GO for official full-model BF16 checkpoint parity or production deployment.**

## 1. Actual upstream LiquidAI chat Jinja + HF tokenizer

The standalone script tools/ai/lfm3_upstream_jinja_chat_oracle.py executes the unmodified cached official LiquidAI/LFM3-1.7B chat_template.jinja using the HuggingFace transformers.utils.chat_template_utils._compile_jinja_template compiler and passes the result to the official cached tokenizers.Tokenizer.from_file(tokenizer.json). This derives expected token IDs without calling Rudy code or hand-writing the template.

Six source-backed prompt cases: Hi, system+Halo! with thinking enabled, Indonesian arithmetic, Indonesian system with emoji, multiline message, empty system. All **6/6** official Jinja-generated token-ID arrays match the native rudy_lfm3_chat_encode_user_prompt **EXACTLY**, with no tolerance. The generated fixture and SHA-pinned source record are:
- tools/ai/lfm3_upstream_jinja_chat_oracle.py
- tests/fixtures/lfm3_upstream_jinja_chat_reference.inc
- docs/audits/2026-11-02-rudy-r8e7-upstream-jinja-chat-oracle.json
- tests/test_suite_native_lfm3_chat.c (added regression vectors)

Prior native injection tests still show malicious-looking literal ChatML special strings in untrusted user content do NOT turn into control-token IDs. Three earlier HF-only prompt vectors also remain exact. This is a bounded one-user/optional-system and thinking subset, not full Jinja tools/history/multimodal certification.

## 2. PyTorch version of official attention equations, original GGUF weights

tools/ai/lfm3_official_math_pytorch_gguf_attention.py independently computes RMSNorm, Q/K normalization, full/partial zero-tail RoPE, causal GQA/softmax, sigmoid per-head output gate, output projection, sandwich post normalization and residual with torch tensors. The operation order is based on the cached official modeling_lfm3.py source. It dequantizes original real GGUF weights independently with gguf.quants; it does NOT import Rudy C inference and does NOT load the official BF16 safetensors checkpoint.

Independent PyTorch vs frozen NumPy real-attention GGUF layer reference results:
- Layer2 global, token0: max abs element delta 4.8428774e-08.
- Layer2 global, token1: max delta 3.7252903e-08.
- Layer4 sliding, token0: max delta 3.5390258e-08.
- Layer4 sliding, token1: max delta 4.0978193e-08.
- **4/4 PASS.** Source: docs/audits/2026-11-02-rudy-r8e7-official-math-pytorch-gguf-attention-oracle.json.

These results triangulate the equations through torch and NumPy but **do not certify full official model PyTorch logits**.

## 3. Direct validation

- Isolated MSVC Release Rudy binary compiled. testNativeLFM3ChatSuite exit code 0, 6/6 upstream Jinja vectors and previous security checks PASS.
- testNativeLFM3TokenizerSuite exit code 0: 18/18 LFM3 tokenizer vectors, 19/19 BitNet tokenizer vectors, malformed GGUF and lifecycle regression PASS.
- PyTorch operator-level script exit code 0, 4/4 matches PASS.
- The previously verified NumPy full 24-layer 3-token and rollback tests remain unchanged; whole 231-suite and full BitNet inference were NOT rerun here.

## 4. Remaining official-model blockers

The official LiquidAI/LFM3-1.7B repository advertises a ~3.46 GB BF16 model.safetensors under the LFM Open License v1.0. Commercial use needs review of the full license terms. The local snapshot has model/config/chat/tokenizer files but zero official safetensors. Its config target is transformers 5.12.1, while installed version in the shared environment is 4.57.1. Optional kernels package is absent. This stage did not perform a massive checkpoint download or shared-environment Python package upgrade, to avoid interference with concurrent Python 3.15.2 development.

Consequently actual weight-loaded upstream Lfm3ForCausalLM, 8/32-token full-sequence official PyTorch ID/logit parity, real Instabox 4-vCPU/8-GiB p95/RSS quota and production deployment approval remain **NO-GO**.

## 5. Next

Arrange a pinned, isolated official-PyTorch BF16 checkpoint parity test with sufficient disk/RAM and license review; run actual full 231-suite and native BitNet inference regressions; benchmark real Instabox under representative prompt lengths and 2+ tenants. Do not promote model capability flags before those gates.

No worktree created, branch unchanged, no push, no reset/stash/clean. All other dirty Python 3.15.2 and AI generation files are untouched.
