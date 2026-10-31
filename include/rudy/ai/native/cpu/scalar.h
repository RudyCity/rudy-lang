#ifndef RUDY_AI_NATIVE_CPU_SCALAR_H
#define RUDY_AI_NATIVE_CPU_SCALAR_H

#include "rudy/ai/native/model.h"
#include "rudy/ai/native/tensor.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ========================================================================
 * 1. Half-Precision (FP16) & Brain-Float (BF16) Conversion Kernels
 * ======================================================================== */

/* IEEE 754 half-precision (16-bit) to single-precision (32-bit float) */
float rudy_native_fp16_to_f32(uint16_t h);

/* IEEE 754 single-precision (32-bit float) to half-precision (16-bit) with round-to-nearest-even */
uint16_t rudy_native_f32_to_fp16(float f);

/* Google Brain bfloat16 (16-bit) to single-precision (32-bit float) */
float rudy_native_bf16_to_f32(uint16_t b);

/* IEEE 754 single-precision (32-bit float) to bfloat16 with round-to-nearest-even */
uint16_t rudy_native_f32_to_bf16(float f);

/* Vectorized / bulk conversion functions with bounds and safety checks */
bool rudy_native_scalar_convert_f16_to_f32(const uint16_t* src, float* dst, uint64_t count);
bool rudy_native_scalar_convert_f32_to_f16(const float* src, uint16_t* dst, uint64_t count);
bool rudy_native_scalar_convert_bf16_to_f32(const uint16_t* src, float* dst, uint64_t count);
bool rudy_native_scalar_convert_f32_to_bf16(const float* src, uint16_t* dst, uint64_t count);

/* ========================================================================
 * 2. Standard Float32 Matrix-Vector Multiplication (MatVec)
 * ======================================================================== */

/* Computes y = W * x + (bias ? bias : 0), where W is (m_rows x k_cols), x is (k_cols), y is (m_rows) */
bool rudy_native_scalar_matvec_f32(const float* weight,
                                   const float* input,
                                   const float* bias,
                                   float* output,
                                   uint64_t m_rows,
                                   uint64_t k_cols);

/* ========================================================================
 * 3. BitNet b1.58 I2_S Quantization, Dequantization & MatVec Kernels
 * ======================================================================== */

/* Trust-boundary APIs: exact byte/element capacities are mandatory for model
 * buffers originating from a GGUF file or other untrusted source. Legacy
 * unsized APIs below require prior validation by the caller. */
bool rudy_native_scalar_i2_s_get_scale_checked(const void* tensor_data,
                                                size_t tensor_bytes,
                                                uint64_t m_rows,
                                                uint64_t k_cols,
                                                float* out_scale);
bool rudy_native_scalar_dequantize_row_i2_s_checked(const void* src_packed,
                                                     size_t src_bytes,
                                                     float* dst,
                                                     size_t dst_capacity,
                                                     uint64_t elements,
                                                     float scale);
bool rudy_native_scalar_row_dot_i2_s_checked(const void* row_packed,
                                              size_t src_bytes,
                                              const float* hidden,
                                              size_t hidden_capacity,
                                              uint64_t elements,
                                              float scale,
                                              float* out_score);
bool rudy_native_scalar_matvec_i2_s_checked(const void* tensor_data,
                                             size_t tensor_bytes,
                                             const float* input,
                                             size_t input_capacity,
                                             float* output,
                                             size_t output_capacity,
                                             uint64_t m_rows,
                                             uint64_t k_cols);

/* Extracts the 32-bit float scale from the 32-byte tail block of an I2_S tensor */
float rudy_native_scalar_i2_s_get_scale(const void* tensor_data, uint64_t total_elements);

/* Dequantizes a row of I2_S 2-bit packed ternary weights into caller-supplied F32 buffer */
bool rudy_native_scalar_dequantize_row_i2_s(const void* src_packed,
                                            float* dst,
                                            uint64_t elements,
                                            float scale);

/* Dequantizes a 2D I2_S tensor (m_rows x k_cols) into caller-supplied F32 buffer */
bool rudy_native_scalar_dequantize_tensor_i2_s(const void* src_tensor,
                                               float* dst,
                                               uint64_t m_rows,
                                               uint64_t k_cols);

/* Computes dot product between a single row of I2_S packed weights and an F32 vector */
bool rudy_native_scalar_row_dot_i2_s(const void* row_packed,
                                     const float* hidden,
                                     uint64_t elements,
                                     float scale,
                                     float* out_score);

/* High-precision F32 reference MatVec on BitNet I2_S packed weights with explicit scale */
bool rudy_native_scalar_matvec_i2_s_scale(const void* weight_i2_s,
                                          const float* input,
                                          const float* bias,
                                          float* output,
                                          uint64_t m_rows,
                                          uint64_t k_cols,
                                          float scale);

/* High-precision F32 reference MatVec on BitNet I2_S packed weights (scalar oracle, scale from tail) */
bool rudy_native_scalar_matvec_i2_s(const void* weight_i2_s,
                                    const float* input,
                                    const float* bias,
                                    float* output,
                                    uint64_t m_rows,
                                    uint64_t k_cols);

/* Quantizes an activation row into BitNet 8-bit signed integers (I8_S) with scale and sum */
bool rudy_native_scalar_quantize_row_i8_s(const float* src,
                                          int8_t* dst,
                                          uint64_t n,
                                          float* out_scale,
                                          int32_t* out_sum);

/* BitNet I2_S ternary weights multiplied by I8_S quantized activations with explicit scale */
bool rudy_native_scalar_matvec_i2_s_i8_s_scale(const void* weight_i2_s,
                                               const float* input_f32,
                                               const float* bias,
                                               float* output,
                                               uint64_t m_rows,
                                               uint64_t k_cols,
                                               float scale);

/* BitNet I2_S ternary weights multiplied by I8_S quantized activations (scale from tail) */
bool rudy_native_scalar_matvec_i2_s_i8_s(const void* weight_i2_s,
                                         const float* input_f32,
                                         const float* bias,
                                         float* output,
                                         uint64_t m_rows,
                                         uint64_t k_cols);

/* ========================================================================
 * 4. Root Mean Square Normalization (RMSNorm)
 * ======================================================================== */

/* Computes out = (input / sqrt(mean(input^2) + eps)) * (weight ? weight : 1.0) */
bool rudy_native_scalar_rmsnorm(const float* input,
                                const float* weight,
                                float* output,
                                uint64_t dim,
                                float eps);

/* ========================================================================
 * 5. Rotary Position Embedding (RoPE)
 * ======================================================================== */

/* Applies Rotary Position Embedding to Query (q) and Key (k) vectors at position 'pos' */
bool rudy_native_scalar_rope(float* q,
                             float* k,
                             uint64_t pos,
                             uint64_t n_heads,
                             uint64_t n_kv_heads,
                             uint64_t head_dim,
                             float theta);

/* ========================================================================
 * 6. Numerically Stable Softmax
 * ======================================================================== */

/* Applies in-place safe softmax: x_i = exp(x_i - max(x)) / sum(exp(x_j - max(x))) */
bool rudy_native_scalar_softmax(float* x, uint64_t n);

/* ========================================================================
 * 7. Grouped-Query Attention (GQA) with Causal Masking
 * ======================================================================== */

/* Computes GQA causal attention for a single query token position against KV cache */
bool rudy_native_scalar_gqa_causal_attention(const float* q,
                                             const float* k_cache,
                                             const float* v_cache,
                                             float* output,
                                             uint64_t n_heads,
                                             uint64_t n_kv_heads,
                                             uint64_t head_dim,
                                             uint64_t seq_len,
                                             uint64_t cur_pos);

/* Bounded score workspace GQA causal attention (zero heap allocation during forward) */
bool rudy_native_scalar_gqa_causal_attention_scratch(const float* q,
                                                     const float* k_cache,
                                                     const float* v_cache,
                                                     float* output,
                                                     uint64_t n_heads,
                                                     uint64_t n_kv_heads,
                                                     uint64_t head_dim,
                                                     uint64_t seq_len,
                                                     uint64_t cur_pos,
                                                     float* score_scratch,
                                                     size_t score_scratch_capacity);

/* ========================================================================
 * 8. Residual Addition
 * ======================================================================== */

/* Computes out_i = a_i + alpha * b_i (supports in-place where out == a or out == b) */
bool rudy_native_scalar_residual_add(const float* a,
                                     const float* b,
                                     float* out,
                                     uint64_t count,
                                     float alpha);

/* ========================================================================
 * 9. ReLU-square Activation (Squared ReLU)
 * ======================================================================== */

/* Computes out_i = max(0, in_i)^2 (supports in-place where out == in) */
bool rudy_native_scalar_relu2(const float* in, float* out, uint64_t count);

/* Fused BitNet FFN gate: out_i = max(0, gate_i)^2 * up_i */
bool rudy_native_scalar_ffn_relu2_gate(const float* gate,
                                       const float* up,
                                       float* out,
                                       uint64_t count);

/* ========================================================================
 * 10. Tied LM Head & Logit Generation
 * ======================================================================== */

/* Computes logits for full vocabulary (or subset) against tied token embedding matrix */
bool rudy_native_scalar_tied_lm_head_logits(const RudyNativeModelBinding* binding,
                                            const float* hidden_state,
                                            float* out_logits,
                                            uint64_t vocab_size);

/* Deterministic greedy argmax selection over logits */
int32_t rudy_native_scalar_argmax(const float* logits, uint64_t count);

#ifdef __cplusplus
}
#endif

#endif /* RUDY_AI_NATIVE_CPU_SCALAR_H */
