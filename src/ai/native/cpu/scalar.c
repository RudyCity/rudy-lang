#include "rudy/ai/native/cpu/scalar.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ========================================================================
 * 1. Half-Precision (FP16) & Brain-Float (BF16) Conversion Kernels
 * ======================================================================== */

float rudy_native_fp16_to_f32(uint16_t h) {
    uint32_t sign = (h >> 15) & 0x0001;
    uint32_t exp  = (h >> 10) & 0x001f;
    uint32_t mant = h & 0x03ff;

    if (exp == 0) {
        if (mant == 0) {
            uint32_t res = sign << 31;
            float f;
            memcpy(&f, &res, 4);
            return f;
        }
        while (!(mant & 0x0400)) {
            mant <<= 1;
            exp--;
        }
        exp++;
        mant &= ~0x0400;
    } else if (exp == 31) {
        uint32_t res = (sign << 31) | 0x7f800000 | (mant << 13);
        float f;
        memcpy(&f, &res, 4);
        return f;
    }
    exp = exp + (127 - 15);
    mant = mant << 13;
    uint32_t res = (sign << 31) | (exp << 23) | mant;
    float f;
    memcpy(&f, &res, 4);
    return f;
}

uint16_t rudy_native_f32_to_fp16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000;
    int32_t exp = (int32_t)((u >> 23) & 0xff) - 127 + 15;
    uint32_t mant = u & 0x007fffff;

    if (exp <= 0) {
        if (exp < -10) {
            return (uint16_t)sign; // Underflow to +/- 0.0
        }
        mant = (mant | 0x00800000) >> (1 - exp);
        // Round to nearest even
        mant = (mant + 0x00000fff + ((mant >> 13) & 1)) >> 13;
        return (uint16_t)(sign | mant);
    } else if (exp >= 31) {
        if (((u >> 23) & 0xff) == 255 && mant != 0) {
            // NaN
            return (uint16_t)(sign | 0x7e00 | (mant >> 13));
        }
        return (uint16_t)(sign | 0x7c00); // +/- Inf
    }
    mant = (mant + 0x00000fff + ((mant >> 13) & 1)) >> 13;
    if (mant & 0x0400) {
        exp++;
        mant &= 0x03ff;
        if (exp >= 31) return (uint16_t)(sign | 0x7c00);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
}

float rudy_native_bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

uint16_t rudy_native_f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    // Preserve NaN
    if ((u & 0x7fffffff) > 0x7f800000) {
        return (uint16_t)((u >> 16) | 0x0040); // Quiet NaN
    }
    // Round to nearest even
    uint32_t lsb = (u >> 16) & 1;
    uint32_t rounding_bias = 0x7fff + lsb;
    u += rounding_bias;
    return (uint16_t)(u >> 16);
}

bool rudy_native_scalar_convert_f16_to_f32(const uint16_t* src, float* dst, uint64_t count) {
    if (!src || !dst || count == 0) return false;
    for (uint64_t i = 0; i < count; ++i) {
        dst[i] = rudy_native_fp16_to_f32(src[i]);
    }
    return true;
}

bool rudy_native_scalar_convert_f32_to_f16(const float* src, uint16_t* dst, uint64_t count) {
    if (!src || !dst || count == 0) return false;
    for (uint64_t i = 0; i < count; ++i) {
        dst[i] = rudy_native_f32_to_fp16(src[i]);
    }
    return true;
}

bool rudy_native_scalar_convert_bf16_to_f32(const uint16_t* src, float* dst, uint64_t count) {
    if (!src || !dst || count == 0) return false;
    for (uint64_t i = 0; i < count; ++i) {
        dst[i] = rudy_native_bf16_to_f32(src[i]);
    }
    return true;
}

bool rudy_native_scalar_convert_f32_to_bf16(const float* src, uint16_t* dst, uint64_t count) {
    if (!src || !dst || count == 0) return false;
    for (uint64_t i = 0; i < count; ++i) {
        dst[i] = rudy_native_f32_to_bf16(src[i]);
    }
    return true;
}

/* ========================================================================
 * 2. Standard Float32 Matrix-Vector Multiplication (MatVec)
 * ======================================================================== */

bool rudy_native_scalar_matvec_f32(const float* weight,
                                   const float* input,
                                   const float* bias,
                                   float* output,
                                   uint64_t m_rows,
                                   uint64_t k_cols) {
    if (!weight || !input || !output || m_rows == 0 || k_cols == 0) {
        return false;
    }

    for (uint64_t r = 0; r < m_rows; ++r) {
        double sum = bias ? (double)bias[r] : 0.0;
        const float* w_row = weight + r * k_cols;
        for (uint64_t c = 0; c < k_cols; ++c) {
            sum += (double)w_row[c] * (double)input[c];
        }
        output[r] = (float)sum;
    }
    return true;
}

/* ========================================================================
 * 3. BitNet b1.58 I2_S Quantization, Dequantization & MatVec Kernels
 * ======================================================================== */

static const float k_map2bit[4] = { -1.0f, 0.0f, 1.0f, 0.0f };

float rudy_native_scalar_i2_s_get_scale(const void* tensor_data, uint64_t total_elements) {
    if (!tensor_data || total_elements == 0) return 0.0f;
    const uint8_t* base = (const uint8_t*)tensor_data;
    uint64_t total_blocks = (total_elements + 127) / 128;
    uint64_t packed_bytes = total_blocks * 32;
    float scale = 1.0f;
    memcpy(&scale, base + packed_bytes, sizeof(float));
    return scale;
}

bool rudy_native_scalar_dequantize_row_i2_s(const void* src_packed,
                                            float* dst,
                                            uint64_t elements,
                                            float scale) {
    if (!src_packed || !dst || elements == 0) return false;

    const uint8_t* p = (const uint8_t*)src_packed;
    uint64_t done = 0;

    while (done < elements) {
        uint64_t rem = elements - done;
        uint64_t cols0 = rem > 32 ? 32 : rem;
        uint64_t cols1 = rem > 64 ? 32 : (rem > 32 ? rem - 32 : 0);
        uint64_t cols2 = rem > 96 ? 32 : (rem > 64 ? rem - 64 : 0);
        uint64_t cols3 = rem > 128 ? 32 : (rem > 96 ? rem - 96 : 0);

        for (uint64_t gp = 0; gp < 32; ++gp) {
            uint8_t byte = p[(done / 4) + gp];
            uint8_t c0 = (byte >> 6) & 0x03;
            uint8_t c1 = (byte >> 4) & 0x03;
            uint8_t c2 = (byte >> 2) & 0x03;
            uint8_t c3 = (byte >> 0) & 0x03;

            if (gp < cols0) dst[done + 0 * 32 + gp] = scale * k_map2bit[c0];
            if (gp < cols1) dst[done + 1 * 32 + gp] = scale * k_map2bit[c1];
            if (gp < cols2) dst[done + 2 * 32 + gp] = scale * k_map2bit[c2];
            if (gp < cols3) dst[done + 3 * 32 + gp] = scale * k_map2bit[c3];
        }
        done += 128;
    }
    return true;
}

bool rudy_native_scalar_dequantize_tensor_i2_s(const void* src_tensor,
                                               float* dst,
                                               uint64_t m_rows,
                                               uint64_t k_cols) {
    if (!src_tensor || !dst || m_rows == 0 || k_cols == 0) return false;

    uint64_t total_elements = m_rows * k_cols;
    float scale = rudy_native_scalar_i2_s_get_scale(src_tensor, total_elements);

    const uint8_t* base = (const uint8_t*)src_tensor;
    uint64_t row_bytes = ((k_cols + 127) / 128) * 32;

    for (uint64_t r = 0; r < m_rows; ++r) {
        const uint8_t* row_src = base + r * row_bytes;
        float* row_dst = dst + r * k_cols;
        if (!rudy_native_scalar_dequantize_row_i2_s(row_src, row_dst, k_cols, scale)) {
            return false;
        }
    }
    return true;
}

bool rudy_native_scalar_row_dot_i2_s(const void* row_packed,
                                     const float* hidden,
                                     uint64_t elements,
                                     float scale,
                                     float* out_score) {
    if (!row_packed || !hidden || elements == 0 || !out_score) return false;

    const uint8_t* p = (const uint8_t*)row_packed;
    double sum = 0.0;
    uint64_t done = 0;

    while (done < elements) {
        uint64_t rem = elements - done;
        uint64_t cols0 = rem > 32 ? 32 : rem;
        uint64_t cols1 = rem > 64 ? 32 : (rem > 32 ? rem - 32 : 0);
        uint64_t cols2 = rem > 96 ? 32 : (rem > 64 ? rem - 64 : 0);
        uint64_t cols3 = rem > 128 ? 32 : (rem > 96 ? rem - 96 : 0);

        for (uint64_t gp = 0; gp < 32; ++gp) {
            uint8_t byte = p[(done / 4) + gp];
            uint8_t c0 = (byte >> 6) & 0x03;
            uint8_t c1 = (byte >> 4) & 0x03;
            uint8_t c2 = (byte >> 2) & 0x03;
            uint8_t c3 = (byte >> 0) & 0x03;

            if (gp < cols0) sum += (double)k_map2bit[c0] * (double)hidden[done + 0 * 32 + gp];
            if (gp < cols1) sum += (double)k_map2bit[c1] * (double)hidden[done + 1 * 32 + gp];
            if (gp < cols2) sum += (double)k_map2bit[c2] * (double)hidden[done + 2 * 32 + gp];
            if (gp < cols3) sum += (double)k_map2bit[c3] * (double)hidden[done + 3 * 32 + gp];
        }
        done += 128;
    }

    *out_score = (float)(sum * (double)scale);
    return true;
}

bool rudy_native_scalar_matvec_i2_s_scale(const void* weight_i2_s,
                                                const float* input,
                                                const float* bias,
                                                float* output,
                                                uint64_t m_rows,
                                                uint64_t k_cols,
                                                float scale) {
    if (!weight_i2_s || !input || !output || m_rows == 0 || k_cols == 0) {
        return false;
    }

    const uint8_t* base = (const uint8_t*)weight_i2_s;
    uint64_t row_bytes = ((k_cols + 127) / 128) * 32;

    for (uint64_t r = 0; r < m_rows; ++r) {
        const uint8_t* row_ptr = base + r * row_bytes;
        float dot = 0.0f;
        if (!rudy_native_scalar_row_dot_i2_s(row_ptr, input, k_cols, scale, &dot)) {
            return false;
        }
        output[r] = dot + (bias ? bias[r] : 0.0f);
    }
    return true;
}

bool rudy_native_scalar_matvec_i2_s(const void* weight_i2_s,
                                    const float* input,
                                    const float* bias,
                                    float* output,
                                    uint64_t m_rows,
                                    uint64_t k_cols) {
    if (!weight_i2_s || !input || !output || m_rows == 0 || k_cols == 0) {
        return false;
    }

    uint64_t total_elements = m_rows * k_cols;
    float scale = rudy_native_scalar_i2_s_get_scale(weight_i2_s, total_elements);
    return rudy_native_scalar_matvec_i2_s_scale(weight_i2_s, input, bias, output, m_rows, k_cols, scale);
}

bool rudy_native_scalar_quantize_row_i8_s(const float* src,
                                          int8_t* dst,
                                          uint64_t n,
                                          float* out_scale,
                                          int32_t* out_sum) {
    if (!src || !dst || n == 0 || !out_scale || !out_sum) return false;

    float amax = 0.0f;
    for (uint64_t i = 0; i < n; ++i) {
        float abs_v = fabsf(src[i]);
        if (abs_v > amax) amax = abs_v;
    }

    float s = (amax > 0.0f) ? 127.0f / amax : 0.0f;
    *out_scale = s;

    int32_t sum = 0;
    for (uint64_t i = 0; i < n; ++i) {
        int v = (int)roundf(src[i] * s);
        if (v >  127) v =  127;
        if (v < -128) v = -128;
        dst[i] = (int8_t)v;
        sum += v;
    }
    *out_sum = sum;
    return true;
}

bool rudy_native_scalar_matvec_i2_s_i8_s_scale(const void* weight_i2_s,
                                                     const float* input_f32,
                                                     const float* bias,
                                                     float* output,
                                                     uint64_t m_rows,
                                                     uint64_t k_cols,
                                                     float weight_scale) {
    if (!weight_i2_s || !input_f32 || !output || m_rows == 0 || k_cols == 0) {
        return false;
    }

    int8_t* q_act = (int8_t*)malloc(k_cols * sizeof(int8_t));
    if (!q_act) return false;

    float act_scale = 0.0f;
    int32_t act_sum = 0;
    if (!rudy_native_scalar_quantize_row_i8_s(input_f32, q_act, k_cols, &act_scale, &act_sum)) {
        free(q_act);
        return false;
    }

    if (act_scale <= 0.0f) {
        // Zero activation input
        for (uint64_t r = 0; r < m_rows; ++r) {
            output[r] = bias ? bias[r] : 0.0f;
        }
        free(q_act);
        return true;
    }

    const uint8_t* base = (const uint8_t*)weight_i2_s;
    uint64_t row_bytes = ((k_cols + 127) / 128) * 32;
    float inv_act_scale = 1.0f / act_scale;

    for (uint64_t r = 0; r < m_rows; ++r) {
        const uint8_t* p = base + r * row_bytes;
        int64_t int_dot = 0;
        uint64_t done = 0;

        while (done < k_cols) {
            uint64_t rem = k_cols - done;
            uint64_t cols0 = rem > 32 ? 32 : rem;
            uint64_t cols1 = rem > 64 ? 32 : (rem > 32 ? rem - 32 : 0);
            uint64_t cols2 = rem > 96 ? 32 : (rem > 64 ? rem - 64 : 0);
            uint64_t cols3 = rem > 128 ? 32 : (rem > 96 ? rem - 96 : 0);

            static const int8_t k_map2bit_i8[4] = { -1, 0, 1, 0 };
            for (uint64_t gp = 0; gp < 32; ++gp) {
                uint8_t byte = p[(done / 4) + gp];
                int v0 = (int)k_map2bit_i8[(byte >> 6) & 0x03];
                int v1 = (int)k_map2bit_i8[(byte >> 4) & 0x03];
                int v2 = (int)k_map2bit_i8[(byte >> 2) & 0x03];
                int v3 = (int)k_map2bit_i8[(byte >> 0) & 0x03];

                if (gp < cols0) int_dot += (int64_t)v0 * (int64_t)q_act[done + 0 * 32 + gp];
                if (gp < cols1) int_dot += (int64_t)v1 * (int64_t)q_act[done + 1 * 32 + gp];
                if (gp < cols2) int_dot += (int64_t)v2 * (int64_t)q_act[done + 2 * 32 + gp];
                if (gp < cols3) int_dot += (int64_t)v3 * (int64_t)q_act[done + 3 * 32 + gp];
            }
            done += 128;
        }

        float dot_f = (float)int_dot * inv_act_scale * weight_scale;
        output[r] = dot_f + (bias ? bias[r] : 0.0f);
    }

    free(q_act);
    return true;
}

bool rudy_native_scalar_matvec_i2_s_i8_s(const void* weight_i2_s,
                                         const float* input_f32,
                                         const float* bias,
                                         float* output,
                                         uint64_t m_rows,
                                         uint64_t k_cols) {
    if (!weight_i2_s || !input_f32 || !output || m_rows == 0 || k_cols == 0) {
        return false;
    }

    uint64_t total_elements = m_rows * k_cols;
    float weight_scale = rudy_native_scalar_i2_s_get_scale(weight_i2_s, total_elements);
    return rudy_native_scalar_matvec_i2_s_i8_s_scale(weight_i2_s, input_f32, bias, output, m_rows, k_cols, weight_scale);
}

/* ========================================================================
 * 4. Root Mean Square Normalization (RMSNorm)
 * ======================================================================== */

bool rudy_native_scalar_rmsnorm(const float* input,
                                const float* weight,
                                float* output,
                                uint64_t dim,
                                float eps) {
    if (!input || !output || dim == 0 || eps <= 0.0f) {
        return false;
    }

    double sum_sq = 0.0;
    for (uint64_t i = 0; i < dim; ++i) {
        double val = (double)input[i];
        sum_sq += val * val;
    }

    if (isnan(sum_sq) || isinf(sum_sq)) {
        return false;
    }

    double mean_sq = sum_sq / (double)dim;
    float inv_rms = (float)(1.0 / sqrt(mean_sq + (double)eps));

    for (uint64_t i = 0; i < dim; ++i) {
        float w = weight ? weight[i] : 1.0f;
        output[i] = input[i] * inv_rms * w;
    }
    return true;
}

/* ========================================================================
 * 5. Rotary Position Embedding (RoPE)
 * ======================================================================== */

bool rudy_native_scalar_rope(float* q,
                             float* k,
                             uint64_t pos,
                             uint64_t n_heads,
                             uint64_t n_kv_heads,
                             uint64_t head_dim,
                             float theta) {
    if ((!q && !k) || head_dim == 0 || (head_dim % 2) != 0 || theta <= 0.0f) {
        return false;
    }

    // Apply RoPE to Query heads
    if (q && n_heads > 0) {
        for (uint64_t h = 0; h < n_heads; ++h) {
            float* q_head = q + h * head_dim;
            for (uint64_t i = 0; i < head_dim; i += 2) {
                double freq = 1.0 / pow((double)theta, (double)i / (double)head_dim);
                double val = (double)pos * freq;
                float cos_val = (float)cos(val);
                float sin_val = (float)sin(val);
                float q0 = q_head[i];
                float q1 = q_head[i + 1];
                q_head[i]     = q0 * cos_val - q1 * sin_val;
                q_head[i + 1] = q0 * sin_val + q1 * cos_val;
            }
        }
    }

    // Apply RoPE to Key heads
    if (k && n_kv_heads > 0) {
        for (uint64_t h = 0; h < n_kv_heads; ++h) {
            float* k_head = k + h * head_dim;
            for (uint64_t i = 0; i < head_dim; i += 2) {
                double freq = 1.0 / pow((double)theta, (double)i / (double)head_dim);
                double val = (double)pos * freq;
                float cos_val = (float)cos(val);
                float sin_val = (float)sin(val);
                float k0 = k_head[i];
                float k1 = k_head[i + 1];
                k_head[i]     = k0 * cos_val - k1 * sin_val;
                k_head[i + 1] = k0 * sin_val + k1 * cos_val;
            }
        }
    }
    return true;
}

/* ========================================================================
 * 6. Numerically Stable Softmax
 * ======================================================================== */

bool rudy_native_scalar_softmax(float* x, uint64_t n) {
    if (!x || n == 0) return false;

    float max_val = -HUGE_VALF;
    for (uint64_t i = 0; i < n; ++i) {
        if (x[i] > max_val) max_val = x[i];
    }

    if (isinf(max_val) && max_val < 0.0f) {
        // Fully masked position: uniform distribution
        float uniform = 1.0f / (float)n;
        for (uint64_t i = 0; i < n; ++i) x[i] = uniform;
        return true;
    }

    double sum_exp = 0.0;
    for (uint64_t i = 0; i < n; ++i) {
        float diff = x[i] - max_val;
        float exp_val = expf(diff);
        x[i] = exp_val;
        sum_exp += (double)exp_val;
    }

    float inv_sum = sum_exp > 0.0 ? (float)(1.0 / sum_exp) : 0.0f;
    for (uint64_t i = 0; i < n; ++i) {
        x[i] *= inv_sum;
    }
    return true;
}

/* ========================================================================
 * 7. Grouped-Query Attention (GQA) with Causal Masking
 * ======================================================================== */

bool rudy_native_scalar_gqa_causal_attention(const float* q,
                                             const float* k_cache,
                                             const float* v_cache,
                                             float* output,
                                             uint64_t n_heads,
                                             uint64_t n_kv_heads,
                                             uint64_t head_dim,
                                             uint64_t seq_len,
                                             uint64_t cur_pos) {
    if (!q || !k_cache || !v_cache || !output) return false;
    if (n_heads == 0 || n_kv_heads == 0 || head_dim == 0 || seq_len == 0 || cur_pos >= seq_len) {
        return false;
    }
    if ((n_heads % n_kv_heads) != 0) return false;

    uint64_t group_size = n_heads / n_kv_heads;
    float scale = 1.0f / sqrtf((float)head_dim);

    uint64_t valid_len = cur_pos + 1;
    float* scores = (float*)malloc(valid_len * sizeof(float));
    if (!scores) return false;

    for (uint64_t h_q = 0; h_q < n_heads; ++h_q) {
        uint64_t h_kv = h_q / group_size;
        const float* q_h = q + h_q * head_dim;
        float* out_h = output + h_q * head_dim;

        // 1. Compute dot-product scores for positions 0..cur_pos
        for (uint64_t t = 0; t <= cur_pos; ++t) {
            const float* k_t = k_cache + (t * n_kv_heads + h_kv) * head_dim;
            double dot = 0.0;
            for (uint64_t d = 0; d < head_dim; ++d) {
                dot += (double)q_h[d] * (double)k_t[d];
            }
            scores[t] = (float)(dot * (double)scale);
        }

        // 2. Safe softmax across causal window
        rudy_native_scalar_softmax(scores, valid_len);

        // 3. Weighted accumulation over V vectors
        for (uint64_t d = 0; d < head_dim; ++d) {
            double val_sum = 0.0;
            for (uint64_t t = 0; t <= cur_pos; ++t) {
                const float* v_t = v_cache + (t * n_kv_heads + h_kv) * head_dim;
                val_sum += (double)scores[t] * (double)v_t[d];
            }
            out_h[d] = (float)val_sum;
        }
    }

    free(scores);
    return true;
}

/* ========================================================================
 * 8. Residual Addition
 * ======================================================================== */

bool rudy_native_scalar_residual_add(const float* a,
                                     const float* b,
                                     float* out,
                                     uint64_t count,
                                     float alpha) {
    if (!a || !b || !out || count == 0) return false;
    for (uint64_t i = 0; i < count; ++i) {
        out[i] = a[i] + alpha * b[i];
    }
    return true;
}

/* ========================================================================
 * 9. ReLU-square Activation (Squared ReLU)
 * ======================================================================== */

bool rudy_native_scalar_relu2(const float* in, float* out, uint64_t count) {
    if (!in || !out || count == 0) return false;
    for (uint64_t i = 0; i < count; ++i) {
        float x = in[i];
        out[i] = (x > 0.0f) ? (x * x) : 0.0f;
    }
    return true;
}

bool rudy_native_scalar_ffn_relu2_gate(const float* gate,
                                       const float* up,
                                       float* out,
                                       uint64_t count) {
    if (!gate || !up || !out || count == 0) return false;
    for (uint64_t i = 0; i < count; ++i) {
        float g = gate[i];
        float r = (g > 0.0f) ? (g * g) : 0.0f;
        out[i] = r * up[i];
    }
    return true;
}

/* ========================================================================
 * 10. Tied LM Head & Logit Generation
 * ======================================================================== */

bool rudy_native_scalar_tied_lm_head_logits(const RudyNativeModelBinding* binding,
                                            const float* hidden_state,
                                            float* out_logits,
                                            uint64_t vocab_size) {
    if (!binding || !binding->is_tensor_bound || !hidden_state || !out_logits) {
        return false;
    }
    if (vocab_size == 0 || vocab_size > binding->vocab_size) {
        vocab_size = binding->vocab_size;
    }

    for (uint64_t tok = 0; tok < vocab_size; ++tok) {
        float logit = 0.0f;
        if (!rudy_native_compute_logit(binding, hidden_state, tok, &logit)) {
            return false;
        }
        out_logits[tok] = logit;
    }
    return true;
}

int32_t rudy_native_scalar_argmax(const float* logits, uint64_t count) {
    if (!logits || count == 0) return -1;
    float max_v = logits[0];
    int32_t best_idx = 0;
    for (uint64_t i = 1; i < count; ++i) {
        if (logits[i] > max_v) {
            max_v = logits[i];
            best_idx = (int32_t)i;
        }
    }
    return best_idx;
}
