#include "rudy/ai/native/cpu/scalar.h"

#include <float.h>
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

static bool i2_s_span_params(uint64_t rows, uint64_t cols,
                              uint64_t* out_row_bytes, uint64_t* out_packed_bytes) {
    if (!rows || !cols || cols > UINT64_MAX - 127) return false;
    uint64_t blocks = (cols + 127) / 128;
    if (blocks > UINT64_MAX / 32) return false;
    uint64_t row_bytes = blocks * 32;
    if (rows > UINT64_MAX / row_bytes) return false;
    *out_row_bytes = row_bytes;
    *out_packed_bytes = rows * row_bytes;
    return true;
}

bool rudy_native_scalar_i2_s_get_scale_checked(const void* tensor_data,
                                                size_t tensor_bytes,
                                                uint64_t m_rows,
                                                uint64_t k_cols,
                                                float* out_scale) {
    if (!tensor_data || !out_scale) return false;
    uint64_t row_bytes, packed_bytes;
    if (!i2_s_span_params(m_rows, k_cols, &row_bytes, &packed_bytes) ||
        packed_bytes > (uint64_t)tensor_bytes ||
        tensor_bytes - (size_t)packed_bytes < sizeof(float)) return false;
    float scale;
    memcpy(&scale, (const uint8_t*)tensor_data + (size_t)packed_bytes, sizeof(scale));
    if (!isfinite(scale) || scale <= 0.0f) return false;
    *out_scale = scale;
    return true;
}

bool rudy_native_scalar_dequantize_row_i2_s_checked(const void* src_packed,
                                                     size_t src_bytes,
                                                     float* dst,
                                                     size_t dst_capacity,
                                                     uint64_t elements,
                                                     float scale) {
    if (!src_packed || !dst || !isfinite(scale) || scale <= 0.0f ||
        elements == 0 || elements > dst_capacity) return false;
    uint64_t row_bytes, total_bytes;
    if (!i2_s_span_params(1, elements, &row_bytes, &total_bytes) ||
        row_bytes > (uint64_t)src_bytes) return false;
    return rudy_native_scalar_dequantize_row_i2_s(src_packed, dst, elements, scale);
}

bool rudy_native_scalar_row_dot_i2_s_checked(const void* row_packed,
                                              size_t src_bytes,
                                              const float* hidden,
                                              size_t hidden_capacity,
                                              uint64_t elements,
                                              float scale,
                                              float* out_score) {
    if (!row_packed || !hidden || !out_score || !isfinite(scale) ||
        scale <= 0.0f || elements == 0 || elements > hidden_capacity) return false;
    uint64_t row_bytes, total_bytes;
    if (!i2_s_span_params(1, elements, &row_bytes, &total_bytes) ||
        row_bytes > (uint64_t)src_bytes) return false;
    return rudy_native_scalar_row_dot_i2_s(row_packed, hidden, elements, scale, out_score);
}

bool rudy_native_scalar_matvec_i2_s_checked(const void* tensor_data,
                                             size_t tensor_bytes,
                                             const float* input,
                                             size_t input_capacity,
                                             float* output,
                                             size_t output_capacity,
                                             uint64_t m_rows,
                                             uint64_t k_cols) {
    if (!tensor_data || !input || !output ||
        k_cols > input_capacity || m_rows > output_capacity) return false;
    float scale;
    if (!rudy_native_scalar_i2_s_get_scale_checked(
            tensor_data, tensor_bytes, m_rows, k_cols, &scale)) return false;
    return rudy_native_scalar_matvec_i2_s_scale(
        tensor_data, input, NULL, output, m_rows, k_cols, scale);
}



float rudy_native_scalar_i2_s_get_scale(const void* tensor_data, uint64_t total_elements) {
    if (!tensor_data || total_elements == 0 ||
        total_elements > UINT64_MAX - 127) return 0.0f;
    const uint8_t* base = (const uint8_t*)tensor_data;
    uint64_t total_blocks = (total_elements + 127) / 128;
    if (total_blocks > UINT64_MAX / 32) return 0.0f;
    uint64_t packed_bytes = total_blocks * 32;
    float scale = 1.0f;
    memcpy(&scale, base + packed_bytes, sizeof(float));
    return (isfinite(scale) && scale > 0.0f) ? scale : 0.0f;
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

    if (m_rows > UINT64_MAX / k_cols) return false;
    uint64_t total_elements = m_rows * k_cols;
    float scale = rudy_native_scalar_i2_s_get_scale(src_tensor, total_elements);
    if (scale <= 0.0f) return false;

    const uint8_t* base = (const uint8_t*)src_tensor;
    uint64_t row_bytes, packed_bytes;
    if (!i2_s_span_params(m_rows, k_cols, &row_bytes, &packed_bytes)) return false;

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
    uint64_t row_bytes, packed_bytes;
    if (!i2_s_span_params(m_rows, k_cols, &row_bytes, &packed_bytes) ||
        !isfinite(scale) || scale <= 0.0f) return false;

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

    if (m_rows > UINT64_MAX / k_cols) return false;
    uint64_t total_elements = m_rows * k_cols;
    float scale = rudy_native_scalar_i2_s_get_scale(weight_i2_s, total_elements);
    if (scale <= 0.0f) return false;
    return rudy_native_scalar_matvec_i2_s_scale(weight_i2_s, input, bias, output, m_rows, k_cols, scale);
}

bool rudy_native_scalar_quantize_row_i8_s(const float* src,
                                          int8_t* dst,
                                          uint64_t n,
                                          float* out_scale,
                                          int32_t* out_sum) {
    if (!src || !dst || n == 0 || !out_scale || !out_sum ||
        n > (uint64_t)(INT32_MAX / 128) || n > SIZE_MAX) return false;

    float amax = 0.0f;
    for (uint64_t i = 0; i < n; ++i) {
        if (!isfinite(src[i])) return false;
        float abs_v = fabsf(src[i]);
        if (abs_v > amax) amax = abs_v;
    }

    float s = (amax > 0.0f) ? 127.0f / amax : 0.0f;
    if (!isfinite(s)) return false;
    *out_scale = s;

    int32_t sum = 0;
    for (uint64_t i = 0; i < n; ++i) {
        float scaled = src[i] * s;
        if (!isfinite(scaled)) return false;
        if (scaled > 127.0f) scaled = 127.0f;
        if (scaled < -128.0f) scaled = -128.0f;
        int v = (int)roundf(scaled);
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
    uint64_t row_bytes, packed_bytes;
    if (!i2_s_span_params(m_rows, k_cols, &row_bytes, &packed_bytes) ||
        !isfinite(weight_scale) || weight_scale <= 0.0f) {
        free(q_act);
        return false;
    }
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

    if (m_rows > UINT64_MAX / k_cols) return false;
    uint64_t total_elements = m_rows * k_cols;
    float weight_scale = rudy_native_scalar_i2_s_get_scale(weight_i2_s, total_elements);
    if (weight_scale <= 0.0f) return false;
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
    if (!input || !output || dim == 0 || !isfinite(eps) || eps <= 0.0f) {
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
        if (!isfinite(w)) return false;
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
    if ((!q && !k) || head_dim == 0 || (head_dim % 2) != 0 ||
        !isfinite(theta) || theta <= 0.0f ||
        (q && n_heads == 0) || (k && n_kv_heads == 0)) {
        return false;
    }
    // BitNet b1.58 uses LLAMA_ROPE_TYPE_NEOX: split-half pairs
    // (i, i + head_dim/2), NOT interleaved pairs (2*i, 2*i+1).
    const uint64_t half = head_dim / 2;
    for (int side = 0; side < 2; ++side) {
        float* tensor = side ? k : q;
        uint64_t heads = side ? n_kv_heads : n_heads;
        if (!tensor) continue;
        for (uint64_t h = 0; h < heads; ++h) {
            float* head = tensor + h * head_dim;
            for (uint64_t i = 0; i < half; ++i) {
                double angle = (double)pos /
                    pow((double)theta, (double)(2 * i) / (double)head_dim);
                double c = cos(angle);
                double si = sin(angle);
                float x0 = head[i];
                float x1 = head[i + half];
                head[i]        = (float)((double)x0 * c - (double)x1 * si);
                head[i + half] = (float)((double)x0 * si + (double)x1 * c);
            }
        }
    }
    return true;
}

/* ========================================================================
 * 6. Numerically Stable Softmax
 * ======================================================================== */

bool rudy_native_scalar_softmax(float* x, uint64_t n) {
    if (!x || n == 0 || n > SIZE_MAX / sizeof(float)) return false;
    float max_val = -FLT_MAX;
    bool any_unmasked = false;
    for (uint64_t i = 0; i < n; ++i) {
        if (isinf(x[i]) && x[i] < 0.0f) continue;
        if (!isfinite(x[i])) return false;
        any_unmasked = true;
        if (x[i] > max_val) max_val = x[i];
    }
    if (!any_unmasked) {
        for (uint64_t i = 0; i < n; ++i) x[i] = 0.0f;
        return false;
    }
    double sum_exp = 0.0;
    for (uint64_t i = 0; i < n; ++i) {
        const float exp_val = (isinf(x[i]) && x[i] < 0.0f)
                                ? 0.0f : expf(x[i] - max_val);
        x[i] = exp_val;
        sum_exp += (double)exp_val;
    }
    if (!isfinite(sum_exp) || sum_exp <= 0.0) return false;
    const float inv_sum = (float)(1.0 / sum_exp);
    for (uint64_t i = 0; i < n; ++i) x[i] *= inv_sum;
    return true;
}

/* ========================================================================
 * 7. Grouped-Query Attention (GQA) with Causal Masking
 * ======================================================================== */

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
                                                     size_t score_scratch_capacity) {
    if (!q || !k_cache || !v_cache || !output || !score_scratch) return false;
    if (n_heads == 0 || n_kv_heads == 0 || head_dim == 0 || seq_len == 0 || cur_pos >= seq_len) {
        return false;
    }
    if ((n_heads % n_kv_heads) != 0 ||
        n_heads > UINT64_MAX / head_dim ||
        n_kv_heads > UINT64_MAX / head_dim ||
        seq_len > UINT64_MAX / n_kv_heads ||
        seq_len * n_kv_heads > UINT64_MAX / head_dim ||
        cur_pos == UINT64_MAX) return false;

    uint64_t valid_len = cur_pos + 1;
    if (score_scratch_capacity < (size_t)valid_len) {
        return false; // Scratch buffer capacity exceeded
    }

    uint64_t group_size = n_heads / n_kv_heads;
    float scale = 1.0f / sqrtf((float)head_dim);
    float* scores = score_scratch;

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
        if (!rudy_native_scalar_softmax(scores, valid_len)) return false;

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

    return true;
}

bool rudy_native_scalar_gqa_causal_attention(const float* q,
                                             const float* k_cache,
                                             const float* v_cache,
                                             float* output,
                                             uint64_t n_heads,
                                             uint64_t n_kv_heads,
                                             uint64_t head_dim,
                                             uint64_t seq_len,
                                             uint64_t cur_pos) {
    if (cur_pos >= seq_len || cur_pos == UINT64_MAX) return false;
    uint64_t valid_len = cur_pos + 1;
    float stack_scores[512];
    if (valid_len <= 512) {
        return rudy_native_scalar_gqa_causal_attention_scratch(
            q, k_cache, v_cache, output, n_heads, n_kv_heads, head_dim, seq_len, cur_pos,
            stack_scores, 512);
    }
    float* scores = (float*)malloc(valid_len * sizeof(float));
    if (!scores) return false;
    bool ok = rudy_native_scalar_gqa_causal_attention_scratch(
        q, k_cache, v_cache, output, n_heads, n_kv_heads, head_dim, seq_len, cur_pos,
        scores, (size_t)valid_len);
    free(scores);
    return ok;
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
    if (!logits || count == 0 || count > INT32_MAX) return -1;
    for (uint64_t i = 0; i < count; ++i) {
        if (isnan(logits[i])) return -1;
    }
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
