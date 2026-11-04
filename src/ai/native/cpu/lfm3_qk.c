#include "rudy/ai/native/cpu/lfm3_qk.h"
#include "rudy/ai/native/cpu/lfm3_qk_avx2.h"
#include "rudy/ai/native/cpu/lfm3_qk_neon.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

/* IEEE-754 binary16 -> binary32 via bit operations. This exact conversion
 * avoids libm ldexpf per quantized block; preserves signed zero, subnormal
 * values, infinities and quiet NaNs. All valid fp16 values are representable
 * exactly in F32; caller still rejects non-finite scales. */
static float qk_fp16_to_f32(const uint8_t *p) {
    const uint16_t h = (uint16_t)((uint16_t)p[0] |
                                  ((uint16_t)p[1] << 8));
    const uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    const unsigned exp = (unsigned)(h >> 10) & 31u;
    uint32_t mant = (uint32_t)h & 1023u;
    uint32_t bits;
    if (exp == 0u) {
        if (!mant) bits = sign;
        else {
            int e = -14;
            while ((mant & 0x400u) == 0u) {
                mant <<= 1;
                --e;
            }
            bits = sign | ((uint32_t)(e + 127) << 23) |
                   ((mant & 1023u) << 13);
        }
    } else if (exp == 31u) {
        bits = sign | UINT32_C(0x7F800000) | (mant << 13);
        if (mant) bits |= UINT32_C(0x00400000);
    } else {
        bits = sign | ((uint32_t)(exp + 112u) << 23) | (mant << 13);
    }
    float result;
    memcpy(&result, &bits, sizeof(result));
    return result;
}

static bool qk_capacity(uint32_t qt, size_t bytes, size_t elems_cap, uint64_t n,
                        size_t *block_bytes, size_t *nblocks) {
    if (!n || (n % RUDY_LFM3_QK_ELEMENTS_PER_BLOCK) || n > SIZE_MAX || n > elems_cap) return false;
    if (qt == RUDY_LFM3_Q4_K_TYPE) *block_bytes = RUDY_LFM3_Q4_K_BLOCK_BYTES;
    else if (qt == RUDY_LFM3_Q6_K_TYPE) *block_bytes = RUDY_LFM3_Q6_K_BLOCK_BYTES;
    else return false;
    *nblocks = (size_t)(n / RUDY_LFM3_QK_ELEMENTS_PER_BLOCK);
    return *nblocks <= bytes / *block_bytes;
}

static bool qk_scales_are_finite(uint32_t quant_type, const uint8_t *p,
                                 size_t block_bytes, size_t block_count) {
    for (size_t b = 0; b < block_count; ++b) {
        const uint8_t *block = p + b * block_bytes;
        const float d = qk_fp16_to_f32(
            quant_type == RUDY_LFM3_Q4_K_TYPE ? block : block + 208);
        if (!isfinite(d)) return false;
        if (quant_type == RUDY_LFM3_Q4_K_TYPE &&
            !isfinite(qk_fp16_to_f32(block + 2))) return false;
    }
    return true;
}

static void dequantize_q4_k(const uint8_t *src, float *dst) {
    const float d = qk_fp16_to_f32(src);
    const float dmin = qk_fp16_to_f32(src + 2);
    const uint8_t *scales = src + 4;
    const uint8_t *packed = src + 16;
    uint8_t sc[8], mins[8];
    for (int i = 0; i < 4; ++i) {
        sc[i] = scales[i] & 63u;
        mins[i] = scales[i + 4] & 63u;
        sc[i + 4] = (uint8_t)((scales[i + 8] & 15u) | ((scales[i] >> 2) & 48u));
        mins[i + 4] = (uint8_t)((scales[i + 8] >> 4) | ((scales[i + 4] >> 2) & 48u));
    }
    for (int group = 0; group < 8; ++group) {
        const float s = d * (float)sc[group];
        const float m = dmin * (float)mins[group];
        const int shift = (group & 1) ? 4 : 0;
        for (int i = 0; i < 32; ++i) {
            const uint8_t raw = packed[(group / 2) * 32 + i];
            const unsigned quant = (unsigned)((raw >> shift) & 15u);
            dst[group * 32 + i] = s * (float)quant - m;
        }
    }
}

static void dequantize_q6_k(const uint8_t *src, float *dst) {
    const uint8_t *ql = src;
    const uint8_t *qh = src + 128;
    const int8_t *scales = (const int8_t *)(src + 192);
    const float d = qk_fp16_to_f32(src + 208);
    for (int group = 0; group < 8; ++group) {
        const int nibble_group = group % 4;
        const int chunk = group / 4;
        const unsigned low_shift = nibble_group >= 2 ? 4u : 0u;
        const unsigned high_shift = (unsigned)(2 * nibble_group);
        /* One Q6_K scale applies to 16 consecutive activations.
         * Compute it once per subgroup rather than per element, preserving
         * the exact two-stage F32 multiply and original packed indexing. */
        for (int half=0; half<2; ++half) {
            const float multiplier = d * (float)scales[group*2+half];
            for (int k=0; k<16; ++k) {
                const int i=half*16+k;
                const uint8_t lo=ql[chunk*64+(nibble_group%2)*32+i];
                const uint8_t hi=qh[chunk*32+i];
                const int value=(int)(((lo>>low_shift)&15u) |
                                      (((hi>>high_shift)&3u)<<4))-32;
                dst[group*32+i]=multiplier*(float)value;
            }
        }
    }
}

bool rudy_lfm3_qk_dequantize_checked(uint32_t quant_type,
                                     const void *src,
                                     size_t src_bytes,
                                     float *dst,
                                     size_t dst_capacity,
                                     uint64_t elements) {
    if (!src || !dst) return false;
    size_t block_bytes = 0, blocks = 0;
    if (!qk_capacity(quant_type, src_bytes, dst_capacity, elements,
                     &block_bytes, &blocks)) return false;
    if (!qk_scales_are_finite(quant_type, (const uint8_t*)src, block_bytes, blocks)) return false;
    const uint8_t *p = (const uint8_t*)src;
    for (size_t b = 0; b < blocks; ++b) {
        float *out = dst + b * RUDY_LFM3_QK_ELEMENTS_PER_BLOCK;
        if (quant_type == RUDY_LFM3_Q4_K_TYPE)
            dequantize_q4_k(p + b * block_bytes, out);
        else
            dequantize_q6_k(p + b * block_bytes, out);
    }
    return true;
}

bool rudy_lfm3_qk_row_dot_checked(uint32_t quant_type,
                                  const void *src,
                                  size_t src_bytes,
                                  const float *activation,
                                  size_t activation_capacity,
                                  uint64_t elements,
                                  float *out_dot) {
    if (!src || !activation || !out_dot) return false;
    size_t block_bytes = 0, blocks = 0;
    if (!qk_capacity(quant_type, src_bytes, activation_capacity, elements,
                     &block_bytes, &blocks)) return false;
    const uint8_t *p = (const uint8_t*)src;
    /* Preserve the faster established Q4_K preflight, which also protects
     * the no-partial-publication contract for every row. Q6_K validates
     * each scale in its compute pass, avoiding a second whole-row scan. */
    if (quant_type == RUDY_LFM3_Q4_K_TYPE &&
        !qk_scales_are_finite(quant_type,p,block_bytes,blocks)) return false;
    double sum = 0.0;
    float scratch[RUDY_LFM3_QK_ELEMENTS_PER_BLOCK];
    const bool use_avx2 = rudy_lfm3_qk_avx2_available();
    const bool use_neon = !use_avx2 && rudy_lfm3_qk_neon_available();
    const bool direct_q6 =
        quant_type == RUDY_LFM3_Q6_K_TYPE &&
        rudy_lfm3_q6_k_direct_avx2_enabled();
    for (size_t b = 0; b < blocks; ++b) {
        const uint8_t *block = p + b * block_bytes;
        const float *x = activation + b * RUDY_LFM3_QK_ELEMENTS_PER_BLOCK;
        if (direct_q6) {
            double chunk = 0.0;
            if (!rudy_lfm3_q6_k_avx2_dot256_packed(block, x, &chunk))
                return false;
            sum += chunk;
            continue;
        }
        if (quant_type == RUDY_LFM3_Q4_K_TYPE) {
            dequantize_q4_k(block, scratch);
        } else {
            if (!isfinite(qk_fp16_to_f32(block+208))) return false;
            dequantize_q6_k(block, scratch);
        }
        if (use_avx2) {
            double chunk = 0.0;
            if (!rudy_lfm3_qk_avx2_dot256(scratch, x, &chunk)) return false;
            sum += chunk;
        } else if (use_neon) {
            double chunk = 0.0;
            if (!rudy_lfm3_qk_neon_dot256(scratch, x, &chunk)) return false;
            sum += chunk;
        } else {
            for (size_t i = 0; i < RUDY_LFM3_QK_ELEMENTS_PER_BLOCK; ++i) {
                if (!isfinite(x[i]) || !isfinite(scratch[i])) return false;
                sum += (double)scratch[i] * (double)x[i];
            }
        }
    }
    if (!isfinite(sum) || sum > 3.4028234663852886e38 ||
        sum < -3.4028234663852886e38) return false;
    *out_dot = (float)sum;
    return true;
}
