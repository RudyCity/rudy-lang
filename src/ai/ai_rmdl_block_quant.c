#include "rudy/ai/ai_rmdl_block_quant.h"
#include "rudy/ai/ai_quant_pack.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#if ((defined(__AVX2__) || defined(__AVX__)) || (defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))))
#include <immintrin.h>
#define BQ_HAS_AVX2 1
#endif

// ============================================================================
// 1. Q8_0: 32 int8 weights + 1 FP16 scale (34 bytes / 32 elements)
// ============================================================================

void quantizeRowQ8_0(const float* x, void* vy, int64_t k) {
    if (!x || !vy || k <= 0) return;
    int64_t nb = (k + 31) / 32;
    RmdlBlockQ8_0* y = (RmdlBlockQ8_0*)vy;
    for (int64_t i = 0; i < nb; i++) {
        const float* src = x + i * 32;
        int count = (k - i * 32 < 32) ? (int)(k - i * 32) : 32;
#if defined(BQ_HAS_AVX2)
        if (count == 32) {
            __m256 v0 = _mm256_loadu_ps(src + 0);
            __m256 v1 = _mm256_loadu_ps(src + 8);
            __m256 v2 = _mm256_loadu_ps(src + 16);
            __m256 v3 = _mm256_loadu_ps(src + 24);
            __m256 signMask = _mm256_set1_ps(-0.0f);
            __m256 max01 = _mm256_max_ps(_mm256_andnot_ps(signMask, v0), _mm256_andnot_ps(signMask, v1));
            __m256 max23 = _mm256_max_ps(_mm256_andnot_ps(signMask, v2), _mm256_andnot_ps(signMask, v3));
            __m256 max_all = _mm256_max_ps(max01, max23);
            __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(max_all), _mm256_extractf128_ps(max_all, 1));
            m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
            m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
            float amax = _mm_cvtss_f32(m128);
            const float d = amax / 127.0f;
            const float id = (d > 1e-12f) ? (1.0f / d) : 0.0f;
            y[i].d = rmdlFloatToFp16(d);
            __m256 vid = _mm256_set1_ps(id);
            __m256i q0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, vid));
            __m256i q1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, vid));
            __m256i q2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, vid));
            __m256i q3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, vid));
            __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(q0), _mm256_extractf128_si256(q0, 1));
            __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(q1), _mm256_extractf128_si256(q1, 1));
            __m128i p2 = _mm_packs_epi32(_mm256_castsi256_si128(q2), _mm256_extractf128_si256(q2, 1));
            __m128i p3 = _mm_packs_epi32(_mm256_castsi256_si128(q3), _mm256_extractf128_si256(q3, 1));
            _mm_storeu_si128((__m128i*)y[i].qs, _mm_packs_epi16(p0, p1));
            _mm_storeu_si128((__m128i*)(y[i].qs + 16), _mm_packs_epi16(p2, p3));
            continue;
        }
#endif
        float amax = 0.0f;
        for (int j = 0; j < count; j++) {
            float v = fabsf(src[j]);
            if (v > amax) amax = v;
        }
        const float d = amax / 127.0f;
        const float id = (d > 1e-12f) ? (1.0f / d) : 0.0f;
        y[i].d = rmdlFloatToFp16(d);
        for (int j = 0; j < count; j++) {
            float rq = src[j] * id; int q = isfinite(rq) ? (int)roundf(rq) : 0;
            if (q < -127) q = -127;
            if (q > 127) q = 127;
            y[i].qs[j] = (int8_t)q;
        }
        for (int j = count; j < 32; j++) y[i].qs[j] = 0;
    }
}

void dequantizeRowQ8_0(const RmdlBlockQ8_0* x, float* y, int64_t k) {
    if (!x || !y || k <= 0) return;
    int64_t nb = (k + 31) / 32;
    for (int64_t i = 0; i < nb; i++) {
        float d = rmdlFp16ToFloat(x[i].d);
        int count = (k - i * 32 < 32) ? (int)(k - i * 32) : 32;
        for (int j = 0; j < count; j++) {
            y[i * 32 + j] = (float)x[i].qs[j] * d;
        }
    }
}

// ============================================================================
// 2. Q4_0: 32 int4 nibbles + 1 FP16 scale (18 bytes / 32 elements)
// ============================================================================

void quantizeRowQ4_0(const float* x, void* vy, int64_t k) {
    if (!x || !vy || k <= 0) return;
    int64_t nb = (k + 31) / 32;
    RmdlBlockQ4_0* y = (RmdlBlockQ4_0*)vy;
    for (int64_t i = 0; i < nb; i++) {
        float amax = 0.0f;
        float max_val = 0.0f;
        const float* src = x + i * 32;
        int count = (k - i * 32 < 32) ? (int)(k - i * 32) : 32;
        for (int j = 0; j < count; j++) {
            float v = fabsf(src[j]);
            if (v > amax) { amax = v; max_val = src[j]; }
        }
        const float d = max_val / -8.0f;
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        y[i].d = rmdlFloatToFp16(d);
        for (int j = 0; j < 16; j++) {
            int idx0 = j;
            int idx1 = j + 16;
            float x0 = (idx0 < count) ? src[idx0] * id : 0.0f;
            float x1 = (idx1 < count) ? src[idx1] * id : 0.0f;
            int q0 = (int)(x0 + 8.5f);
            int q1 = (int)(x1 + 8.5f);
            if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
            if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
            y[i].qs[j] = (uint8_t)(q0 | (q1 << 4));
        }
    }
}


void dequantizeRowQ4_0(const RmdlBlockQ4_0* x, float* y, int64_t k) {
    if (!x || !y || k <= 0) return;
    int64_t nb = (k + 31) / 32;
    for (int64_t i = 0; i < nb; i++) {
        float d = rmdlFp16ToFloat(x[i].d);
        for (int j = 0; j < 16; j++) {
            int64_t idx0 = i * 32 + j;
            int64_t idx1 = i * 32 + j + 16;
            int q0 = (int)(x[i].qs[j] & 0x0F) - 8;
            int q1 = (int)(x[i].qs[j] >> 4) - 8;
            if (idx0 < k) y[idx0] = (float)q0 * d;
            if (idx1 < k) y[idx1] = (float)q1 * d;
        }
    }
}

// ============================================================================
// 3. Q3_0: 32 3-bit weights + 1 FP16 scale (14 bytes / 32 elements)
// ============================================================================

void quantizeRowQ3_0(const float* x, void* vy, int64_t k) {
    if (!x || !vy || k <= 0) return;
    int64_t nb = (k + 31) / 32;
    RmdlBlockQ3_0* y = (RmdlBlockQ3_0*)vy;
    static const float lut3[8] = { -3.5f, -2.5f, -1.5f, -0.5f, 0.5f, 1.5f, 2.5f, 3.5f };
    static const float alphas[5] = { 0.85f, 1.0f, 1.15f, 1.30f, 1.50f };

    for (int64_t i = 0; i < nb; i++) {
        const float* src = x + i * 32;
        int count = (k - i * 32 < 32) ? (int)(k - i * 32) : 32;
        float sumAbs = 0.0f;
        float amax = 0.0f;
        for (int j = 0; j < count; j++) {
            float av = fabsf(src[j]);
            sumAbs += av;
            if (av > amax) amax = av;
        }
        float baseD = (count > 0) ? (sumAbs / ((float)count * 1.85f)) : 0.0f;
        float dMax = (amax > 1e-12f) ? (amax / 3.5f) : baseD;

        float bestD = baseD;
        float bestErr = 1e30f;
        for (int a = 0; a < 6; a++) {
            float candD = (a < 5) ? (baseD * alphas[a]) : dMax;
            if (candD < 1e-12f) candD = 1e-6f;
            float invD = 1.0f / candD;
            float err = 0.0f;
            for (int j = 0; j < count; j++) {
                int q = (int)roundf(src[j] * invD + 3.5f);
                if (q < 0) q = 0; else if (q > 7) q = 7;
                float diff = src[j] - lut3[q] * candD;
                err += diff * diff;
            }
            if (err < bestErr) {
                bestErr = err;
                bestD = candD;
            }
        }

        y[i].d = rmdlFloatToFp16(bestD);
        float actualD = rmdlFp16ToFloat(y[i].d);
        float invD = (actualD > 1e-12f) ? (1.0f / actualD) : 0.0f;
        for (int g = 0; g < 4; g++) {
            uint8_t q[8];
            for (int p = 0; p < 8; p++) {
                int idx = g * 8 + p;
                float val = (idx < count) ? src[idx] * invD : 0.0f;
                int qval = (int)roundf(val + 3.5f);
                if (qval < 0) qval = 0; else if (qval > 7) qval = 7;
                q[p] = (uint8_t)qval;
            }
            y[i].qs[g * 3 + 0] = (uint8_t)(q[0] | (q[1] << 3) | ((q[2] & 3) << 6));
            y[i].qs[g * 3 + 1] = (uint8_t)(((q[2] >> 2) & 1) | (q[3] << 1) | (q[4] << 4) | ((q[5] & 1) << 7));
            y[i].qs[g * 3 + 2] = (uint8_t)(((q[5] >> 1) & 3) | (q[6] << 2) | (q[7] << 5));
        }
    }
}

void dequantizeRowQ3_0(const RmdlBlockQ3_0* x, float* y, int64_t k) {
    if (!x || !y || k <= 0) return;
    int64_t nb = (k + 31) / 32;
    static const float lut3[8] = { -3.5f, -2.5f, -1.5f, -0.5f, 0.5f, 1.5f, 2.5f, 3.5f };
    for (int64_t i = 0; i < nb; i++) {
        float d = rmdlFp16ToFloat(x[i].d);
        for (int g = 0; g < 4; g++) {
            uint8_t b0 = x[i].qs[g * 3 + 0];
            uint8_t b1 = x[i].qs[g * 3 + 1];
            uint8_t b2 = x[i].qs[g * 3 + 2];
            int q[8];
            q[0] = b0 & 7;
            q[1] = (b0 >> 3) & 7;
            q[2] = (b0 >> 6) | ((b1 & 1) << 2);
            q[3] = (b1 >> 1) & 7;
            q[4] = (b1 >> 4) & 7;
            q[5] = (b1 >> 7) | ((b2 & 3) << 1);
            q[6] = (b2 >> 2) & 7;
            q[7] = (b2 >> 5) & 7;
            for (int p = 0; p < 8; p++) {
                int64_t idx = i * 32 + g * 8 + p;
                if (idx < k) y[idx] = lut3[q[p]] * d;
            }
        }
    }
}

// ============================================================================
// 4. Q2_0: 32 2-bit weights + 1 FP16 scale (10 bytes / 32 elements)
// ============================================================================

void quantizeRowQ2_0(const float* x, void* vy, int64_t k) {
    if (!x || !vy || k <= 0) return;
    int64_t nb = (k + 31) / 32;
    RmdlBlockQ2_0* y = (RmdlBlockQ2_0*)vy;
    static const float lut[4] = { -1.5f, -0.5f, 0.5f, 1.5f };
    static const float alphas[5] = { 0.85f, 1.0f, 1.15f, 1.30f, 1.50f };

    for (int64_t i = 0; i < nb; i++) {
        const float* src = x + i * 32;
        int count = (k - i * 32 < 32) ? (int)(k - i * 32) : 32;
        float sumAbs = 0.0f;
        for (int j = 0; j < count; j++) sumAbs += fabsf(src[j]);
        float baseD = (count > 0) ? (sumAbs / (float)count) : 0.0f;

        // Optimal L2 scale search across candidate multipliers
        float bestD = baseD;
        float bestErr = 1e30f;
        for (int a = 0; a < 5; a++) {
            float candD = baseD * alphas[a];
            if (candD < 1e-12f) candD = 1e-6f;
            float invD = 1.0f / candD;
            float err = 0.0f;
            for (int j = 0; j < count; j++) {
                int q = (int)roundf(src[j] * invD + 1.5f);
                if (q < 0) q = 0; else if (q > 3) q = 3;
                float diff = src[j] - lut[q] * candD;
                err += diff * diff;
            }
            if (err < bestErr) {
                bestErr = err;
                bestD = candD;
            }
        }

        y[i].d = rmdlFloatToFp16(bestD);
        float invD = (bestD > 1e-12f) ? (1.0f / bestD) : 0.0f;
        for (int j = 0; j < 8; j++) {
            uint8_t b = 0;
            for (int p = 0; p < 4; p++) {
                int idx = j * 4 + p;
                float val = (idx < count) ? src[idx] * invD : 0.0f;
                int q = (int)roundf(val + 1.5f);
                if (q < 0) q = 0; else if (q > 3) q = 3;
                b |= (uint8_t)(q << (p * 2));
            }
            y[i].qs[j] = b;
        }
    }
}

void dequantizeRowQ2_0(const RmdlBlockQ2_0* x, float* y, int64_t k) {
    if (!x || !y || k <= 0) return;
    int64_t nb = (k + 31) / 32;
    static const float lut[4] = { -1.5f, -0.5f, 0.5f, 1.5f };
    static const float kQ2Gain = 1.0f;
    for (int64_t i = 0; i < nb; i++) {
        float d = rmdlFp16ToFloat(x[i].d) * kQ2Gain;
        for (int j = 0; j < 8; j++) {
            uint8_t b = x[i].qs[j];
            for (int p = 0; p < 4; p++) {
                int64_t idx = i * 32 + j * 4 + p;
                if (idx < k) y[idx] = lut[(b >> (p * 2)) & 3] * d;
            }
        }
    }
}

// ============================================================================
// 4b. Q1_58_0: BitNet b1.58 Ternary {-1, 0, +1} (10 bytes / 32 elements)
// ============================================================================

void quantizeRowQ1_58_0(const float* x, void* vy, int64_t k) {
    if (!x || !vy || k <= 0) return;
    int64_t nb = (k + 31) / 32;
    RmdlBlockQ1_58_0* y = (RmdlBlockQ1_58_0*)vy;
    static const float alphas[5] = { 0.35f, 0.45f, 0.55f, 0.65f, 0.75f };

    for (int64_t i = 0; i < nb; i++) {
        const float* src = x + i * 32;
        int count = (k - i * 32 < 32) ? (int)(k - i * 32) : 32;
        float sumAbs = 0.0f;
        for (int j = 0; j < count; j++) sumAbs += fabsf(src[j]);
        float meanAbs = (count > 0) ? (sumAbs / (float)count) : 0.0f;

        float bestD = meanAbs;
        float bestTau = 0.5f * meanAbs;
        float bestErr = 1e30f;

        for (int a = 0; a < 5; a++) {
            float tau = meanAbs * alphas[a];
            float activeSum = 0.0f;
            int activeCount = 0;
            for (int j = 0; j < count; j++) {
                float av = fabsf(src[j]);
                if (av >= tau) {
                    activeSum += av;
                    activeCount++;
                }
            }
            float candD = (activeCount > 0) ? (activeSum / (float)activeCount) : meanAbs;
            if (candD < 1e-12f) candD = 1e-6f;

            float err = 0.0f;
            for (int j = 0; j < count; j++) {
                float val = src[j];
                float recon = 0.0f;
                if (val >= tau) recon = candD;
                else if (val <= -tau) recon = -candD;
                float diff = val - recon;
                err += diff * diff;
            }
            if (err < bestErr) {
                bestErr = err;
                bestD = candD;
                bestTau = tau;
            }
        }

        y[i].d = rmdlFloatToFp16(bestD);
        for (int j = 0; j < 8; j++) {
            uint8_t b = 0;
            for (int p = 0; p < 4; p++) {
                int idx = j * 4 + p;
                uint8_t code = 0;
                if (idx < count) {
                    float val = src[idx];
                    if (val >= bestTau) code = 1;
                    else if (val <= -bestTau) code = 2;
                }
                b |= (uint8_t)(code << (p * 2));
            }
            y[i].qs[j] = b;
        }
    }
}

void dequantizeRowQ1_58_0(const RmdlBlockQ1_58_0* x, float* y, int64_t k) {
    if (!x || !y || k <= 0) return;
    int64_t nb = (k + 31) / 32;
    static const float lut[4] = { 0.0f, 1.0f, -1.0f, 0.0f };
    for (int64_t i = 0; i < nb; i++) {
        float d = rmdlFp16ToFloat(x[i].d);
        for (int j = 0; j < 8; j++) {
            uint8_t b = x[i].qs[j];
            for (int p = 0; p < 4; p++) {
                int64_t idx = i * 32 + j * 4 + p;
                if (idx < k) y[idx] = lut[(b >> (p * 2)) & 3] * d;
            }
        }
    }
}

// ============================================================================
// 4. Q1_0: 32 1-bit weights + 1 FP16 scale (6 bytes / 32 elements)
// ============================================================================

void quantizeRowQ1_0(const float* x, void* vy, int64_t k) {
    if (!x || !vy || k <= 0) return;
    int64_t nb = (k + 31) / 32;
    RmdlBlockQ1_0* y = (RmdlBlockQ1_0*)vy;
    static const float alphas[8] = { 0.50f, 0.65f, 0.75f, 0.85f, 1.0f, 1.15f, 1.30f, 1.50f };

    for (int64_t i = 0; i < nb; i++) {
        const float* src = x + i * 32;
        int count = (k - i * 32 < 32) ? (int)(k - i * 32) : 32;
        float sumAbs = 0.0f;
        for (int j = 0; j < count; j++) sumAbs += fabsf(src[j]);
        float meanD = (count > 0) ? (sumAbs / (float)count) : 0.0f;

        // Optimal scale candidate search
        float bestD = meanD;
        float bestErr = 1e30f;
        for (int a = 0; a < 8; a++) {
            float candD = meanD * alphas[a];
            float err = 0.0f;
            for (int j = 0; j < count; j++) {
                float recon = (src[j] >= 0.0f) ? candD : -candD;
                float diff = src[j] - recon;
                err += diff * diff;
            }
            if (err < bestErr) {
                bestErr = err;
                bestD = candD;
            }
        }

        y[i].d = rmdlFloatToFp16(bestD);
        for (int j = 0; j < 4; j++) {
            uint8_t b = 0;
            for (int bit = 0; bit < 8; bit++) {
                int idx = j * 8 + bit;
                if (idx < count && src[idx] >= 0.0f) b |= (uint8_t)(1 << bit);
            }
            y[i].qs[j] = b;
        }
    }
}

void dequantizeRowQ1_0(const RmdlBlockQ1_0* x, float* y, int64_t k) {
    if (!x || !y || k <= 0) return;
    static const float kQ1Gain = 1.0f;
    int64_t nb = (k + 31) / 32;
    for (int64_t i = 0; i < nb; i++) {
        float d = rmdlFp16ToFloat(x[i].d) * kQ1Gain;
        for (int j = 0; j < 4; j++) {
            uint8_t b = x[i].qs[j];
            for (int bit = 0; bit < 8; bit++) {
                int64_t idx = i * 32 + j * 8 + bit;
                if (idx < k) y[idx] = (b & (1 << bit)) ? d : -d;
            }
        }
    }
}

// ============================================================================
// 5. Q05_0: 64 weights @ 0.5 bpw + 1 FP16 scale (6 bytes / 64 elements)
// ============================================================================

void quantizeRowQ05_0(const float* x, void* vy, int64_t k) {
    if (!x || !vy || k <= 0) return;
    int64_t nb = (k + 63) / 64;
    RmdlBlockQ05_0* y = (RmdlBlockQ05_0*)vy;
    for (int64_t i = 0; i < nb; i++) {
        float sumAbs = 0.0f;
        const float* src = x + i * 64;
        int count = (k - i * 64 < 64) ? (int)(k - i * 64) : 64;
        for (int j = 0; j < 4; j++) {
            uint8_t b = 0;
            for (int bit = 0; bit < 8; bit++) {
                int pidx = (j * 8 + bit) * 2;
                float psum = 0.0f;
                if (pidx < count) psum += src[pidx];
                if (pidx + 1 < count) psum += src[pidx + 1];
                sumAbs += fabsf(psum);
                if (psum >= 0.0f) b |= (uint8_t)(1 << bit);
            }
            y[i].qs[j] = b;
        }
        y[i].d = rmdlFloatToFp16((count > 0) ? (sumAbs / (float)count) : 0.0f);
    }
}

void dequantizeRowQ05_0(const RmdlBlockQ05_0* x, float* y, int64_t k) {
    if (!x || !y || k <= 0) return;
    int64_t nb = (k + 63) / 64;
    for (int64_t i = 0; i < nb; i++) {
        float d = rmdlFp16ToFloat(x[i].d);
        for (int j = 0; j < 4; j++) {
            uint8_t b = x[i].qs[j];
            for (int bit = 0; bit < 8; bit++) {
                int64_t pidx = i * 64 + (j * 8 + bit) * 2;
                float val = (b & (1 << bit)) ? d : -d;
                if (pidx < k) y[pidx] = val;
                if (pidx + 1 < k) y[pidx + 1] = val;
            }
        }
    }
}

// ============================================================================
// 6. Q025_0: 128 weights @ 0.25 bpw + 1 FP16 scale (6 bytes / 128 elements)
// ============================================================================

void quantizeRowQ025_0(const float* x, void* vy, int64_t k) {
    if (!x || !vy || k <= 0) return;
    int64_t nb = (k + 127) / 128;
    RmdlBlockQ025_0* y = (RmdlBlockQ025_0*)vy;
    for (int64_t i = 0; i < nb; i++) {
        float sumAbs = 0.0f;
        const float* src = x + i * 128;
        int count = (k - i * 128 < 128) ? (int)(k - i * 128) : 128;
        for (int j = 0; j < 4; j++) {
            uint8_t b = 0;
            for (int bit = 0; bit < 8; bit++) {
                int qidx = (j * 8 + bit) * 4;
                float qsum = 0.0f;
                for (int g = 0; g < 4 && qidx + g < count; g++) qsum += src[qidx + g];
                sumAbs += fabsf(qsum);
                if (qsum >= 0.0f) b |= (uint8_t)(1 << bit);
            }
            y[i].qs[j] = b;
        }
        y[i].d = rmdlFloatToFp16((count > 0) ? (sumAbs / (float)count) : 0.0f);
    }
}

void dequantizeRowQ025_0(const RmdlBlockQ025_0* x, float* y, int64_t k) {
    if (!x || !y || k <= 0) return;
    int64_t nb = (k + 127) / 128;
    for (int64_t i = 0; i < nb; i++) {
        float d = rmdlFp16ToFloat(x[i].d);
        for (int j = 0; j < 4; j++) {
            uint8_t b = x[i].qs[j];
            for (int bit = 0; bit < 8; bit++) {
                int64_t qidx = i * 128 + (j * 8 + bit) * 4;
                float val = (b & (1 << bit)) ? d : -d;
                for (int g = 0; g < 4 && qidx + g < k; g++) y[qidx + g] = val;
            }
        }
    }
}

// ============================================================================
// 7. Unified Block Quantization Dispatch
// ============================================================================

void quantizeRowBlock(uint32_t flags, const float* src, void* dst, int64_t k) {
    if (flags & RMDL_FLAG_Q8_0) {
        quantizeRowQ8_0(src, dst, k);
    } else if (flags & RMDL_FLAG_Q4_0) {
        quantizeRowQ4_0(src, dst, k);
    } else if (flags & RMDL_FLAG_Q3_0) {
        quantizeRowQ3_0(src, dst, k);
    } else if (flags & RMDL_FLAG_Q2_0) {
        quantizeRowQ2_0(src, dst, k);
    } else if (flags & RMDL_FLAG_Q1_58_0) {
        quantizeRowQ1_58_0(src, dst, k);
    } else if (flags & RMDL_FLAG_Q1_0) {
        quantizeRowQ1_0(src, dst, k);
    } else if (flags & RMDL_FLAG_Q05_0) {
        quantizeRowQ05_0(src, dst, k);
    } else if (flags & RMDL_FLAG_Q025_0) {
        quantizeRowQ025_0(src, dst, k);
    }
}

void dequantizeRowBlock(uint32_t flags, const void* src, float* dst, int64_t k) {
    if (flags & RMDL_FLAG_Q8_0) {
        dequantizeRowQ8_0((const RmdlBlockQ8_0*)src, dst, k);
    } else if (flags & RMDL_FLAG_Q4_0) {
        dequantizeRowQ4_0((const RmdlBlockQ4_0*)src, dst, k);
    } else if (flags & RMDL_FLAG_Q3_0) {
        dequantizeRowQ3_0((const RmdlBlockQ3_0*)src, dst, k);
    } else if (flags & RMDL_FLAG_Q2_0) {
        dequantizeRowQ2_0((const RmdlBlockQ2_0*)src, dst, k);
    } else if (flags & RMDL_FLAG_Q1_58_0) {
        dequantizeRowQ1_58_0((const RmdlBlockQ1_58_0*)src, dst, k);
    } else if (flags & RMDL_FLAG_Q1_0) {
        dequantizeRowQ1_0((const RmdlBlockQ1_0*)src, dst, k);
    } else if (flags & RMDL_FLAG_Q05_0) {
        dequantizeRowQ05_0((const RmdlBlockQ05_0*)src, dst, k);
    } else if (flags & RMDL_FLAG_Q025_0) {
        dequantizeRowQ025_0((const RmdlBlockQ025_0*)src, dst, k);
    }
}

// ============================================================================
// 9. FP8 (E4M3 & E5M2) SOTA Floating-Point 8-Bit Precision
// ============================================================================

uint8_t floatToFp8E4M3(float val) {
    if (isnan(val)) return 0x7F; // standard NaN
    uint32_t fBits;
    memcpy(&fBits, &val, 4);
    uint32_t sign = (fBits >> 31) & 1;
    uint32_t exp = (fBits >> 23) & 0xFF;
    uint32_t frac = fBits & 0x7FFFFF;

    if (exp == 0 && frac == 0) {
        return (uint8_t)(sign << 7);
    }
    int realExp = (int)exp - 127;
    if (realExp < -6) {
        int shift = -6 - realExp;
        if (shift > 4) return (uint8_t)(sign << 7);
        uint32_t mant = (1 << 3) | (frac >> 20);
        mant = mant >> shift;
        return (uint8_t)((sign << 7) | (mant & 0x07));
    }
    if (realExp > 8) {
        return (uint8_t)((sign << 7) | (15 << 3) | 6); // Clamp to max finite (448.0)
    }
    uint32_t e8 = (uint32_t)(realExp + 7);
    uint32_t m8 = (frac >> 20) & 0x07;
    if ((frac >> 19) & 1) {
        m8++;
        if (m8 > 7) {
            m8 = 0;
            e8++;
            if (e8 > 15 || (e8 == 15 && m8 > 6)) {
                e8 = 15; m8 = 6;
            }
        }
    }
    return (uint8_t)((sign << 7) | ((e8 & 0x0F) << 3) | (m8 & 0x07));
}

float fp8E4M3ToFloat(uint8_t b) {
    uint32_t sign = (b >> 7) & 1;
    uint32_t e = (b >> 3) & 0x0F;
    uint32_t m = b & 0x07;

    if (e == 15 && m == 7) {
        return NAN;
    }
    float s = sign ? -1.0f : 1.0f;
    if (e == 0) {
        if (m == 0) return sign ? -0.0f : 0.0f;
        return s * ldexpf((float)m / 8.0f, -6);
    }
    int exp = (int)e - 7;
    return s * ldexpf(1.0f + (float)m / 8.0f, exp);
}

uint8_t floatToFp8E5M2(float val) {
    if (isnan(val)) return 0x7E;
    if (isinf(val)) return val < 0.0f ? 0xFC : 0x7C;
    uint32_t fBits;
    memcpy(&fBits, &val, 4);
    uint32_t sign = (fBits >> 31) & 1;
    uint32_t exp = (fBits >> 23) & 0xFF;
    uint32_t frac = fBits & 0x7FFFFF;

    if (exp == 0 && frac == 0) return (uint8_t)(sign << 7);
    int realExp = (int)exp - 127;
    if (realExp < -14) {
        int shift = -14 - realExp;
        if (shift > 3) return (uint8_t)(sign << 7);
        uint32_t mant = (1 << 2) | (frac >> 21);
        mant = mant >> shift;
        return (uint8_t)((sign << 7) | (mant & 0x03));
    }
    if (realExp > 15) {
        return (uint8_t)((sign << 7) | (30 << 2) | 3); // Clamp to max finite (57344.0)
    }
    uint32_t e8 = (uint32_t)(realExp + 15);
    uint32_t m8 = (frac >> 21) & 0x03;
    if ((frac >> 20) & 1) {
        m8++;
        if (m8 > 3) {
            m8 = 0;
            e8++;
            if (e8 > 30) { e8 = 30; m8 = 3; }
        }
    }
    return (uint8_t)((sign << 7) | ((e8 & 0x1F) << 2) | (m8 & 0x03));
}

float fp8E5M2ToFloat(uint8_t b) {
    uint32_t sign = (b >> 7) & 1;
    uint32_t e = (b >> 2) & 0x1F;
    uint32_t m = b & 0x03;

    if (e == 31) {
        uint32_t infBits = (sign << 31) | 0x7F800000;
        if (m != 0) infBits |= 0x00400000;
        float res;
        memcpy(&res, &infBits, sizeof(res));
        return res;
    }
    float s = sign ? -1.0f : 1.0f;
    if (e == 0) {
        if (m == 0) return sign ? -0.0f : 0.0f;
        return s * ldexpf((float)m / 4.0f, -14);
    }
    int exp = (int)e - 15;
    return s * ldexpf(1.0f + (float)m / 4.0f, exp);
}

void quantizeRowFp8E4M3(const float* x, uint8_t* y, int64_t k) {
    if (!x || !y || k <= 0) return;
    for (int64_t i = 0; i < k; i++) {
        y[i] = floatToFp8E4M3(x[i]);
    }
}

void dequantizeRowFp8E4M3(const uint8_t* x, float* y, int64_t k) {
    if (!x || !y || k <= 0) return;
    for (int64_t i = 0; i < k; i++) {
        y[i] = fp8E4M3ToFloat(x[i]);
    }
}

void quantizeRowFp8E5M2(const float* x, uint8_t* y, int64_t k) {
    if (!x || !y || k <= 0) return;
    for (int64_t i = 0; i < k; i++) {
        y[i] = floatToFp8E5M2(x[i]);
    }
}

void dequantizeRowFp8E5M2(const uint8_t* x, float* y, int64_t k) {
    if (!x || !y || k <= 0) return;
    for (int64_t i = 0; i < k; i++) {
        y[i] = fp8E5M2ToFloat(x[i]);
    }
}
