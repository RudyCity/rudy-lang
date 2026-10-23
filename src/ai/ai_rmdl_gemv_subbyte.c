#include "rudy/ai/ai_rmdl_gemv.h"
#include "rudy/ai/ai_model_format.h"
#include "rudy/ai/ai_quant_pack.h"
#include "rudy/core/object.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_OPENMP)
#include <omp.h>
#endif

#if ((defined(__AVX2__) || defined(__AVX__)) || (defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))))
#include <immintrin.h>
#define RUDY_HAS_AVX2 1
#endif

#if defined(RUDY_HAS_AVX2)
static inline float rmdlFastFp16ToFloatSub(uint16_t h) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)h)));
}
static inline __m256 mul_sum_i8_pairs_float_avx2_sub(const __m256i x, const __m256i y) {
    const __m256i ax = _mm256_sign_epi8(x, x);
    const __m256i sy = _mm256_sign_epi8(y, x);
    const __m256i dot = _mm256_maddubs_epi16(ax, sy);
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i summed_pairs = _mm256_madd_epi16(ones, dot);
    return _mm256_cvtepi32_ps(summed_pairs);
}
static inline void unpack_q3_0_32(const uint8_t* qs, int8_t* out) {
    for (int g = 0; g < 4; g++) {
        uint8_t b0 = qs[g * 3 + 0], b1 = qs[g * 3 + 1], b2 = qs[g * 3 + 2];
        out[g * 8 + 0] = (int8_t)(2 * (b0 & 7) - 7);
        out[g * 8 + 1] = (int8_t)(2 * ((b0 >> 3) & 7) - 7);
        out[g * 8 + 2] = (int8_t)(2 * ((b0 >> 6) | ((b1 & 1) << 2)) - 7);
        out[g * 8 + 3] = (int8_t)(2 * ((b1 >> 1) & 7) - 7);
        out[g * 8 + 4] = (int8_t)(2 * ((b1 >> 4) & 7) - 7);
        out[g * 8 + 5] = (int8_t)(2 * ((b1 >> 7) | ((b2 & 3) << 1)) - 7);
        out[g * 8 + 6] = (int8_t)(2 * ((b2 >> 2) & 7) - 7);
        out[g * 8 + 7] = (int8_t)(2 * ((b2 >> 5) & 7) - 7);
    }
}
#else
static inline float rmdlFastFp16ToFloatSub(uint16_t h) {
    return rmdlFp16ToFloat(h);
}
#endif
#define fp16ToFp32ValSub rmdlFastFp16ToFloatSub

void rmdlGemvQ3_0(const float* x, const void* weightBlocks, float* y, int64_t inDim, int64_t outDim) {
    if (!x || !weightBlocks || !y || inDim <= 0 || outDim <= 0) return;
    int64_t nb = inDim / 32;
    if (nb <= 0) return;
#if defined(RUDY_HAS_AVX2)
    RmdlBlockQ8_0 stack_q8_x[512];
    RmdlBlockQ8_0* q8_x = (nb <= 512) ? stack_q8_x : (RmdlBlockQ8_0*)malloc((size_t)nb * sizeof(RmdlBlockQ8_0));
    if (!q8_x) return;
    quantizeRowQ8_0(x, q8_x, inDim);
    float stack_dx[512];
    float* d_x = (nb <= 512) ? stack_dx : (float*)malloc((size_t)nb * sizeof(float));
    if (!d_x) { if (q8_x != stack_q8_x) free(q8_x); return; }
    for (int64_t b = 0; b < nb; b++) d_x[b] = rmdlFastFp16ToFloatSub(q8_x[b].d) * 0.5f;

    const RmdlBlockQ3_0* wBlocks = (const RmdlBlockQ3_0*)weightBlocks;
#if defined(_OPENMP)
    long nRows = (long)outDim; long j;
#pragma omp parallel for schedule(static)
    for (j = 0; j < nRows - 1; j += 2) {
#else
    for (int64_t j = 0; j < outDim - 1; j += 2) {
#endif
        const RmdlBlockQ3_0* row0 = wBlocks + (int64_t)j * nb;
        const RmdlBlockQ3_0* row1 = wBlocks + (int64_t)(j + 1) * nb;
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        int8_t qw0_buf[32], qw1_buf[32];
        for (int64_t b = 0; b < nb; b++) {
            float dx = d_x[b];
            float d0 = rmdlFastFp16ToFloatSub(row0[b].d) * dx, d1 = rmdlFastFp16ToFloatSub(row1[b].d) * dx;
            unpack_q3_0_32(row0[b].qs, qw0_buf);
            unpack_q3_0_32(row1[b].qs, qw1_buf);
            __m256i qw0 = _mm256_loadu_si256((const __m256i*)qw0_buf);
            __m256i qw1 = _mm256_loadu_si256((const __m256i*)qw1_buf);
            __m256i qx  = _mm256_loadu_si256((const __m256i*)q8_x[b].qs);
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), mul_sum_i8_pairs_float_avx2_sub(qw0, qx), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), mul_sum_i8_pairs_float_avx2_sub(qw1, qx), acc1);
        }
        __m128 h0 = _mm_add_ps(_mm256_castps256_ps128(acc0), _mm256_extractf128_ps(acc0, 1)); h0 = _mm_hadd_ps(h0, h0); y[j] = _mm_cvtss_f32(_mm_hadd_ps(h0, h0));
        __m128 h1 = _mm_add_ps(_mm256_castps256_ps128(acc1), _mm256_extractf128_ps(acc1, 1)); h1 = _mm_hadd_ps(h1, h1); y[j + 1] = _mm_cvtss_f32(_mm_hadd_ps(h1, h1));
    }
    if (outDim & 1) {
        int64_t lastJ = outDim - 1;
        const RmdlBlockQ3_0* row = wBlocks + lastJ * nb;
        __m256 acc = _mm256_setzero_ps(); int8_t qw_buf[32];
        for (int64_t b = 0; b < nb; b++) {
            float d = rmdlFastFp16ToFloatSub(row[b].d) * d_x[b];
            unpack_q3_0_32(row[b].qs, qw_buf);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d), mul_sum_i8_pairs_float_avx2_sub(_mm256_loadu_si256((const __m256i*)qw_buf), _mm256_loadu_si256((const __m256i*)q8_x[b].qs)), acc);
        }
        __m128 h = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1)); h = _mm_hadd_ps(h, h); y[lastJ] = _mm_cvtss_f32(_mm_hadd_ps(h, h));
    }
    if (d_x != stack_dx) free(d_x);
    if (q8_x != stack_q8_x) free(q8_x);
#else
    const RmdlBlockQ3_0* wBlocks = (const RmdlBlockQ3_0*)weightBlocks;
    static const float lut3[8] = { -3.5f, -2.5f, -1.5f, -0.5f, 0.5f, 1.5f, 2.5f, 3.5f };
    for (int64_t j = 0; j < outDim; j++) {
        const RmdlBlockQ3_0* row = wBlocks + j * nb; float total = 0.0f;
        for (int64_t b = 0; b < nb; b++) {
            float d = fp16ToFp32ValSub(row[b].d); const float* px = x + b * 32; float bdot = 0.0f;
            for (int g = 0; g < 4; g++) {
                uint8_t b0 = row[b].qs[g * 3], b1 = row[b].qs[g * 3 + 1], b2 = row[b].qs[g * 3 + 2]; const float* p = px + g * 8;
                bdot += p[0] * lut3[b0 & 7] + p[1] * lut3[(b0 >> 3) & 7] + p[2] * lut3[(b0 >> 6) | ((b1 & 1) << 2)] +
                        p[3] * lut3[(b1 >> 1) & 7] + p[4] * lut3[(b1 >> 4) & 7] + p[5] * lut3[(b1 >> 7) | ((b2 & 3) << 1)] +
                        p[6] * lut3[(b2 >> 2) & 7] + p[7] * lut3[(b2 >> 5) & 7];
            }
            total += bdot * d;
        }
        y[j] = total;
    }
#endif
}

void rmdlGemvQ2_0(const float* x, const void* weightBlocks, float* y, int64_t inDim, int64_t outDim) {
    if (!x || !weightBlocks || !y || inDim <= 0 || outDim <= 0) return;
    int64_t nb = inDim / 32; const RmdlBlockQ2_0* wBlocks = (const RmdlBlockQ2_0*)weightBlocks;
    static const float lut[4] = { -1.5f, -0.5f, 0.5f, 1.5f };
#if defined(_OPENMP)
    long nRows = (long)outDim; long j;
#pragma omp parallel for schedule(static)
    for (j = 0; j < nRows; j++) {
#else
    for (int64_t j = 0; j < outDim; j++) {
#endif
        const RmdlBlockQ2_0* row = wBlocks + (int64_t)j * nb; float total = 0.0f;
        for (int64_t b = 0; b < nb; b++) {
            float d = fp16ToFp32ValSub(row[b].d), bdot = 0.0f; const float* px = x + b * 32;
            for (int k = 0; k < 8; k++) {
                uint8_t byte = row[b].qs[k];
                bdot += px[k * 4] * lut[byte & 3] + px[k * 4 + 1] * lut[(byte >> 2) & 3] +
                        px[k * 4 + 2] * lut[(byte >> 4) & 3] + px[k * 4 + 3] * lut[(byte >> 6) & 3];
            }
            total += bdot * d;
        }
        y[j] = total;
    }
}

void rmdlGemvQ1_58_0(const float* x, const void* weightBlocks, float* y, int64_t inDim, int64_t outDim) {
    if (!x || !weightBlocks || !y || inDim <= 0 || outDim <= 0) return;
    int64_t nb = inDim / 32; const RmdlBlockQ1_58_0* wBlocks = (const RmdlBlockQ1_58_0*)weightBlocks;
#if defined(_OPENMP)
    long nRows = (long)outDim; long j;
#pragma omp parallel for schedule(static)
    for (j = 0; j < nRows; j++) {
#else
    for (int64_t j = 0; j < outDim; j++) {
#endif
        const RmdlBlockQ1_58_0* row = wBlocks + (int64_t)j * nb; float total = 0.0f;
        for (int64_t b = 0; b < nb; b++) {
            float d = fp16ToFp32ValSub(row[b].d), bdot = 0.0f; const float* px = x + b * 32;
            for (int k = 0; k < 8; k++) {
                uint8_t byte = row[b].qs[k]; if (!byte) continue;
                const float* p = px + k * 4;
                uint8_t c0 = byte & 3, c1 = (byte >> 2) & 3, c2 = (byte >> 4) & 3, c3 = (byte >> 6) & 3;
                if (c0 == 1) bdot += p[0]; else if (c0 == 2) bdot -= p[0];
                if (c1 == 1) bdot += p[1]; else if (c1 == 2) bdot -= p[1];
                if (c2 == 1) bdot += p[2]; else if (c2 == 2) bdot -= p[2];
                if (c3 == 1) bdot += p[3]; else if (c3 == 2) bdot -= p[3];
            }
            total += bdot * d;
        }
        y[j] = total;
    }
}

void rmdlGemvQ1_0(const float* x, const void* weightBlocks, float* y, int64_t inDim, int64_t outDim) {
    if (!x || !weightBlocks || !y || inDim <= 0 || outDim <= 0) return;
    int64_t nb = inDim / 32; const RmdlBlockQ1_0* wBlocks = (const RmdlBlockQ1_0*)weightBlocks;
#if defined(_OPENMP)
    long nRows = (long)outDim; long j;
#pragma omp parallel for schedule(static)
    for (j = 0; j < nRows; j++) {
#else
    for (int64_t j = 0; j < outDim; j++) {
#endif
        const RmdlBlockQ1_0* row = wBlocks + (int64_t)j * nb; float total = 0.0f;
        for (int64_t b = 0; b < nb; b++) {
            float d = fp16ToFp32ValSub(row[b].d); const float* px = x + b * 32;
            float sumActive = 0.0f, sumAll = 0.0f;
            for (int k = 0; k < 4; k++) {
                uint8_t byte = row[b].qs[k]; const float* p = px + k * 8;
                sumAll += p[0] + p[1] + p[2] + p[3] + p[4] + p[5] + p[6] + p[7];
                if (byte & 0x01) sumActive += p[0];
                if (byte & 0x02) sumActive += p[1];
                if (byte & 0x04) sumActive += p[2];
                if (byte & 0x08) sumActive += p[3];
                if (byte & 0x10) sumActive += p[4];
                if (byte & 0x20) sumActive += p[5];
                if (byte & 0x40) sumActive += p[6];
                if (byte & 0x80) sumActive += p[7];
            }
            total += (2.0f * sumActive - sumAll) * d;
        }
        y[j] = total;
    }
}

void rmdlGemvQ05_0(const float* x, const void* weightBlocks, float* y, int64_t inDim, int64_t outDim) {
    if (!x || !weightBlocks || !y || inDim <= 0 || outDim <= 0) return;
    int64_t nb = inDim / 64; const RmdlBlockQ05_0* wBlocks = (const RmdlBlockQ05_0*)weightBlocks;
#if defined(_OPENMP)
    long nRows = (long)outDim; long j;
#pragma omp parallel for schedule(static)
    for (j = 0; j < nRows; j++) {
#else
    for (int64_t j = 0; j < outDim; j++) {
#endif
        const RmdlBlockQ05_0* row = wBlocks + (int64_t)j * nb; float total = 0.0f;
        for (int64_t b = 0; b < nb; b++) {
            float d = fp16ToFp32ValSub(row[b].d); const float* px = x + b * 64;
            float sumActive = 0.0f, sumAll = 0.0f;
            for (int k = 0; k < 4; k++) {
                uint8_t byte = row[b].qs[k];
                for (int bit = 0; bit < 8; bit++) {
                    int pidx = (k * 8 + bit) * 2; float psum = px[pidx] + px[pidx + 1];
                    sumAll += psum; if (byte & (1 << bit)) sumActive += psum;
                }
            }
            total += (2.0f * sumActive - sumAll) * d;
        }
        y[j] = total;
    }
}

void rmdlGemvQ025_0(const float* x, const void* weightBlocks, float* y, int64_t inDim, int64_t outDim) {
    if (!x || !weightBlocks || !y || inDim <= 0 || outDim <= 0) return;
    int64_t nb = inDim / 128; const RmdlBlockQ025_0* wBlocks = (const RmdlBlockQ025_0*)weightBlocks;
#if defined(_OPENMP)
    long nRows = (long)outDim; long j;
#pragma omp parallel for schedule(static)
    for (j = 0; j < nRows; j++) {
#else
    for (int64_t j = 0; j < outDim; j++) {
#endif
        const RmdlBlockQ025_0* row = wBlocks + (int64_t)j * nb; float total = 0.0f;
        for (int64_t b = 0; b < nb; b++) {
            float d = fp16ToFp32ValSub(row[b].d); const float* px = x + b * 128;
            float sumActive = 0.0f, sumAll = 0.0f;
            for (int k = 0; k < 4; k++) {
                uint8_t byte = row[b].qs[k];
                for (int bit = 0; bit < 8; bit++) {
                    int qidx = (k * 8 + bit) * 4; float qsum = px[qidx] + px[qidx + 1] + px[qidx + 2] + px[qidx + 3];
                    sumAll += qsum; if (byte & (1 << bit)) sumActive += qsum;
                }
            }
            total += (2.0f * sumActive - sumAll) * d;
        }
        y[j] = total;
    }
}

void rmdlGemvInt4(const float* x, const uint8_t* raw, float scale,
                  float* y, int64_t inDim, int64_t outDim) {
    int64_t bytesPerRow = (inDim + 1) / 2;
#if defined(_OPENMP)
    long nRows = (long)outDim;
    long j;
#pragma omp parallel for schedule(static)
    for (j = 0; j < nRows; j++) {
#else
    for (int64_t j = 0; j < outDim; j++) {
#endif
        const uint8_t* row = raw + (int64_t)j * bytesPerRow;
        float dot = 0.0f;
        int64_t i = 0;
        for (; i + 1 < inDim; i += 2) {
            uint8_t b = row[i >> 1];
            int q0 = (int)(b & 0x0F); if (q0 >= 8) q0 -= 16;
            int q1 = (int)((b >> 4) & 0x0F); if (q1 >= 8) q1 -= 16;
            dot += x[i] * (float)q0 + x[i + 1] * (float)q1;
        }
        if (i < inDim) {
            uint8_t b = row[i >> 1]; int q0 = (int)(b & 0x0F); if (q0 >= 8) q0 -= 16;
            dot += x[i] * (float)q0;
        }
        y[j] = dot * scale;
    }
}

void rmdlGemvTernary(const float* x, const uint8_t* raw, float scale,
                     float* y, int64_t inDim, int64_t outDim) {
    int64_t bytesPerRow = (inDim + 3) / 4;
#if defined(_OPENMP)
    long nRows = (long)outDim;
    long j;
#pragma omp parallel for schedule(static)
    for (j = 0; j < nRows; j++) {
#else
    for (int64_t j = 0; j < outDim; j++) {
#endif
        const uint8_t* row = raw + (int64_t)j * bytesPerRow; float dot = 0.0f; int64_t i = 0;
        for (; i + 3 < inDim; i += 4) {
            uint8_t b = row[i >> 2];
            for (int p = 0; p < 4; p++) {
                uint8_t code = (b >> (p * 2)) & 0x03;
                if (code == 1) dot += x[i + p]; else if (code == 2) dot -= x[i + p];
            }
        }
        for (; i < inDim; i++) {
            uint8_t code = (row[i >> 2] >> ((i & 3) * 2)) & 0x03;
            if (code == 1) dot += x[i]; else if (code == 2) dot -= x[i];
        }
        y[j] = dot * scale;
    }
}

void rmdlGemvInt2(const float* x, const uint8_t* raw, float scale,
                  float* y, int64_t inDim, int64_t outDim) {
    int64_t bytesPerRow = (inDim + 3) / 4;
#if defined(_OPENMP)
    long nRows = (long)outDim; long j;
#pragma omp parallel for schedule(static)
    for (j = 0; j < nRows; j++) {
#else
    for (int64_t j = 0; j < outDim; j++) {
#endif
        const uint8_t* row = raw + (int64_t)j * bytesPerRow; float dot = 0.0f;
        static const float qTable[4] = { 0.0f, 1.0f, -2.0f, -1.0f }; int64_t i = 0;
        for (; i + 3 < inDim; i += 4) {
            uint8_t b = row[i >> 2];
            dot += x[i] * qTable[b & 3] + x[i + 1] * qTable[(b >> 2) & 3] +
                   x[i + 2] * qTable[(b >> 4) & 3] + x[i + 3] * qTable[(b >> 6) & 3];
        }
        for (; i < inDim; i++) dot += x[i] * qTable[(row[i >> 2] >> ((i & 3) * 2)) & 3];
        y[j] = dot * scale;
    }
}

void rmdlGemvSubBit(const float* x, const uint8_t* raw, float scale,
                    float* y, int64_t inDim, int64_t outDim, uint32_t flags) {
    int wPerBit = rmdlSubBitWeightsPerBit(flags);
    int64_t pooledDim = (inDim + wPerBit - 1) / wPerBit;
    float stack_pool[4096];
    float* x_pool = (pooledDim <= 4096) ? stack_pool : (float*)malloc((size_t)pooledDim * sizeof(float));
    if (!x_pool) return;
    for (int64_t m = 0; m < pooledDim; m++) {
        float sum = 0.0f; int64_t start = m * wPerBit;
        for (int g = 0; g < wPerBit && (start + g) < inDim; g++) sum += x[start + g];
        x_pool[m] = sum;
    }
    rmdlGemv1Bit(x_pool, raw, scale, y, pooledDim, outDim);
    if (x_pool != stack_pool) free(x_pool);
}

void rmdlGemvFp16(const float* x, const uint16_t* raw,
                  float* y, int64_t inDim, int64_t outDim) {
#if defined(_OPENMP)
    long nRows = (long)outDim;
    long j;
#pragma omp parallel for schedule(static)
    for (j = 0; j < nRows; j++) {
#else
    for (int64_t j = 0; j < outDim; j++) {
#endif
        const uint16_t* row = raw + (int64_t)j * inDim;
        float dot = 0.0f;
        for (int64_t i = 0; i < inDim; i++) dot += x[i] * fp16ToFp32ValSub(row[i]);
        y[j] = dot;
    }
}
