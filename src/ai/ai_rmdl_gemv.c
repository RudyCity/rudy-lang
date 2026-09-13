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

#if (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86))
#include <immintrin.h>
#define RUDY_HAS_AVX2 1
#endif

void rmdlRMSNorm(const float* in, const float* weight, float* out, int64_t dim, float eps) {
    if (!in || !out || dim <= 0) return;
    float sumSq = 0.0f;
#if defined(RUDY_HAS_AVX2)
    __m256 vsum = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 8 <= dim; i += 8) {
        __m256 v = _mm256_loadu_ps(in + i);
        vsum = _mm256_fmadd_ps(v, v, vsum);
    }
    __m128 hsum = _mm_add_ps(_mm256_castps256_ps128(vsum), _mm256_extractf128_ps(vsum, 1));
    hsum = _mm_hadd_ps(hsum, hsum); hsum = _mm_hadd_ps(hsum, hsum); sumSq = _mm_cvtss_f32(hsum);
    for (; i < dim; i++) sumSq += in[i] * in[i];
#else
    for (int64_t i = 0; i < dim; i++) sumSq += in[i] * in[i];
#endif

    float invRms = 1.0f / sqrtf((sumSq / (float)dim) + eps);

#if defined(RUDY_HAS_AVX2)
    __m256 vinv = _mm256_set1_ps(invRms);
    i = 0;
    if (weight != NULL) {
        for (; i + 8 <= dim; i += 8) {
            __m256 vin = _mm256_loadu_ps(in + i);
            __m256 vw  = _mm256_loadu_ps(weight + i);
            _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(vin, vinv), vw));
        }
    } else {
        for (; i + 8 <= dim; i += 8) {
            __m256 vin = _mm256_loadu_ps(in + i);
            _mm256_storeu_ps(out + i, _mm256_mul_ps(vin, vinv));
        }
    }
    for (; i < dim; i++) {
        out[i] = in[i] * invRms * (weight ? weight[i] : 1.0f);
    }
#else
    for (int64_t i = 0; i < dim; i++) {
        out[i] = in[i] * invRms * (weight ? weight[i] : 1.0f);
    }
#endif
}

void rmdlApplyRoPE(float* q, float* k, int64_t pos, int64_t headDim, int64_t ropeDim,
                   int32_t nHeads, int32_t nKvHeads, float theta) {
    if (theta <= 0.0f) theta = 10000000.0f;
    if (ropeDim <= 0 || ropeDim > headDim) ropeDim = headDim;
    int64_t half = ropeDim / 2;

    for (int32_t h = 0; h < nHeads; h++) {
        float* qH = q ? q + (h * headDim) : NULL;
        if (!qH) continue;
        for (int64_t ic = 0; ic < half; ic++) {
            float freq = 1.0f / powf(theta, (float)(ic * 2) / (float)ropeDim);
            float cosVal = cosf((float)pos * freq), sinVal = sinf((float)pos * freq);
            float q0 = qH[2 * ic], q1 = qH[2 * ic + 1];
            qH[2 * ic] = q0 * cosVal - q1 * sinVal; qH[2 * ic + 1] = q0 * sinVal + q1 * cosVal;
        }
    }
    if (k && nKvHeads > 0) {
        for (int32_t h = 0; h < nKvHeads; h++) {
            float* kH = k + (h * headDim);
            for (int64_t ic = 0; ic < half; ic++) {
                float freq = 1.0f / powf(theta, (float)(ic * 2) / (float)ropeDim);
                float cosVal = cosf((float)pos * freq), sinVal = sinf((float)pos * freq);
                float k0 = kH[2 * ic], k1 = kH[2 * ic + 1];
                kH[2 * ic] = k0 * cosVal - k1 * sinVal; kH[2 * ic + 1] = k0 * sinVal + k1 * cosVal;
            }
        }
    }
}

static void rmdlGemv1Bit(const float* x, const uint8_t* raw, float scale,
                         float* y, int64_t inDim, int64_t outDim) {
    float Sx = 0.0f;
#if defined(RUDY_HAS_AVX2)
    __m256 vsum = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 8 <= inDim; i += 8) {
        vsum = _mm256_add_ps(vsum, _mm256_loadu_ps(x + i));
    }
    __m128 hsum = _mm_add_ps(_mm256_castps256_ps128(vsum), _mm256_extractf128_ps(vsum, 1));
    hsum = _mm_hadd_ps(hsum, hsum); hsum = _mm_hadd_ps(hsum, hsum); Sx = _mm_cvtss_f32(hsum);
    for (; i < inDim; i++) Sx += x[i];
#else
    for (int64_t i = 0; i < inDim; i++) Sx += x[i];
#endif
    int64_t bytesPerRow = (inDim + 7) / 8;
    int64_t nBytes = inDim / 8;

#if defined(_OPENMP)
    long nRows = (long)outDim;
    long j;
#pragma omp parallel for schedule(static)
    for (j = 0; j < nRows; j++) {
#else
    for (int64_t j = 0; j < outDim; j++) {
#endif
        const uint8_t* row = raw + (int64_t)j * bytesPerRow;
        float sumActive = 0.0f;
        int64_t b = 0;
        for (; b < nBytes; b++) {
            uint8_t byte = row[b];
            if (byte == 0) continue;
            const float* px = x + b * 8;
            if (byte == 0xFF) {
                sumActive += px[0] + px[1] + px[2] + px[3] + px[4] + px[5] + px[6] + px[7];
            } else {
                if (byte & 0x01) sumActive += px[0]; if (byte & 0x02) sumActive += px[1];
                if (byte & 0x04) sumActive += px[2]; if (byte & 0x08) sumActive += px[3];
                if (byte & 0x10) sumActive += px[4]; if (byte & 0x20) sumActive += px[5];
                if (byte & 0x40) sumActive += px[6]; if (byte & 0x80) sumActive += px[7];
            }
        }
        for (int64_t rem = b * 8; rem < inDim; rem++) {
            if (row[rem / 8] & (1 << (rem % 8))) { sumActive += x[rem]; }
        }
        y[j] = (2.0f * sumActive - Sx) * scale;
    }
}

static void rmdlGemvInt8(const float* x, const int8_t* raw, float scale,
                         float* y, int64_t inDim, int64_t outDim) {
#if defined(_OPENMP)
    long nRows = (long)outDim;
    long j;
#pragma omp parallel for schedule(static)
    for (j = 0; j <= nRows - 4; j += 4) {
#else
    for (int64_t j = 0; j <= outDim - 4; j += 4) {
#endif
        const int8_t* r0 = raw + (int64_t)(j + 0) * inDim;
        const int8_t* r1 = raw + (int64_t)(j + 1) * inDim;
        const int8_t* r2 = raw + (int64_t)(j + 2) * inDim;
        const int8_t* r3 = raw + (int64_t)(j + 3) * inDim;
#if defined(RUDY_HAS_AVX2)
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
        int64_t i = 0;
        for (; i + 16 <= inDim; i += 16) {
            __m256 vx_lo = _mm256_loadu_ps(x + i);
            __m256 vx_hi = _mm256_loadu_ps(x + i + 8);
            __m128i q0 = _mm_loadu_si128((const __m128i*)(r0 + i));
            __m128i q1 = _mm_loadu_si128((const __m128i*)(r1 + i));
            __m128i q2 = _mm_loadu_si128((const __m128i*)(r2 + i));
            __m128i q3 = _mm_loadu_si128((const __m128i*)(r3 + i));
            acc0 = _mm256_fmadd_ps(vx_lo, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), acc0);
            acc0 = _mm256_fmadd_ps(vx_hi, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8))), acc0);
            acc1 = _mm256_fmadd_ps(vx_lo, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), acc1);
            acc1 = _mm256_fmadd_ps(vx_hi, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))), acc1);
            acc2 = _mm256_fmadd_ps(vx_lo, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q2)), acc2);
            acc2 = _mm256_fmadd_ps(vx_hi, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q2, 8))), acc2);
            acc3 = _mm256_fmadd_ps(vx_lo, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q3)), acc3);
            acc3 = _mm256_fmadd_ps(vx_hi, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q3, 8))), acc3);
        }
        __m128 h0 = _mm_add_ps(_mm256_castps256_ps128(acc0), _mm256_extractf128_ps(acc0, 1));
        __m128 h1 = _mm_add_ps(_mm256_castps256_ps128(acc1), _mm256_extractf128_ps(acc1, 1));
        __m128 h2 = _mm_add_ps(_mm256_castps256_ps128(acc2), _mm256_extractf128_ps(acc2, 1));
        __m128 h3 = _mm_add_ps(_mm256_castps256_ps128(acc3), _mm256_extractf128_ps(acc3, 1));
        h0 = _mm_hadd_ps(h0, h0); h0 = _mm_hadd_ps(h0, h0); h1 = _mm_hadd_ps(h1, h1); h1 = _mm_hadd_ps(h1, h1);
        h2 = _mm_hadd_ps(h2, h2); h2 = _mm_hadd_ps(h2, h2); h3 = _mm_hadd_ps(h3, h3); h3 = _mm_hadd_ps(h3, h3);
        float d0 = _mm_cvtss_f32(h0), d1 = _mm_cvtss_f32(h1), d2 = _mm_cvtss_f32(h2), d3 = _mm_cvtss_f32(h3);
        for (; i < inDim; i++) {
            float xi = x[i];
            d0 += xi * (float)r0[i]; d1 += xi * (float)r1[i];
            d2 += xi * (float)r2[i]; d3 += xi * (float)r3[i];
        }
        y[j + 0] = d0 * scale; y[j + 1] = d1 * scale;
        y[j + 2] = d2 * scale; y[j + 3] = d3 * scale;
#else
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (int64_t i = 0; i < inDim; i++) {
            float xi = x[i];
            d0 += xi * (float)r0[i]; d1 += xi * (float)r1[i];
            d2 += xi * (float)r2[i]; d3 += xi * (float)r3[i];
        }
        y[j + 0] = d0 * scale; y[j + 1] = d1 * scale;
        y[j + 2] = d2 * scale; y[j + 3] = d3 * scale;
#endif
    }
    for (j = (long)((outDim / 4) * 4); j < nRows; j++) {
        const int8_t* row = raw + (int64_t)j * inDim; float dot = 0.0f;
        for (int64_t i = 0; i < inDim; i++) dot += x[i] * (float)row[i];
        y[j] = dot * scale;
    }
}

static void rmdlGemvFloat(const float* x, const double* rawDouble, const float* rawFloat,
                          float* y, int64_t inDim, int64_t outDim) {
#if defined(_OPENMP)
    long nRows = (long)outDim;
    long j;
#pragma omp parallel for schedule(static)
    for (j = 0; j < nRows; j++) {
#else
    for (int64_t j = 0; j < outDim; j++) {
#endif
        float dot = 0.0f;
        if (rawDouble) {
            const double* row = rawDouble + j * inDim;
            for (int64_t i = 0; i < inDim; i++) dot += x[i] * (float)row[i];
        } else if (rawFloat) {
            const float* row = rawFloat + j * inDim;
#if defined(RUDY_HAS_AVX2)
            __m256 vacc = _mm256_setzero_ps();
            int64_t i = 0;
            for (; i + 8 <= inDim; i += 8) {
                vacc = _mm256_fmadd_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(row + i), vacc);
            }
            __m128 hsum = _mm_add_ps(_mm256_castps256_ps128(vacc), _mm256_extractf128_ps(vacc, 1));
            hsum = _mm_hadd_ps(hsum, hsum); hsum = _mm_hadd_ps(hsum, hsum); dot = _mm_cvtss_f32(hsum);
            for (; i < inDim; i++) dot += x[i] * row[i];
#else
            for (int64_t i = 0; i < inDim; i++) dot += x[i] * row[i];
#endif
        }
        y[j] = dot;
    }
}

#if defined(RUDY_HAS_AVX2)
static inline float rmdlFastFp16ToFloat(uint16_t h) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)h)));
}
#else
static inline float rmdlFastFp16ToFloat(uint16_t h) {
    return rmdlFp16ToFloat(h);
}
#endif
#define fp16ToFp32Val rmdlFastFp16ToFloat

#if defined(RUDY_HAS_AVX2)
static inline __m256 mul_sum_i8_pairs_float_avx2(const __m256i x, const __m256i y) {
    const __m256i ax = _mm256_sign_epi8(x, x);
    const __m256i sy = _mm256_sign_epi8(y, x);
    const __m256i dot = _mm256_maddubs_epi16(ax, sy);
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i summed_pairs = _mm256_madd_epi16(ones, dot);
    return _mm256_cvtepi32_ps(summed_pairs);
}

static inline __m256i bytes_from_nibbles_32(const uint8_t* rsi) {
    const __m128i tmp = _mm_loadu_si128((const __m128i*)rsi);
    const __m256i bytes = _mm256_set_m128i(_mm_srli_epi16(tmp, 4), tmp);
    const __m256i lowMask = _mm256_set1_epi8(0x0F);
    return _mm256_and_si256(lowMask, bytes);
}
#endif

void rmdlGemvQ8_0_Masked(const float* x, const void* weightBlocks, float* y, int64_t inDim, int64_t outDim, const uint8_t* rowMask) {
    if (!x || !weightBlocks || !y || inDim <= 0 || outDim <= 0) return;
    int64_t nb = inDim / 32;
    if (nb <= 0) return;

    RmdlBlockQ8_0 stack_q8_x[512];
    RmdlBlockQ8_0* q8_x = (nb <= 512) ? stack_q8_x : (RmdlBlockQ8_0*)malloc((size_t)nb * sizeof(RmdlBlockQ8_0));
    if (!q8_x) return;
    quantizeRowQ8_0(x, q8_x, inDim);

    float stack_dx[512];
    float* d_x = (nb <= 512) ? stack_dx : (float*)malloc((size_t)nb * sizeof(float));
    if (!d_x) { if (q8_x != stack_q8_x) free(q8_x); return; }

    int16_t stack_act[512];
    int16_t* act_b = (nb <= 512) ? stack_act : (int16_t*)malloc((size_t)nb * sizeof(int16_t));
    int64_t n_act = 0;
    for (int64_t b = 0; b < nb; b++) {
        d_x[b] = rmdlFastFp16ToFloat(q8_x[b].d);
        if (d_x[b] != 0.0f && act_b) act_b[n_act++] = (int16_t)b;
    }
    if (n_act == 0) {
        memset(y, 0, (size_t)outDim * sizeof(float));
        if (d_x != stack_dx) free(d_x);
        if (q8_x != stack_q8_x) free(q8_x);
        if (act_b && act_b != stack_act) free(act_b);
        return;
    }

    const RmdlBlockQ8_0* wBlocks = (const RmdlBlockQ8_0*)weightBlocks;
    int64_t nRows4 = outDim / 4;
#if defined(_OPENMP)
    long j;
#pragma omp parallel for schedule(static)
    for (j = 0; j < (long)nRows4; j++) {
#else
    for (int64_t j = 0; j < nRows4; j++) {
#endif
        int64_t r = (int64_t)j * 4;
        if (rowMask && !rowMask[r]) { y[r] = y[r + 1] = y[r + 2] = y[r + 3] = 0.0f; continue; }
        const RmdlBlockQ8_0* row0 = wBlocks + (r + 0) * nb;
        const RmdlBlockQ8_0* row1 = wBlocks + (r + 1) * nb;
        const RmdlBlockQ8_0* row2 = wBlocks + (r + 2) * nb;
        const RmdlBlockQ8_0* row3 = wBlocks + (r + 3) * nb;
#if defined(RUDY_HAS_AVX2)
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
        for (int64_t i = 0; i < n_act; i++) {
            int64_t b = act_b[i];
            float dx = d_x[b];
            float d0 = rmdlFastFp16ToFloat(row0[b].d) * dx, d1 = rmdlFastFp16ToFloat(row1[b].d) * dx;
            float d2 = rmdlFastFp16ToFloat(row2[b].d) * dx, d3 = rmdlFastFp16ToFloat(row3[b].d) * dx;
            __m256i qw0 = _mm256_loadu_si256((const __m256i*)row0[b].qs), qw1 = _mm256_loadu_si256((const __m256i*)row1[b].qs);
            __m256i qw2 = _mm256_loadu_si256((const __m256i*)row2[b].qs), qw3 = _mm256_loadu_si256((const __m256i*)row3[b].qs);
            __m256i qx  = _mm256_loadu_si256((const __m256i*)q8_x[b].qs);
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), mul_sum_i8_pairs_float_avx2(qw0, qx), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), mul_sum_i8_pairs_float_avx2(qw1, qx), acc1);
            acc2 = _mm256_fmadd_ps(_mm256_set1_ps(d2), mul_sum_i8_pairs_float_avx2(qw2, qx), acc2);
            acc3 = _mm256_fmadd_ps(_mm256_set1_ps(d3), mul_sum_i8_pairs_float_avx2(qw3, qx), acc3);
        }
        __m128 h0 = _mm_add_ps(_mm256_castps256_ps128(acc0), _mm256_extractf128_ps(acc0, 1));
        __m128 h1 = _mm_add_ps(_mm256_castps256_ps128(acc1), _mm256_extractf128_ps(acc1, 1));
        __m128 h2 = _mm_add_ps(_mm256_castps256_ps128(acc2), _mm256_extractf128_ps(acc2, 1));
        __m128 h3 = _mm_add_ps(_mm256_castps256_ps128(acc3), _mm256_extractf128_ps(acc3, 1));
        h0 = _mm_hadd_ps(h0, h0); y[r + 0] = _mm_cvtss_f32(_mm_hadd_ps(h0, h0));
        h1 = _mm_hadd_ps(h1, h1); y[r + 1] = _mm_cvtss_f32(_mm_hadd_ps(h1, h1));
        h2 = _mm_hadd_ps(h2, h2); y[r + 2] = _mm_cvtss_f32(_mm_hadd_ps(h2, h2));
        h3 = _mm_hadd_ps(h3, h3); y[r + 3] = _mm_cvtss_f32(_mm_hadd_ps(h3, h3));
#else
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        for (int64_t i = 0; i < n_act; i++) {
            int64_t b = act_b[i];
            float dx = d_x[b];
            float d0 = rmdlFastFp16ToFloat(row0[b].d) * dx, d1 = rmdlFastFp16ToFloat(row1[b].d) * dx;
            float d2 = rmdlFastFp16ToFloat(row2[b].d) * dx, d3 = rmdlFastFp16ToFloat(row3[b].d) * dx;
            int32_t dot0 = 0, dot1 = 0, dot2 = 0, dot3 = 0;
            for (int k = 0; k < 32; k++) {
                int32_t xk = (int32_t)q8_x[b].qs[k];
                dot0 += (int32_t)row0[b].qs[k] * xk; dot1 += (int32_t)row1[b].qs[k] * xk;
                dot2 += (int32_t)row2[b].qs[k] * xk; dot3 += (int32_t)row3[b].qs[k] * xk;
            }
            t0 += (float)dot0 * d0; t1 += (float)dot1 * d1;
            t2 += (float)dot2 * d2; t3 += (float)dot3 * d3;
        }
        y[r + 0] = t0; y[r + 1] = t1; y[r + 2] = t2; y[r + 3] = t3;
#endif
    }
    for (int64_t remJ = nRows4 * 4; remJ < outDim; remJ++) {
        if (rowMask && !rowMask[remJ]) { y[remJ] = 0.0f; continue; }
        const RmdlBlockQ8_0* row = wBlocks + remJ * nb;
#if defined(RUDY_HAS_AVX2)
        __m256 acc = _mm256_setzero_ps();
        for (int64_t i = 0; i < n_act; i++) {
            int64_t b = act_b[i];
            float d = rmdlFastFp16ToFloat(row[b].d) * d_x[b];
            __m256i qw = _mm256_loadu_si256((const __m256i*)row[b].qs), qx = _mm256_loadu_si256((const __m256i*)q8_x[b].qs);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d), mul_sum_i8_pairs_float_avx2(qw, qx), acc);
        }
        __m128 h = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
        h = _mm_hadd_ps(h, h); y[remJ] = _mm_cvtss_f32(_mm_hadd_ps(h, h));
#else
        float total = 0.0f;
        for (int64_t i = 0; i < n_act; i++) {
            int64_t b = act_b[i];
            float d = rmdlFastFp16ToFloat(row[b].d) * d_x[b];
            int32_t dot = 0;
            for (int k = 0; k < 32; k++) dot += (int32_t)row[b].qs[k] * (int32_t)q8_x[b].qs[k];
            total += (float)dot * d;
        }
        y[remJ] = total;
#endif
    }
    if (d_x != stack_dx) free(d_x);
    if (q8_x != stack_q8_x) free(q8_x);
    if (act_b && act_b != stack_act) free(act_b);
}

void rmdlGemvQ8_0(const float* x, const void* weightBlocks, float* y, int64_t inDim, int64_t outDim) {
    rmdlGemvQ8_0_Masked(x, weightBlocks, y, inDim, outDim, NULL);
}

void rmdlGemvQ4_0_Masked(const float* x, const void* weightBlocks, float* y, int64_t inDim, int64_t outDim, const uint8_t* rowMask) {
    if (!x || !weightBlocks || !y || inDim <= 0 || outDim <= 0) return;
    int64_t nb = inDim / 32;
    if (nb <= 0) return;

    RmdlBlockQ8_0 stack_q8_x[512];
    RmdlBlockQ8_0* q8_x = (nb <= 512) ? stack_q8_x : (RmdlBlockQ8_0*)malloc((size_t)nb * sizeof(RmdlBlockQ8_0));
    if (!q8_x) return;
    quantizeRowQ8_0(x, q8_x, inDim);

    float stack_dx[512];
    float* d_x = (nb <= 512) ? stack_dx : (float*)malloc((size_t)nb * sizeof(float));
    if (!d_x) { if (q8_x != stack_q8_x) free(q8_x); return; }

    int16_t stack_act[512];
    int16_t* act_b = (nb <= 512) ? stack_act : (int16_t*)malloc((size_t)nb * sizeof(int16_t));
    int64_t n_act = 0;
    for (int64_t b = 0; b < nb; b++) {
        d_x[b] = rmdlFastFp16ToFloat(q8_x[b].d);
        if (d_x[b] != 0.0f && act_b) act_b[n_act++] = (int16_t)b;
    }
    if (n_act == 0) {
        memset(y, 0, (size_t)outDim * sizeof(float));
        if (d_x != stack_dx) free(d_x);
        if (q8_x != stack_q8_x) free(q8_x);
        if (act_b && act_b != stack_act) free(act_b);
        return;
    }

    const RmdlBlockQ4_0* wBlocks = (const RmdlBlockQ4_0*)weightBlocks;
    int64_t nRows4 = outDim / 4;
#if defined(_OPENMP)
    long j;
#pragma omp parallel for schedule(static)
    for (j = 0; j < (long)nRows4; j++) {
#else
    for (int64_t j = 0; j < nRows4; j++) {
#endif
        int64_t r = (int64_t)j * 4;
        if (rowMask && !rowMask[r]) { y[r] = y[r + 1] = y[r + 2] = y[r + 3] = 0.0f; continue; }
        const RmdlBlockQ4_0* row0 = wBlocks + (r + 0) * nb;
        const RmdlBlockQ4_0* row1 = wBlocks + (r + 1) * nb;
        const RmdlBlockQ4_0* row2 = wBlocks + (r + 2) * nb;
        const RmdlBlockQ4_0* row3 = wBlocks + (r + 3) * nb;

#if defined(RUDY_HAS_AVX2)
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
        const __m256i off = _mm256_set1_epi8(8);
        for (int64_t i = 0; i < n_act; i++) {
            int64_t b = act_b[i];
            float dx = d_x[b];
            float d0 = rmdlFastFp16ToFloat(row0[b].d) * dx, d1 = rmdlFastFp16ToFloat(row1[b].d) * dx;
            float d2 = rmdlFastFp16ToFloat(row2[b].d) * dx, d3 = rmdlFastFp16ToFloat(row3[b].d) * dx;
            __m256i qw0 = _mm256_sub_epi8(bytes_from_nibbles_32(row0[b].qs), off);
            __m256i qw1 = _mm256_sub_epi8(bytes_from_nibbles_32(row1[b].qs), off);
            __m256i qw2 = _mm256_sub_epi8(bytes_from_nibbles_32(row2[b].qs), off);
            __m256i qw3 = _mm256_sub_epi8(bytes_from_nibbles_32(row3[b].qs), off);
            __m256i qx  = _mm256_loadu_si256((const __m256i*)q8_x[b].qs);
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), mul_sum_i8_pairs_float_avx2(qw0, qx), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), mul_sum_i8_pairs_float_avx2(qw1, qx), acc1);
            acc2 = _mm256_fmadd_ps(_mm256_set1_ps(d2), mul_sum_i8_pairs_float_avx2(qw2, qx), acc2);
            acc3 = _mm256_fmadd_ps(_mm256_set1_ps(d3), mul_sum_i8_pairs_float_avx2(qw3, qx), acc3);
        }
        __m128 h0 = _mm_add_ps(_mm256_castps256_ps128(acc0), _mm256_extractf128_ps(acc0, 1));
        __m128 h1 = _mm_add_ps(_mm256_castps256_ps128(acc1), _mm256_extractf128_ps(acc1, 1));
        __m128 h2 = _mm_add_ps(_mm256_castps256_ps128(acc2), _mm256_extractf128_ps(acc2, 1));
        __m128 h3 = _mm_add_ps(_mm256_castps256_ps128(acc3), _mm256_extractf128_ps(acc3, 1));
        h0 = _mm_hadd_ps(h0, h0); y[r + 0] = _mm_cvtss_f32(_mm_hadd_ps(h0, h0));
        h1 = _mm_hadd_ps(h1, h1); y[r + 1] = _mm_cvtss_f32(_mm_hadd_ps(h1, h1));
        h2 = _mm_hadd_ps(h2, h2); y[r + 2] = _mm_cvtss_f32(_mm_hadd_ps(h2, h2));
        h3 = _mm_hadd_ps(h3, h3); y[r + 3] = _mm_cvtss_f32(_mm_hadd_ps(h3, h3));
#else
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        for (int64_t i = 0; i < n_act; i++) {
            int64_t b = act_b[i];
            float dx = d_x[b];
            float d0 = rmdlFastFp16ToFloat(row0[b].d) * dx, d1 = rmdlFastFp16ToFloat(row1[b].d) * dx;
            float d2 = rmdlFastFp16ToFloat(row2[b].d) * dx, d3 = rmdlFastFp16ToFloat(row3[b].d) * dx;
            int32_t dot0 = 0, dot1 = 0, dot2 = 0, dot3 = 0;
            for (int k = 0; k < 16; k++) {
                int32_t x0 = (int32_t)q8_x[b].qs[k], x1 = (int32_t)q8_x[b].qs[k + 16];
                dot0 += ((int32_t)(row0[b].qs[k] & 0x0F) - 8) * x0 + ((int32_t)(row0[b].qs[k] >> 4) - 8) * x1;
                dot1 += ((int32_t)(row1[b].qs[k] & 0x0F) - 8) * x0 + ((int32_t)(row1[b].qs[k] >> 4) - 8) * x1;
                dot2 += ((int32_t)(row2[b].qs[k] & 0x0F) - 8) * x0 + ((int32_t)(row2[b].qs[k] >> 4) - 8) * x1;
                dot3 += ((int32_t)(row3[b].qs[k] & 0x0F) - 8) * x0 + ((int32_t)(row3[b].qs[k] >> 4) - 8) * x1;
            }
            t0 += (float)dot0 * d0; t1 += (float)dot1 * d1;
            t2 += (float)dot2 * d2; t3 += (float)dot3 * d3;
        }
        y[r + 0] = t0; y[r + 1] = t1; y[r + 2] = t2; y[r + 3] = t3;
#endif
    }
    for (int64_t remJ = nRows4 * 4; remJ < outDim; remJ++) {
        if (rowMask && !rowMask[remJ]) { y[remJ] = 0.0f; continue; }
        const RmdlBlockQ4_0* row = wBlocks + remJ * nb;
#if defined(RUDY_HAS_AVX2)
        __m256 acc = _mm256_setzero_ps();
        const __m256i off = _mm256_set1_epi8(8);
        for (int64_t i = 0; i < n_act; i++) {
            int64_t b = act_b[i];
            float d = rmdlFastFp16ToFloat(row[b].d) * d_x[b];
            __m256i qw = _mm256_sub_epi8(bytes_from_nibbles_32(row[b].qs), off), qx = _mm256_loadu_si256((const __m256i*)q8_x[b].qs);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d), mul_sum_i8_pairs_float_avx2(qw, qx), acc);
        }
        __m128 h = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
        h = _mm_hadd_ps(h, h); y[remJ] = _mm_cvtss_f32(_mm_hadd_ps(h, h));
#else
        float total = 0.0f;
        for (int64_t i = 0; i < n_act; i++) {
            int64_t b = act_b[i];
            float d = rmdlFastFp16ToFloat(row[b].d) * d_x[b];
            int32_t dot = 0;
            for (int k = 0; k < 16; k++) {
                dot += ((int32_t)(row[b].qs[k] & 0x0F) - 8) * (int32_t)q8_x[b].qs[k];
                dot += ((int32_t)(row[b].qs[k] >> 4) - 8) * (int32_t)q8_x[b].qs[k + 16];
            }
            total += (float)dot * d;
        }
        y[remJ] = total;
#endif
    }
    if (d_x != stack_dx) free(d_x);
    if (q8_x != stack_q8_x) free(q8_x);
    if (act_b && act_b != stack_act) free(act_b);
}

void rmdlGemvQ4_0(const float* x, const void* weightBlocks, float* y, int64_t inDim, int64_t outDim) {
    rmdlGemvQ4_0_Masked(x, weightBlocks, y, inDim, outDim, NULL);
}

#if defined(RUDY_HAS_AVX2)
static inline void unpack_q3_0_32(const uint8_t* qs, int8_t* out) {
    for (int g = 0; g < 4; g++) {
        uint8_t b0 = qs[g * 3 + 0], b1 = qs[g * 3 + 1], b2 = qs[g * 3 + 2];
        out[g * 8 + 0] = (int8_t)(2 * (b0 & 7) - 7); out[g * 8 + 1] = (int8_t)(2 * ((b0 >> 3) & 7) - 7); out[g * 8 + 2] = (int8_t)(2 * ((b0 >> 6) | ((b1 & 1) << 2)) - 7); out[g * 8 + 3] = (int8_t)(2 * ((b1 >> 1) & 7) - 7);
        out[g * 8 + 4] = (int8_t)(2 * ((b1 >> 4) & 7) - 7); out[g * 8 + 5] = (int8_t)(2 * ((b1 >> 7) | ((b2 & 3) << 1)) - 7); out[g * 8 + 6] = (int8_t)(2 * ((b2 >> 2) & 7) - 7); out[g * 8 + 7] = (int8_t)(2 * ((b2 >> 5) & 7) - 7);
    }
}
#endif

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
    for (int64_t b = 0; b < nb; b++) d_x[b] = rmdlFastFp16ToFloat(q8_x[b].d) * 0.5f;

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
            float d0 = rmdlFastFp16ToFloat(row0[b].d) * dx, d1 = rmdlFastFp16ToFloat(row1[b].d) * dx;
            unpack_q3_0_32(row0[b].qs, qw0_buf);
            unpack_q3_0_32(row1[b].qs, qw1_buf);
            __m256i qw0 = _mm256_loadu_si256((const __m256i*)qw0_buf);
            __m256i qw1 = _mm256_loadu_si256((const __m256i*)qw1_buf);
            __m256i qx  = _mm256_loadu_si256((const __m256i*)q8_x[b].qs);
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), mul_sum_i8_pairs_float_avx2(qw0, qx), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), mul_sum_i8_pairs_float_avx2(qw1, qx), acc1);
        }
        __m128 h0 = _mm_add_ps(_mm256_castps256_ps128(acc0), _mm256_extractf128_ps(acc0, 1)); h0 = _mm_hadd_ps(h0, h0); y[j] = _mm_cvtss_f32(_mm_hadd_ps(h0, h0));
        __m128 h1 = _mm_add_ps(_mm256_castps256_ps128(acc1), _mm256_extractf128_ps(acc1, 1)); h1 = _mm_hadd_ps(h1, h1); y[j + 1] = _mm_cvtss_f32(_mm_hadd_ps(h1, h1));
    }
    if (outDim & 1) {
        int64_t lastJ = outDim - 1;
        const RmdlBlockQ3_0* row = wBlocks + lastJ * nb;
        __m256 acc = _mm256_setzero_ps(); int8_t qw_buf[32];
        for (int64_t b = 0; b < nb; b++) {
            float d = rmdlFastFp16ToFloat(row[b].d) * d_x[b];
            unpack_q3_0_32(row[b].qs, qw_buf);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d), mul_sum_i8_pairs_float_avx2(_mm256_loadu_si256((const __m256i*)qw_buf), _mm256_loadu_si256((const __m256i*)q8_x[b].qs)), acc);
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
            float d = fp16ToFp32Val(row[b].d); const float* px = x + b * 32; float bdot = 0.0f;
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
            float d = fp16ToFp32Val(row[b].d), bdot = 0.0f; const float* px = x + b * 32;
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
            float d = fp16ToFp32Val(row[b].d), bdot = 0.0f; const float* px = x + b * 32;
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
            float d = fp16ToFp32Val(row[b].d); const float* px = x + b * 32;
            float sumActive = 0.0f, sumAll = 0.0f;
            for (int k = 0; k < 4; k++) {
                uint8_t byte = row[b].qs[k]; const float* p = px + k * 8;
                sumAll += p[0] + p[1] + p[2] + p[3] + p[4] + p[5] + p[6] + p[7];
                if (byte & 0x01) sumActive += p[0]; if (byte & 0x02) sumActive += p[1]; if (byte & 0x04) sumActive += p[2]; if (byte & 0x08) sumActive += p[3];
                if (byte & 0x10) sumActive += p[4]; if (byte & 0x20) sumActive += p[5]; if (byte & 0x40) sumActive += p[6]; if (byte & 0x80) sumActive += p[7];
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
            float d = fp16ToFp32Val(row[b].d); const float* px = x + b * 64;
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
            float d = fp16ToFp32Val(row[b].d); const float* px = x + b * 128;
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

static void rmdlGemvInt4(const float* x, const uint8_t* raw, float scale,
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

static void rmdlGemvTernary(const float* x, const uint8_t* raw, float scale,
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

static void rmdlGemvInt2(const float* x, const uint8_t* raw, float scale,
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

static void rmdlGemvSubBit(const float* x, const uint8_t* raw, float scale,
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

static void rmdlGemvFp16(const float* x, const uint16_t* raw,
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
        for (int64_t i = 0; i < inDim; i++) dot += x[i] * fp16ToFp32Val(row[i]);
        y[j] = dot;
    }
}

float rmdlVecDot(const float* a, const float* b, int64_t n) {
    if (!a || !b || n <= 0) return 0.0f;
    float sum = 0.0f;
#if defined(RUDY_HAS_AVX2)
    __m256 vacc = _mm256_setzero_ps(); int64_t i = 0;
    for (; i + 8 <= n; i += 8) vacc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), vacc);
    __m128 h = _mm_add_ps(_mm256_castps256_ps128(vacc), _mm256_extractf128_ps(vacc, 1));
    h = _mm_hadd_ps(h, h); h = _mm_hadd_ps(h, h); sum = _mm_cvtss_f32(h);
    for (; i < n; i++) sum += a[i] * b[i];
#else
    for (int64_t i = 0; i < n; i++) sum += a[i] * b[i];
#endif
    return sum;
}

void rmdlVecAddScaled(float* dst, const float* src, float scale, int64_t n) {
    if (!dst || !src || n <= 0) return;
#if defined(RUDY_HAS_AVX2)
    __m256 vs = _mm256_set1_ps(scale); int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(_mm256_loadu_ps(src + i), vs, _mm256_loadu_ps(dst + i)));
    }
    for (; i < n; i++) dst[i] += src[i] * scale;
#else
    for (int64_t i = 0; i < n; i++) dst[i] += src[i] * scale;
#endif
}

void rmdlDispatchGemvMasked(const float* x, ObjTensor* W, float* y, int64_t inDim, int64_t outDim, const uint8_t* rowMask) {
    if (!W || !x || !y) return;
    uint32_t f = (uint32_t)W->intParam1;
    float sc = (float)W->scalarParam; if (sc == 0.0f) sc = 1.0f;
    if (rowMask) {
        if (f & RMDL_FLAG_Q4_0) { rmdlGemvQ4_0_Masked(x, W->gpuPointer, y, inDim, outDim, rowMask); return; }
        if (f & RMDL_FLAG_Q8_0) { rmdlGemvQ8_0_Masked(x, W->gpuPointer, y, inDim, outDim, rowMask); return; }
    }
    if (f & RMDL_FLAG_INT8) rmdlGemvInt8(x, (const int8_t*)W->gpuPointer, sc, y, inDim, outDim);
    else if (f & RMDL_FLAG_Q8_0) rmdlGemvQ8_0(x, W->gpuPointer, y, inDim, outDim);
    else if (f & RMDL_FLAG_Q4_0) rmdlGemvQ4_0(x, W->gpuPointer, y, inDim, outDim);
    else if (f & RMDL_FLAG_Q3_0) rmdlGemvQ3_0(x, W->gpuPointer, y, inDim, outDim);
    else if (f & RMDL_FLAG_Q2_0) rmdlGemvQ2_0(x, W->gpuPointer, y, inDim, outDim);
    else if (f & RMDL_FLAG_Q1_58_0) rmdlGemvQ1_58_0(x, W->gpuPointer, y, inDim, outDim);
    else if (f & RMDL_FLAG_Q1_0) rmdlGemvQ1_0(x, W->gpuPointer, y, inDim, outDim);
    else if (f & RMDL_FLAG_Q05_0) rmdlGemvQ05_0(x, W->gpuPointer, y, inDim, outDim);
    else if (f & RMDL_FLAG_Q025_0) rmdlGemvQ025_0(x, W->gpuPointer, y, inDim, outDim);
    else if (f & RMDL_FLAG_BIT1) rmdlGemv1Bit(x, (const uint8_t*)W->gpuPointer, sc, y, inDim, outDim);
    else if (f & (RMDL_FLAG_BIT05 | RMDL_FLAG_BIT025 | RMDL_FLAG_BIT0125)) rmdlGemvSubBit(x, (const uint8_t*)W->gpuPointer, sc, y, inDim, outDim, f);
    else if (f & RMDL_FLAG_TERNARY) rmdlGemvTernary(x, (const uint8_t*)W->gpuPointer, sc, y, inDim, outDim);
    else if (f & RMDL_FLAG_INT4) rmdlGemvInt4(x, (const uint8_t*)W->gpuPointer, sc, y, inDim, outDim);
    else if (f & RMDL_FLAG_INT2) rmdlGemvInt2(x, (const uint8_t*)W->gpuPointer, sc, y, inDim, outDim);
    else if (f & (RMDL_FLAG_FP16 | RMDL_FLAG_BF16)) rmdlGemvFp16(x, (const uint16_t*)W->gpuPointer, y, inDim, outDim);
    else if (W->data != NULL) rmdlGemvFloat(x, W->data, NULL, y, inDim, outDim);
    else if (W->gpuPointer != NULL) rmdlGemvFloat(x, NULL, (const float*)W->gpuPointer, y, inDim, outDim);
}

void rmdlDispatchGemv(const float* x, ObjTensor* W, float* y, int64_t inDim, int64_t outDim) {
    rmdlDispatchGemvMasked(x, W, y, inDim, outDim, NULL);
}

void dequantize1DToFloat(ObjTensor* t, float* out, int64_t count) {
    if (!t || !out || count <= 0) return;
    uint32_t flags = (uint32_t)t->intParam1;
    float scale = (float)t->scalarParam;
    if (scale == 0.0f) scale = 1.0f;

    if (t->data != NULL) {
        for (int64_t i = 0; i < count && i < t->totalElements; i++) out[i] = (float)t->data[i];
        return;
    }
    if (!t->gpuPointer) return;
    if (flags & RMDL_FLAG_INT8) {
        const int8_t* p8 = (const int8_t*)t->gpuPointer;
        for (int64_t i = 0; i < count && i < t->totalElements; i++) out[i] = (float)p8[i] * scale;
        return;
    }
    if (rmdlIsBlockQuantized(flags)) {
        dequantizeRowBlock(flags, t->gpuPointer, out, count);
        return;
    }
    const uint8_t* raw = (const uint8_t*)t->gpuPointer;
    if (flags & (RMDL_FLAG_FP16 | RMDL_FLAG_BF16)) {
        for (int64_t i = 0; i < count && i < t->totalElements; i++) out[i] = fp16ToFp32Val(((const uint16_t*)raw)[i]);
    } else if (flags & RMDL_FLAG_INT4) {
        for (int64_t i = 0; i < count && i < t->totalElements; i++) {
            uint8_t b = raw[i >> 1]; int q = (i & 1) ? (int)((b >> 4) & 0x0F) : (int)(b & 0x0F);
            out[i] = (float)(q >= 8 ? q - 16 : q) * scale;
        }
    } else if (flags & RMDL_FLAG_INT2) {
        static const float qTable[4] = { 0.0f, 1.0f, -2.0f, -1.0f };
        for (int64_t i = 0; i < count && i < t->totalElements; i++) out[i] = qTable[(raw[i >> 2] >> ((i & 3) * 2)) & 0x03] * scale;
    } else if (flags & (RMDL_FLAG_BIT05 | RMDL_FLAG_BIT025 | RMDL_FLAG_BIT0125)) {
        int wPerBit = rmdlSubBitWeightsPerBit(flags);
        for (int64_t i = 0; i < count && i < t->totalElements; i++) out[i] = (raw[(i / wPerBit) >> 3] & (1 << (int)((i / wPerBit) & 7))) ? scale : -scale;
    } else if (flags & RMDL_FLAG_TERNARY) {
        for (int64_t i = 0; i < count && i < t->totalElements; i++) {
            uint8_t c = (raw[i >> 2] >> ((i & 3) * 2)) & 0x03; out[i] = ((c == 1) ? 1.0f : ((c == 2) ? -1.0f : 0.0f)) * scale;
        }
    } else if (flags & RMDL_FLAG_BIT1) {
        for (int64_t i = 0; i < count && i < t->totalElements; i++) out[i] = (raw[i / 8] & (1 << (i % 8))) ? scale : -scale;
    } else {
        for (int64_t i = 0; i < count && i < t->totalElements; i++) out[i] = ((const float*)raw)[i];
    }
}

void rmdlDequantizeEmbeddingRow(ObjTensor* emb, int64_t tokenId, float* out, int64_t dim) {
    if (!emb || !out || dim <= 0) return;
    uint32_t flags = (uint32_t)emb->intParam1;
    float scale = (float)emb->scalarParam;
    if (scale == 0.0f) scale = 1.0f;

    if (emb->data != NULL) {
        const double* row = emb->data + tokenId * dim;
        for (int64_t d = 0; d < dim; d++) out[d] = (float)row[d];
        return;
    }
    if (!emb->gpuPointer) { memset(out, 0, (size_t)dim * sizeof(float)); return; }
    if (flags & RMDL_FLAG_INT8) {
        const int8_t* row = ((const int8_t*)emb->gpuPointer) + tokenId * dim;
        for (int64_t d = 0; d < dim; d++) out[d] = (float)row[d] * scale;
        return;
    }
    if (rmdlIsBlockQuantized(flags)) {
        size_t bBytes = rmdlBlockBytes(flags), nbPerRow = (dim + rmdlBlockSize(flags) - 1) / rmdlBlockSize(flags);
        dequantizeRowBlock(flags, ((const uint8_t*)emb->gpuPointer) + (size_t)tokenId * (size_t)nbPerRow * bBytes, out, dim);
    } else if (flags & (RMDL_FLAG_FP16 | RMDL_FLAG_BF16)) {
        const uint16_t* row = ((const uint16_t*)emb->gpuPointer) + tokenId * dim;
        for (int64_t d = 0; d < dim; d++) out[d] = fp16ToFp32Val(row[d]);
    } else if (flags & RMDL_FLAG_INT4) {
        const uint8_t* row = ((const uint8_t*)emb->gpuPointer) + tokenId * ((dim + 1) / 2);
        for (int64_t d = 0; d < dim; d++) { int q = (d % 2 == 0) ? (int)(row[d / 2] & 0x0F) : (int)(row[d / 2] >> 4); out[d] = (float)(q >= 8 ? q - 16 : q) * scale; }
    } else if (flags & RMDL_FLAG_INT2) {
        static const float qTable[4] = { 0.0f, 1.0f, -2.0f, -1.0f };
        const uint8_t* row = ((const uint8_t*)emb->gpuPointer) + tokenId * ((dim + 3) / 4);
        for (int64_t d = 0; d < dim; d++) out[d] = qTable[(row[d >> 2] >> ((d & 3) * 2)) & 0x03] * scale;
    } else if (flags & RMDL_FLAG_TERNARY) {
        const uint8_t* row = ((const uint8_t*)emb->gpuPointer) + tokenId * ((dim + 3) / 4);
        for (int64_t d = 0; d < dim; d++) { uint8_t c = (row[d / 4] >> ((d % 4) * 2)) & 0x03; out[d] = (c == 1) ? scale : ((c == 2) ? -scale : 0.0f); }
    } else if (flags & RMDL_FLAG_BIT1) {
        const uint8_t* row = ((const uint8_t*)emb->gpuPointer) + tokenId * ((dim + 7) / 8);
        for (int64_t d = 0; d < dim; d++) out[d] = (row[d / 8] & (1 << (d % 8))) ? scale : -scale;
    } else if (flags & (RMDL_FLAG_BIT05 | RMDL_FLAG_BIT025 | RMDL_FLAG_BIT0125)) {
        int wPerBit = rmdlSubBitWeightsPerBit(flags);
        const uint8_t* row = ((const uint8_t*)emb->gpuPointer) + tokenId * (((dim + wPerBit - 1) / wPerBit + 7) / 8);
        for (int64_t d = 0; d < dim; d++) { int64_t bitIdx = d / wPerBit; out[d] = (row[bitIdx >> 3] & (1 << (int)(bitIdx & 7))) ? scale : -scale; }
    } else {
        const float* row = ((const float*)emb->gpuPointer) + tokenId * dim;
        for (int64_t d = 0; d < dim; d++) out[d] = row[d];
    }
}
