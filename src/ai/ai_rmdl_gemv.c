#include "rudy/ai/ai_rmdl_gemv.h"
#include "rudy/ai/ai_model_format.h"
#include "rudy/ai/ai_quant_pack.h"
#include "rudy/core/dynlib.h"
#include "rudy/core/object.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>

#if defined(_OPENMP)
#include <omp.h>
#endif

#ifdef _WIN32
#include <windows.h>
#endif

#if ((defined(__AVX2__) || defined(__AVX__)) || (defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))))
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

void rmdlGemv1Bit(const float* x, const uint8_t* raw, float scale,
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
                if (byte & 0x01) sumActive += px[0];
                if (byte & 0x02) sumActive += px[1];
                if (byte & 0x04) sumActive += px[2];
                if (byte & 0x08) sumActive += px[3];
                if (byte & 0x10) sumActive += px[4];
                if (byte & 0x20) sumActive += px[5];
                if (byte & 0x40) sumActive += px[6];
                if (byte & 0x80) sumActive += px[7];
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
    for (int64_t jr = (int64_t)((outDim / 4) * 4); jr < outDim; jr++) {
        const int8_t* row = raw + (int64_t)jr * inDim; float dot = 0.0f;
        for (int64_t i = 0; i < inDim; i++) dot += x[i] * (float)row[i];
        y[jr] = dot * scale;
    }
}

static void rmdlGemvFloat(const float* x, const double* rawDouble, const float* rawFloat,
                          float* y, int64_t inDim, int64_t outDim) {
    if (rawDouble) {
#if defined(_OPENMP)
        long nRows = (long)outDim;
        long j;
#pragma omp parallel for schedule(static)
        for (j = 0; j < nRows; j++) {
#else
        for (int64_t j = 0; j < outDim; j++) {
#endif
            const double* row = rawDouble + j * inDim;
            float dot = 0.0f;
            for (int64_t i = 0; i < inDim; i++) dot += x[i] * (float)row[i];
            y[j] = dot;
        }
        return;
    }

    if (rawFloat) {
#if defined(RUDY_HAS_AVX2)
        int64_t nRows4 = (outDim / 4) * 4;
#if defined(_OPENMP)
        long j;
#pragma omp parallel for schedule(static)
        for (j = 0; j < (long)nRows4; j += 4) {
#else
        for (int64_t j = 0; j < nRows4; j += 4) {
#endif
            const float* r0 = rawFloat + (j + 0) * inDim;
            const float* r1 = rawFloat + (j + 1) * inDim;
            const float* r2 = rawFloat + (j + 2) * inDim;
            const float* r3 = rawFloat + (j + 3) * inDim;

            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps();
            __m256 acc3 = _mm256_setzero_ps();
            int64_t i = 0;
            for (; i + 8 <= inDim; i += 8) {
                __m256 vx = _mm256_loadu_ps(x + i);
                acc0 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(r0 + i), acc0);
                acc1 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(r1 + i), acc1);
                acc2 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(r2 + i), acc2);
                acc3 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(r3 + i), acc3);
            }
            __m128 h0 = _mm_add_ps(_mm256_castps256_ps128(acc0), _mm256_extractf128_ps(acc0, 1));
            __m128 h1 = _mm_add_ps(_mm256_castps256_ps128(acc1), _mm256_extractf128_ps(acc1, 1));
            __m128 h2 = _mm_add_ps(_mm256_castps256_ps128(acc2), _mm256_extractf128_ps(acc2, 1));
            __m128 h3 = _mm_add_ps(_mm256_castps256_ps128(acc3), _mm256_extractf128_ps(acc3, 1));
            __m128 sum01 = _mm_hadd_ps(h0, h1);
            __m128 sum23 = _mm_hadd_ps(h2, h3);
            __m128 sum0123 = _mm_hadd_ps(sum01, sum23);
            float d[4];
            _mm_storeu_ps(d, sum0123);
            for (; i < inDim; i++) {
                float xi = x[i];
                d[0] += xi * r0[i]; d[1] += xi * r1[i];
                d[2] += xi * r2[i]; d[3] += xi * r3[i];
            }
            y[j + 0] = d[0]; y[j + 1] = d[1];
            y[j + 2] = d[2]; y[j + 3] = d[3];
        }
        for (int64_t rem = nRows4; rem < outDim; rem++) {
            const float* row = rawFloat + rem * inDim;
            float dot = 0.0f;
            for (int64_t i = 0; i < inDim; i++) dot += x[i] * row[i];
            y[rem] = dot;
        }
#else
#if defined(_OPENMP)
        long nRows = (long)outDim;
        long j;
#pragma omp parallel for schedule(static)
        for (j = 0; j < nRows; j++) {
#else
        for (int64_t j = 0; j < outDim; j++) {
#endif
            const float* row = rawFloat + j * inDim;
            float dot = 0.0f;
            for (int64_t i = 0; i < inDim; i++) dot += x[i] * row[i];
            y[j] = dot;
        }
#endif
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

// Thread-local GEMV scratch: quantizeRowQ8_0 output + scales + active list.
// Heap malloc per GEMV was ~340 malloc/free pairs per token; cache per
// OpenMP thread and reuse (largest nb wins, 2x headroom).
#if defined(_OPENMP)
#define RMDL_SCRATCH_THREADS 64
#else
#define RMDL_SCRATCH_THREADS 1
#endif
typedef struct { RmdlBlockQ8_0* q8; float* dx; int16_t* act; int64_t cap; } RmdlScratch;
static RmdlScratch s_gemvScratch[RMDL_SCRATCH_THREADS];

static RmdlScratch rmdlGemvScratchForThread(int64_t nb) {
    RmdlScratch empty = { NULL, NULL, NULL, 0 };
    if (nb <= 0) return empty;
#if defined(_OPENMP)
    int tid = omp_get_thread_num();
    if (tid < 0 || tid >= RMDL_SCRATCH_THREADS) tid = 0;
#else
    int tid = 0;
#endif
    RmdlScratch* sc = &s_gemvScratch[tid];
    if (sc->cap < nb) {
        free(sc->q8); free(sc->dx); free(sc->act);
        int64_t ncap = nb * 2;
        sc->q8 = (RmdlBlockQ8_0*)malloc((size_t)ncap * sizeof(RmdlBlockQ8_0));
        sc->dx = (float*)malloc((size_t)ncap * sizeof(float));
        sc->act = (int16_t*)malloc((size_t)ncap * sizeof(int16_t));
        if (!sc->q8 || !sc->dx || !sc->act) {
            free(sc->q8); free(sc->dx); free(sc->act);
            sc->q8 = NULL; sc->dx = NULL; sc->act = NULL; sc->cap = 0;
            return empty;
        }
        sc->cap = ncap;
    }
    RmdlScratch out;
    out.q8 = sc->q8; out.dx = sc->dx; out.act = sc->act; out.cap = sc->cap;
    return out;
}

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

    RmdlScratch sc = rmdlGemvScratchForThread(nb);
    if (!sc.q8 || !sc.dx || !sc.act) return;
    RmdlBlockQ8_0* q8_x = sc.q8;
    float* d_x = sc.dx;
    int16_t* act_b = sc.act;
    quantizeRowQ8_0(x, q8_x, inDim);
    int64_t n_act = 0;
    for (int64_t b = 0; b < nb; b++) {
        d_x[b] = rmdlFastFp16ToFloat(q8_x[b].d);
        if (d_x[b] != 0.0f) act_b[n_act++] = (int16_t)b;
    }
    if (n_act == 0) {
        memset(y, 0, (size_t)outDim * sizeof(float));
        return;
    }

    const RmdlBlockQ8_0* wBlocks = (const RmdlBlockQ8_0*)weightBlocks;
    int64_t nRows8 = outDim / 8;
#if defined(_OPENMP)
    long j;
#pragma omp parallel for schedule(static)
    for (j = 0; j < (long)nRows8; j++) {
#else
    for (int64_t j = 0; j < nRows8; j++) {
#endif
        int64_t r = (int64_t)j * 8;
        if (rowMask && !rowMask[r] && !rowMask[r+1] && !rowMask[r+2] && !rowMask[r+3] &&
            !rowMask[r+4] && !rowMask[r+5] && !rowMask[r+6] && !rowMask[r+7]) {
            memset(y + r, 0, 8 * sizeof(float));
            continue;
        }
#if defined(RUDY_HAS_AVX2)
        const RmdlBlockQ8_0* row0 = wBlocks + (r + 0) * nb;
        const RmdlBlockQ8_0* row1 = wBlocks + (r + 1) * nb;
        const RmdlBlockQ8_0* row2 = wBlocks + (r + 2) * nb;
        const RmdlBlockQ8_0* row3 = wBlocks + (r + 3) * nb;
        const RmdlBlockQ8_0* row4 = wBlocks + (r + 4) * nb;
        const RmdlBlockQ8_0* row5 = wBlocks + (r + 5) * nb;
        const RmdlBlockQ8_0* row6 = wBlocks + (r + 6) * nb;
        const RmdlBlockQ8_0* row7 = wBlocks + (r + 7) * nb;

        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
        __m256 acc4 = _mm256_setzero_ps(), acc5 = _mm256_setzero_ps();
        __m256 acc6 = _mm256_setzero_ps(), acc7 = _mm256_setzero_ps();

        for (int64_t i = 0; i < n_act; i++) {
            int64_t b = act_b[i];
            if (i + 4 < n_act) {
                int64_t nb_next = act_b[i + 4];
                _mm_prefetch((const char*)(&row0[nb_next]), _MM_HINT_T0);
                _mm_prefetch((const char*)(&row4[nb_next]), _MM_HINT_T0);
            }
            float dx = d_x[b];
            float d0 = rmdlFastFp16ToFloat(row0[b].d) * dx, d1 = rmdlFastFp16ToFloat(row1[b].d) * dx;
            float d2 = rmdlFastFp16ToFloat(row2[b].d) * dx, d3 = rmdlFastFp16ToFloat(row3[b].d) * dx;
            float d4 = rmdlFastFp16ToFloat(row4[b].d) * dx, d5 = rmdlFastFp16ToFloat(row5[b].d) * dx;
            float d6 = rmdlFastFp16ToFloat(row6[b].d) * dx, d7 = rmdlFastFp16ToFloat(row7[b].d) * dx;

            __m256i qx  = _mm256_loadu_si256((const __m256i*)q8_x[b].qs);

            __m256i qw0 = _mm256_loadu_si256((const __m256i*)row0[b].qs), qw1 = _mm256_loadu_si256((const __m256i*)row1[b].qs);
            __m256i qw2 = _mm256_loadu_si256((const __m256i*)row2[b].qs), qw3 = _mm256_loadu_si256((const __m256i*)row3[b].qs);
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), mul_sum_i8_pairs_float_avx2(qw0, qx), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), mul_sum_i8_pairs_float_avx2(qw1, qx), acc1);
            acc2 = _mm256_fmadd_ps(_mm256_set1_ps(d2), mul_sum_i8_pairs_float_avx2(qw2, qx), acc2);
            acc3 = _mm256_fmadd_ps(_mm256_set1_ps(d3), mul_sum_i8_pairs_float_avx2(qw3, qx), acc3);

            __m256i qw4 = _mm256_loadu_si256((const __m256i*)row4[b].qs), qw5 = _mm256_loadu_si256((const __m256i*)row5[b].qs);
            __m256i qw6 = _mm256_loadu_si256((const __m256i*)row6[b].qs), qw7 = _mm256_loadu_si256((const __m256i*)row7[b].qs);
            acc4 = _mm256_fmadd_ps(_mm256_set1_ps(d4), mul_sum_i8_pairs_float_avx2(qw4, qx), acc4);
            acc5 = _mm256_fmadd_ps(_mm256_set1_ps(d5), mul_sum_i8_pairs_float_avx2(qw5, qx), acc5);
            acc6 = _mm256_fmadd_ps(_mm256_set1_ps(d6), mul_sum_i8_pairs_float_avx2(qw6, qx), acc6);
            acc7 = _mm256_fmadd_ps(_mm256_set1_ps(d7), mul_sum_i8_pairs_float_avx2(qw7, qx), acc7);
        }
        __m128 h0 = _mm_add_ps(_mm256_castps256_ps128(acc0), _mm256_extractf128_ps(acc0, 1));
        __m128 h1 = _mm_add_ps(_mm256_castps256_ps128(acc1), _mm256_extractf128_ps(acc1, 1));
        __m128 h2 = _mm_add_ps(_mm256_castps256_ps128(acc2), _mm256_extractf128_ps(acc2, 1));
        __m128 h3 = _mm_add_ps(_mm256_castps256_ps128(acc3), _mm256_extractf128_ps(acc3, 1));
        __m128 h4 = _mm_add_ps(_mm256_castps256_ps128(acc4), _mm256_extractf128_ps(acc4, 1));
        __m128 h5 = _mm_add_ps(_mm256_castps256_ps128(acc5), _mm256_extractf128_ps(acc5, 1));
        __m128 h6 = _mm_add_ps(_mm256_castps256_ps128(acc6), _mm256_extractf128_ps(acc6, 1));
        __m128 h7 = _mm_add_ps(_mm256_castps256_ps128(acc7), _mm256_extractf128_ps(acc7, 1));

        __m128 sum01 = _mm_hadd_ps(h0, h1);
        __m128 sum23 = _mm_hadd_ps(h2, h3);
        __m128 sum45 = _mm_hadd_ps(h4, h5);
        __m128 sum67 = _mm_hadd_ps(h6, h7);
        __m128 sum0123 = _mm_hadd_ps(sum01, sum23);
        __m128 sum4567 = _mm_hadd_ps(sum45, sum67);

        if (rowMask) {
            float r_out[8];
            _mm_storeu_ps(r_out, sum0123);
            _mm_storeu_ps(r_out + 4, sum4567);
            for (int k = 0; k < 8; k++) {
                y[r + k] = rowMask[r + k] ? r_out[k] : 0.0f;
            }
        } else {
            _mm_storeu_ps(y + r, sum0123);
            _mm_storeu_ps(y + r + 4, sum4567);
        }
#else
        for (int k = 0; k < 8; k++) {
            int64_t rk = r + k;
            if (rowMask && !rowMask[rk]) { y[rk] = 0.0f; continue; }
            const RmdlBlockQ8_0* rrow = wBlocks + rk * nb;
            float total = 0.0f;
            for (int64_t i = 0; i < n_act; i++) {
                int64_t b = act_b[i];
                float d = rmdlFastFp16ToFloat(rrow[b].d) * d_x[b];
                int32_t dot = 0;
                for (int m = 0; m < 32; m++) dot += (int32_t)rrow[b].qs[m] * (int32_t)q8_x[b].qs[m];
                total += (float)dot * d;
            }
            y[rk] = total;
        }
#endif
    }
    for (int64_t remJ = nRows8 * 8; remJ < outDim; remJ++) {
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
            for (int m = 0; m < 32; m++) dot += (int32_t)row[b].qs[m] * (int32_t)q8_x[b].qs[m];
            total += (float)dot * d;
        }
        y[remJ] = total;
#endif
    }
    // Scratch buffers are thread-local and reused — no free here.
}

void rmdlGemvQ8_0(const float* x, const void* weightBlocks, float* y, int64_t inDim, int64_t outDim) {
    rmdlGemvQ8_0_Masked(x, weightBlocks, y, inDim, outDim, NULL);
}

void rmdlGemvQ4_0_Masked(const float* x, const void* weightBlocks, float* y, int64_t inDim, int64_t outDim, const uint8_t* rowMask) {
    if (!x || !weightBlocks || !y || inDim <= 0 || outDim <= 0) return;
    int64_t nb = inDim / 32;
    if (nb <= 0) return;

    // Shared thread-local scratch cache (defined at file scope above the
    // Q8_0 kernel). Same layout, no per-call malloc.
    RmdlScratch sc4 = rmdlGemvScratchForThread(nb);
    if (!sc4.q8 || !sc4.dx || !sc4.act) return;
#define q8_x (sc4.q8)
#define d_x (sc4.dx)
#define act_b (sc4.act)
    quantizeRowQ8_0(x, sc4.q8, inDim);
    int64_t n_act = 0;
    for (int64_t b = 0; b < nb; b++) {
        sc4.dx[b] = rmdlFastFp16ToFloat(sc4.q8[b].d);
        if (sc4.dx[b] != 0.0f) sc4.act[n_act++] = (int16_t)b;
    }
    if (n_act == 0) {
        memset(y, 0, (size_t)outDim * sizeof(float));
        return;
    }

    const RmdlBlockQ4_0* wBlocks = (const RmdlBlockQ4_0*)weightBlocks;
    int64_t nRows8 = outDim / 8;
#if defined(_OPENMP)
    long j;
#pragma omp parallel for schedule(static)
    for (j = 0; j < (long)nRows8; j++) {
#else
    for (int64_t j = 0; j < nRows8; j++) {
#endif
        int64_t r = (int64_t)j * 8;
        if (rowMask && !rowMask[r] && !rowMask[r+1] && !rowMask[r+2] && !rowMask[r+3] &&
            !rowMask[r+4] && !rowMask[r+5] && !rowMask[r+6] && !rowMask[r+7]) {
            memset(y + r, 0, 8 * sizeof(float));
            continue;
        }
#if defined(RUDY_HAS_AVX2)
        const RmdlBlockQ4_0* row0 = wBlocks + (r + 0) * nb;
        const RmdlBlockQ4_0* row1 = wBlocks + (r + 1) * nb;
        const RmdlBlockQ4_0* row2 = wBlocks + (r + 2) * nb;
        const RmdlBlockQ4_0* row3 = wBlocks + (r + 3) * nb;
        const RmdlBlockQ4_0* row4 = wBlocks + (r + 4) * nb;
        const RmdlBlockQ4_0* row5 = wBlocks + (r + 5) * nb;
        const RmdlBlockQ4_0* row6 = wBlocks + (r + 6) * nb;
        const RmdlBlockQ4_0* row7 = wBlocks + (r + 7) * nb;

        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
        __m256 acc4 = _mm256_setzero_ps(), acc5 = _mm256_setzero_ps();
        __m256 acc6 = _mm256_setzero_ps(), acc7 = _mm256_setzero_ps();
        const __m256i off = _mm256_set1_epi8(8);

        for (int64_t i = 0; i < n_act; i++) {
            int64_t b = act_b[i];
            if (i + 4 < n_act) {
                int64_t nb_next = act_b[i + 4];
                _mm_prefetch((const char*)(&row0[nb_next]), _MM_HINT_T0);
                _mm_prefetch((const char*)(&row4[nb_next]), _MM_HINT_T0);
            }
            float dx = d_x[b];
            float d0 = rmdlFastFp16ToFloat(row0[b].d) * dx, d1 = rmdlFastFp16ToFloat(row1[b].d) * dx;
            float d2 = rmdlFastFp16ToFloat(row2[b].d) * dx, d3 = rmdlFastFp16ToFloat(row3[b].d) * dx;
            float d4 = rmdlFastFp16ToFloat(row4[b].d) * dx, d5 = rmdlFastFp16ToFloat(row5[b].d) * dx;
            float d6 = rmdlFastFp16ToFloat(row6[b].d) * dx, d7 = rmdlFastFp16ToFloat(row7[b].d) * dx;

            __m256i qx  = _mm256_loadu_si256((const __m256i*)q8_x[b].qs);

            __m256i qw0 = _mm256_sub_epi8(bytes_from_nibbles_32(row0[b].qs), off);
            __m256i qw1 = _mm256_sub_epi8(bytes_from_nibbles_32(row1[b].qs), off);
            __m256i qw2 = _mm256_sub_epi8(bytes_from_nibbles_32(row2[b].qs), off);
            __m256i qw3 = _mm256_sub_epi8(bytes_from_nibbles_32(row3[b].qs), off);
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), mul_sum_i8_pairs_float_avx2(qw0, qx), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), mul_sum_i8_pairs_float_avx2(qw1, qx), acc1);
            acc2 = _mm256_fmadd_ps(_mm256_set1_ps(d2), mul_sum_i8_pairs_float_avx2(qw2, qx), acc2);
            acc3 = _mm256_fmadd_ps(_mm256_set1_ps(d3), mul_sum_i8_pairs_float_avx2(qw3, qx), acc3);

            __m256i qw4 = _mm256_sub_epi8(bytes_from_nibbles_32(row4[b].qs), off);
            __m256i qw5 = _mm256_sub_epi8(bytes_from_nibbles_32(row5[b].qs), off);
            __m256i qw6 = _mm256_sub_epi8(bytes_from_nibbles_32(row6[b].qs), off);
            __m256i qw7 = _mm256_sub_epi8(bytes_from_nibbles_32(row7[b].qs), off);
            acc4 = _mm256_fmadd_ps(_mm256_set1_ps(d4), mul_sum_i8_pairs_float_avx2(qw4, qx), acc4);
            acc5 = _mm256_fmadd_ps(_mm256_set1_ps(d5), mul_sum_i8_pairs_float_avx2(qw5, qx), acc5);
            acc6 = _mm256_fmadd_ps(_mm256_set1_ps(d6), mul_sum_i8_pairs_float_avx2(qw6, qx), acc6);
            acc7 = _mm256_fmadd_ps(_mm256_set1_ps(d7), mul_sum_i8_pairs_float_avx2(qw7, qx), acc7);
        }
        __m128 h0 = _mm_add_ps(_mm256_castps256_ps128(acc0), _mm256_extractf128_ps(acc0, 1));
        __m128 h1 = _mm_add_ps(_mm256_castps256_ps128(acc1), _mm256_extractf128_ps(acc1, 1));
        __m128 h2 = _mm_add_ps(_mm256_castps256_ps128(acc2), _mm256_extractf128_ps(acc2, 1));
        __m128 h3 = _mm_add_ps(_mm256_castps256_ps128(acc3), _mm256_extractf128_ps(acc3, 1));
        __m128 h4 = _mm_add_ps(_mm256_castps256_ps128(acc4), _mm256_extractf128_ps(acc4, 1));
        __m128 h5 = _mm_add_ps(_mm256_castps256_ps128(acc5), _mm256_extractf128_ps(acc5, 1));
        __m128 h6 = _mm_add_ps(_mm256_castps256_ps128(acc6), _mm256_extractf128_ps(acc6, 1));
        __m128 h7 = _mm_add_ps(_mm256_castps256_ps128(acc7), _mm256_extractf128_ps(acc7, 1));

        __m128 sum01 = _mm_hadd_ps(h0, h1);
        __m128 sum23 = _mm_hadd_ps(h2, h3);
        __m128 sum45 = _mm_hadd_ps(h4, h5);
        __m128 sum67 = _mm_hadd_ps(h6, h7);
        __m128 sum0123 = _mm_hadd_ps(sum01, sum23);
        __m128 sum4567 = _mm_hadd_ps(sum45, sum67);

        if (rowMask) {
            float r_out[8];
            _mm_storeu_ps(r_out, sum0123);
            _mm_storeu_ps(r_out + 4, sum4567);
            for (int k = 0; k < 8; k++) {
                y[r + k] = rowMask[r + k] ? r_out[k] : 0.0f;
            }
        } else {
            _mm_storeu_ps(y + r, sum0123);
            _mm_storeu_ps(y + r + 4, sum4567);
        }
#else
        for (int k = 0; k < 8; k++) {
            int64_t rk = r + k;
            if (rowMask && !rowMask[rk]) { y[rk] = 0.0f; continue; }
            const RmdlBlockQ4_0* rrow = wBlocks + rk * nb;
            float total = 0.0f;
            for (int64_t i = 0; i < n_act; i++) {
                int64_t b = act_b[i];
                float d = rmdlFastFp16ToFloat(rrow[b].d) * d_x[b];
                int32_t dot = 0;
                for (int m = 0; m < 16; m++) {
                    dot += ((int32_t)(rrow[b].qs[m] & 0x0F) - 8) * (int32_t)q8_x[b].qs[m] +
                           ((int32_t)(rrow[b].qs[m] >> 4) - 8) * (int32_t)q8_x[b].qs[m + 16];
                }
                total += (float)dot * d;
            }
            y[rk] = total;
        }
#endif
    }
    for (int64_t remJ = nRows8 * 8; remJ < outDim; remJ++) {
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
            for (int m = 0; m < 16; m++) {
                dot += ((int32_t)(row[b].qs[m] & 0x0F) - 8) * (int32_t)q8_x[b].qs[m] +
                       ((int32_t)(row[b].qs[m] >> 4) - 8) * (int32_t)q8_x[b].qs[m + 16];
            }
            total += (float)dot * d;
        }
        y[remJ] = total;
#endif
    }
    // Scratch buffers are thread-local and reused — no free here.
#undef q8_x
#undef d_x
#undef act_b
}

void rmdlGemvQ4_0(const float* x, const void* weightBlocks, float* y, int64_t inDim, int64_t outDim) {
    rmdlGemvQ4_0_Masked(x, weightBlocks, y, inDim, outDim, NULL);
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

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#endif

typedef int (*fn_cuda_is_avail)(void);
typedef void* (*fn_cuda_rmdl_alloc)(size_t);
typedef void (*fn_cuda_rmdl_free)(void*);
typedef int (*fn_cuda_rmdl_upload)(void*, const void*, size_t);
typedef int (*fn_cuda_rmdl_gemv)(const float*, const void*, float*, int, int, const unsigned char*);
typedef int (*fn_cuda_rmdl_group)(const float*, int, const void**, float**, const int*, const unsigned char**, int, int);

#ifdef _WIN32
static HMODULE g_rmdlCudaDll = NULL;
#else
static void* g_rmdlCudaDll = NULL;
#endif

static fn_cuda_is_avail g_cudaRmdlIsAvail = NULL;
static fn_cuda_rmdl_alloc g_cudaRmdlAlloc = NULL;
static fn_cuda_rmdl_free g_cudaRmdlFree = NULL;
static fn_cuda_rmdl_upload g_cudaRmdlUpload = NULL;
typedef int (*fn_cuda_rmdl_upload_async)(void* devDst, const void* hostSrc, size_t bytes);
typedef int (*fn_cuda_rmdl_upload_sync)(void);
static fn_cuda_rmdl_upload_async g_cudaRmdlUploadAsync = NULL;
static fn_cuda_rmdl_upload_sync g_cudaRmdlUploadSync = NULL;
static fn_cuda_rmdl_gemv g_cudaRmdlGemvQ4 = NULL;
static fn_cuda_rmdl_gemv g_cudaRmdlGemvQ8 = NULL;
static fn_cuda_rmdl_gemv g_cudaRmdlGemvQ4Fast = NULL;
static fn_cuda_rmdl_gemv g_cudaRmdlGemvQ8Fast = NULL;
static fn_cuda_rmdl_group g_cudaRmdlGemvQ4Group = NULL;
static fn_cuda_rmdl_group g_cudaRmdlGemvQ8Group = NULL;
typedef int (*fn_cuda_rmdl_ffn_q4)(const float* h_norm, const void* d_wGate, const void* d_wUp, const void* d_wDown, float* h_out, int inDim, int ffnDim, float dendAlpha);
static fn_cuda_rmdl_ffn_q4 g_cudaRmdlFfnQ4 = NULL;

typedef int (*fn_cuda_rmdl_resident_init)(
    int n_layers, int max_seq_len, int dim,
    int n_heads, int n_kv_heads, int head_dim, int kv_dim,
    int rope_dim, int ffn_dim, int vocab_size,
    float norm_eps, float rope_theta, float scale_res, float scale_embd, float scale_lmhead);
typedef void (*fn_cuda_rmdl_resident_free)(void);
typedef void (*fn_cuda_rmdl_resident_clear_kv)(void);
typedef int (*fn_cuda_rmdl_resident_upload_layer_norms)(
    int layer, const float* h_attn_norm, const float* h_ffn_norm,
    const float* h_q_norm, const float* h_k_norm);
typedef int (*fn_cuda_rmdl_resident_upload_out_norm)(const float* h_out_norm);
typedef int (*fn_cuda_rmdl_resident_stage_h)(const float* h_embd);
typedef int (*fn_cuda_rmdl_resident_dequant_embd)(const void* d_embd, int64_t tokenId);
typedef int (*fn_cuda_rmdl_resident_forward_layer)(
    int layer, int pos,
    const void* d_wQ, const void* d_wK, const void* d_wV, const void* d_wOut,
    const void* d_wGate, const void* d_wUp, const void* d_wDown, float dendAlpha,
    int is_out_q4, int is_down_q4);
typedef int (*fn_cuda_rmdl_resident_forward_finish)(
    const void* d_lmhead, int is_q4, float* h_logits);
typedef int (*fn_cuda_rmdl_resident_register_layer)(
    int layer,
    const void* d_wQ, const void* d_wK, const void* d_wV, const void* d_wOut,
    const void* d_wGate, const void* d_wUp, const void* d_wDown, float dendAlpha,
    int is_out_q4, int is_down_q4);
typedef int (*fn_cuda_rmdl_resident_register_head)(
    const void* d_lmhead, int is_lmhead_q4, const void* d_embd, int is_embd_q8);
typedef int (*fn_cuda_rmdl_resident_forward_token)(
    int64_t tokenId, int pos, float* outLogits);
typedef int (*fn_cuda_rmdl_resident_prefill_sequence)(
    const int64_t* tokenIds, int count, int startPos, float* outLogits);
typedef float* (*fn_cuda_rmdl_resident_get_pinned_logits)(void);
typedef void (*fn_cuda_rmdl_resident_set_passive_active)(
    float neuron_thresh, uint64_t skip_mask, int skip_interval, int early_exit);

static fn_cuda_rmdl_resident_init g_cudaResidentInit = NULL;
static fn_cuda_rmdl_resident_free g_cudaResidentFree = NULL;
static fn_cuda_rmdl_resident_clear_kv g_cudaResidentClearKv = NULL;
static fn_cuda_rmdl_resident_upload_layer_norms g_cudaResidentUploadLayerNorms = NULL;
static fn_cuda_rmdl_resident_upload_out_norm g_cudaResidentUploadOutNorm = NULL;
static fn_cuda_rmdl_resident_stage_h g_cudaResidentStageH = NULL;
static fn_cuda_rmdl_resident_dequant_embd g_cudaResidentDequantEmbd = NULL;
static fn_cuda_rmdl_resident_forward_layer g_cudaResidentForwardLayer = NULL;
static fn_cuda_rmdl_resident_forward_finish g_cudaResidentForwardFinish = NULL;
static fn_cuda_rmdl_resident_register_layer g_cudaResidentRegisterLayer = NULL;
static fn_cuda_rmdl_resident_register_head g_cudaResidentRegisterHead = NULL;
static fn_cuda_rmdl_resident_forward_token g_cudaResidentForwardToken = NULL;
static fn_cuda_rmdl_resident_prefill_sequence g_cudaResidentPrefillSequence = NULL;
static fn_cuda_rmdl_resident_get_pinned_logits g_cudaResidentGetPinnedLogits = NULL;
static fn_cuda_rmdl_resident_set_passive_active g_cudaResidentSetPassiveActive = NULL;

static bool g_rmdlCudaInitAttempted = false;
static bool g_rmdlCudaReady = false;

bool rmdlCudaIsAvailable(void) {
    if (g_rmdlCudaInitAttempted) return g_rmdlCudaReady;
    g_rmdlCudaInitAttempted = true;

#ifdef _WIN32
    /* B-6: RUDY_CUDA_LIB is an operator override, so it stays, but it is
     * resolved to an absolute path; the implicit candidates are the deployment
     * layout (beside rudy.exe) and the per-user install directory. The old bare
     * "rudy_cuda.dll" and "build\\Release\\..." loads let any writable working
     * directory choose the binary. */
    const char* envLib = getenv("RUDY_CUDA_LIB");
    if (envLib && envLib[0] != '\0') g_rmdlCudaDll = (HMODULE)rudyLoadLibrarySafe(envLib, 0);
    if (!g_rmdlCudaDll) g_rmdlCudaDll = (HMODULE)rudyLoadLibraryBesideExecutable("rudy_cuda.dll", 0);
    // %LOCALAPPDATA%\rudy\bin\rudy_cuda.dll (per-user install, no admin needed)
    if (!g_rmdlCudaDll) {
        const char* localApp = getenv("LOCALAPPDATA");
        if (localApp && localApp[0] != '\0') {
            char cand2[MAX_PATH];
            _snprintf(cand2, sizeof(cand2), "%s\\rudy\\bin\\rudy_cuda.dll", localApp);
            cand2[sizeof(cand2) - 1] = '\0';
            g_rmdlCudaDll = (HMODULE)rudyLoadLibrarySafe(cand2, 0);
        }
    }

    if (g_rmdlCudaDll != NULL) {
        g_cudaRmdlIsAvail = (fn_cuda_is_avail)GetProcAddress(g_rmdlCudaDll, "rudy_cuda_is_available");
        g_cudaRmdlAlloc = (fn_cuda_rmdl_alloc)GetProcAddress(g_rmdlCudaDll, "rudy_cuda_rmdl_alloc");
        g_cudaRmdlFree = (fn_cuda_rmdl_free)GetProcAddress(g_rmdlCudaDll, "rudy_cuda_rmdl_free");
        g_cudaRmdlUpload = (fn_cuda_rmdl_upload)GetProcAddress(g_rmdlCudaDll, "rudy_cuda_rmdl_upload");
        g_cudaRmdlUploadAsync = (fn_cuda_rmdl_upload_async)GetProcAddress(g_rmdlCudaDll, "rudy_cuda_rmdl_upload_async");
        g_cudaRmdlUploadSync = (fn_cuda_rmdl_upload_sync)GetProcAddress(g_rmdlCudaDll, "rudy_cuda_rmdl_upload_sync");
        g_cudaRmdlGemvQ4 = (fn_cuda_rmdl_gemv)GetProcAddress(g_rmdlCudaDll, "rudy_cuda_rmdl_gemv_q4_0");
        g_cudaRmdlGemvQ8 = (fn_cuda_rmdl_gemv)GetProcAddress(g_rmdlCudaDll, "rudy_cuda_rmdl_gemv_q8_0");
        // Fast path (pinned staging + dedicated stream, no attr probing).
        // Optional: old rudy_cuda.dll keeps working via the legacy symbols above.
        g_cudaRmdlGemvQ4Fast = (fn_cuda_rmdl_gemv)GetProcAddress(g_rmdlCudaDll, "rudy_cuda_rmdl_gemv_q4_0_fast");
        g_cudaRmdlGemvQ8Fast = (fn_cuda_rmdl_gemv)GetProcAddress(g_rmdlCudaDll, "rudy_cuda_rmdl_gemv_q8_0_fast");
        // Resident device path (zero host traffic between GEMVs).
        // Optional: old rudy_cuda.dll keeps working via the legacy symbols above.
        g_cudaRmdlGemvQ4Group = (fn_cuda_rmdl_group)GetProcAddress(g_rmdlCudaDll, "rudy_cuda_rmdl_gemv_q4_0_group");
        g_cudaRmdlGemvQ8Group = (fn_cuda_rmdl_group)GetProcAddress(g_rmdlCudaDll, "rudy_cuda_rmdl_gemv_q8_0_group");
        g_cudaRmdlFfnQ4 = (fn_cuda_rmdl_ffn_q4)GetProcAddress(g_rmdlCudaDll, "rudy_cuda_rmdl_ffn_q4_0");

        // 100% Resident VRAM Pipeline symbols
        g_cudaResidentInit = (fn_cuda_rmdl_resident_init)GetProcAddress(g_rmdlCudaDll, "rudy_cuda_rmdl_resident_init");
        g_cudaResidentFree = (fn_cuda_rmdl_resident_free)GetProcAddress(g_rmdlCudaDll, "rudy_cuda_rmdl_resident_free");
        g_cudaResidentClearKv = (fn_cuda_rmdl_resident_clear_kv)GetProcAddress(g_rmdlCudaDll, "rudy_cuda_rmdl_resident_clear_kv");
        g_cudaResidentUploadLayerNorms = (fn_cuda_rmdl_resident_upload_layer_norms)GetProcAddress(g_rmdlCudaDll, "rudy_cuda_rmdl_resident_upload_layer_norms");
        g_cudaResidentUploadOutNorm = (fn_cuda_rmdl_resident_upload_out_norm)GetProcAddress(g_rmdlCudaDll, "rudy_cuda_rmdl_resident_upload_out_norm");
        g_cudaResidentStageH = (fn_cuda_rmdl_resident_stage_h)GetProcAddress(g_rmdlCudaDll, "rudy_cuda_rmdl_resident_stage_h");
        g_cudaResidentDequantEmbd = (fn_cuda_rmdl_resident_dequant_embd)GetProcAddress(g_rmdlCudaDll, "rudy_cuda_rmdl_resident_dequant_embd");
        g_cudaResidentForwardLayer = (fn_cuda_rmdl_resident_forward_layer)GetProcAddress(g_rmdlCudaDll, "rudy_cuda_rmdl_resident_forward_layer");
        g_cudaResidentForwardFinish = (fn_cuda_rmdl_resident_forward_finish)GetProcAddress(g_rmdlCudaDll, "rudy_cuda_rmdl_resident_forward_finish");
        g_cudaResidentRegisterLayer = (fn_cuda_rmdl_resident_register_layer)GetProcAddress(g_rmdlCudaDll, "rudy_cuda_rmdl_resident_register_layer");
        g_cudaResidentRegisterHead = (fn_cuda_rmdl_resident_register_head)GetProcAddress(g_rmdlCudaDll, "rudy_cuda_rmdl_resident_register_head");
        g_cudaResidentForwardToken = (fn_cuda_rmdl_resident_forward_token)GetProcAddress(g_rmdlCudaDll, "rudy_cuda_rmdl_resident_forward_token");
        g_cudaResidentPrefillSequence = (fn_cuda_rmdl_resident_prefill_sequence)GetProcAddress(g_rmdlCudaDll, "rudy_cuda_rmdl_resident_prefill_sequence");
        g_cudaResidentGetPinnedLogits = (fn_cuda_rmdl_resident_get_pinned_logits)GetProcAddress(g_rmdlCudaDll, "rudy_cuda_rmdl_resident_get_pinned_logits");
        g_cudaResidentSetPassiveActive = (fn_cuda_rmdl_resident_set_passive_active)GetProcAddress(g_rmdlCudaDll, "rudy_cuda_rmdl_resident_set_passive_active");

        if (g_cudaRmdlIsAvail && g_cudaRmdlIsAvail() && g_cudaRmdlAlloc && g_cudaRmdlFree &&
            g_cudaRmdlUpload && g_cudaRmdlGemvQ4 && g_cudaRmdlGemvQ8) {
            g_rmdlCudaReady = true;
        }
    }
#else
    /* B-6: no "./librudy_cuda.so" - a relative dlopen() lets the working
     * directory choose the library. Prefer beside the executable, then the
     * configured loader path. */
    {
        const char* envLib = getenv("RUDY_CUDA_LIB");
        if (envLib && envLib[0] != '\0') {
            g_rmdlCudaDll = rudyLoadLibrarySafe(envLib, RTLD_NOW | RTLD_GLOBAL);
        }
    }
    if (!g_rmdlCudaDll) {
        g_rmdlCudaDll = rudyLoadLibraryBesideExecutable("librudy_cuda.so", RTLD_NOW | RTLD_GLOBAL);
    }
    if (!g_rmdlCudaDll) {
        g_rmdlCudaDll = rudyLoadLibrarySafe("librudy_cuda.so", RTLD_NOW | RTLD_GLOBAL);
    }
    if (g_rmdlCudaDll != NULL) {
        g_cudaRmdlIsAvail = (fn_cuda_is_avail)dlsym(g_rmdlCudaDll, "rudy_cuda_is_available");
        g_cudaRmdlAlloc = (fn_cuda_rmdl_alloc)dlsym(g_rmdlCudaDll, "rudy_cuda_rmdl_alloc");
        g_cudaRmdlFree = (fn_cuda_rmdl_free)dlsym(g_rmdlCudaDll, "rudy_cuda_rmdl_free");
        g_cudaRmdlUpload = (fn_cuda_rmdl_upload)dlsym(g_rmdlCudaDll, "rudy_cuda_rmdl_upload");
        g_cudaRmdlUploadAsync = (fn_cuda_rmdl_upload_async)dlsym(g_rmdlCudaDll, "rudy_cuda_rmdl_upload_async");
        g_cudaRmdlUploadSync = (fn_cuda_rmdl_upload_sync)dlsym(g_rmdlCudaDll, "rudy_cuda_rmdl_upload_sync");
        g_cudaRmdlGemvQ4 = (fn_cuda_rmdl_gemv)dlsym(g_rmdlCudaDll, "rudy_cuda_rmdl_gemv_q4_0");
        g_cudaRmdlGemvQ8 = (fn_cuda_rmdl_gemv)dlsym(g_rmdlCudaDll, "rudy_cuda_rmdl_gemv_q8_0");
        g_cudaRmdlGemvQ4Fast = (fn_cuda_rmdl_gemv)dlsym(g_rmdlCudaDll, "rudy_cuda_rmdl_gemv_q4_0_fast");
        g_cudaRmdlGemvQ8Fast = (fn_cuda_rmdl_gemv)dlsym(g_rmdlCudaDll, "rudy_cuda_rmdl_gemv_q8_0_fast");
        g_cudaRmdlGemvQ4Group = (fn_cuda_rmdl_group)dlsym(g_rmdlCudaDll, "rudy_cuda_rmdl_gemv_q4_0_group");
        g_cudaRmdlGemvQ8Group = (fn_cuda_rmdl_group)dlsym(g_rmdlCudaDll, "rudy_cuda_rmdl_gemv_q8_0_group");
        g_cudaRmdlFfnQ4 = (fn_cuda_rmdl_ffn_q4)dlsym(g_rmdlCudaDll, "rudy_cuda_rmdl_ffn_q4_0");

        g_cudaResidentInit = (fn_cuda_rmdl_resident_init)dlsym(g_rmdlCudaDll, "rudy_cuda_rmdl_resident_init");
        g_cudaResidentFree = (fn_cuda_rmdl_resident_free)dlsym(g_rmdlCudaDll, "rudy_cuda_rmdl_resident_free");
        g_cudaResidentClearKv = (fn_cuda_rmdl_resident_clear_kv)dlsym(g_rmdlCudaDll, "rudy_cuda_rmdl_resident_clear_kv");
        g_cudaResidentUploadLayerNorms = (fn_cuda_rmdl_resident_upload_layer_norms)dlsym(g_rmdlCudaDll, "rudy_cuda_rmdl_resident_upload_layer_norms");
        g_cudaResidentUploadOutNorm = (fn_cuda_rmdl_resident_upload_out_norm)dlsym(g_rmdlCudaDll, "rudy_cuda_rmdl_resident_upload_out_norm");
        g_cudaResidentStageH = (fn_cuda_rmdl_resident_stage_h)dlsym(g_rmdlCudaDll, "rudy_cuda_rmdl_resident_stage_h");
        g_cudaResidentDequantEmbd = (fn_cuda_rmdl_resident_dequant_embd)dlsym(g_rmdlCudaDll, "rudy_cuda_rmdl_resident_dequant_embd");
        g_cudaResidentForwardLayer = (fn_cuda_rmdl_resident_forward_layer)dlsym(g_rmdlCudaDll, "rudy_cuda_rmdl_resident_forward_layer");
        g_cudaResidentForwardFinish = (fn_cuda_rmdl_resident_forward_finish)dlsym(g_rmdlCudaDll, "rudy_cuda_rmdl_resident_forward_finish");
        g_cudaResidentRegisterLayer = (fn_cuda_rmdl_resident_register_layer)dlsym(g_rmdlCudaDll, "rudy_cuda_rmdl_resident_register_layer");
        g_cudaResidentRegisterHead = (fn_cuda_rmdl_resident_register_head)dlsym(g_rmdlCudaDll, "rudy_cuda_rmdl_resident_register_head");
        g_cudaResidentForwardToken = (fn_cuda_rmdl_resident_forward_token)dlsym(g_rmdlCudaDll, "rudy_cuda_rmdl_resident_forward_token");
        g_cudaResidentPrefillSequence = (fn_cuda_rmdl_resident_prefill_sequence)dlsym(g_rmdlCudaDll, "rudy_cuda_rmdl_resident_prefill_sequence");
        g_cudaResidentGetPinnedLogits = (fn_cuda_rmdl_resident_get_pinned_logits)dlsym(g_rmdlCudaDll, "rudy_cuda_rmdl_resident_get_pinned_logits");
        g_cudaResidentSetPassiveActive = (fn_cuda_rmdl_resident_set_passive_active)dlsym(g_rmdlCudaDll, "rudy_cuda_rmdl_resident_set_passive_active");

        if (g_cudaRmdlIsAvail && g_cudaRmdlIsAvail() && g_cudaRmdlAlloc && g_cudaRmdlFree &&
            g_cudaRmdlUpload && g_cudaRmdlGemvQ4 && g_cudaRmdlGemvQ8) {
            g_rmdlCudaReady = true;
        }
    }
#endif
    return g_rmdlCudaReady;
}

void rmdlCudaFreeWeights(void* devPtr) {
    if (!devPtr) return;
    if (rmdlCudaIsAvailable() && g_cudaRmdlFree) {
        g_cudaRmdlFree(devPtr);
    }
}

bool rmdlTensorUploadToGpu(ObjTensor* t) {
    if (!t || !rmdlCudaIsAvailable()) return false;
    if (t->gpuDevice != NULL) return true; // already uploaded
    if (!t->gpuPointer) {
        static int gp_warn = 0;
        if (gp_warn++ < 3) fprintf(stderr, "[GPU_UPLOAD_FAIL] tensor has no gpuPointer! (t=%p)\n", (void*)t);
        return false;
    }

    uint32_t flags = (uint32_t)t->intParam1;
    // CUDA kernels currently cover Q4_0 and Q8_0 only. Other quant types
    // stay on CPU — dispatch falls back to the AVX2 kernels below.
    if (!(flags & (RMDL_FLAG_Q4_0 | RMDL_FLAG_Q8_0))) {
        static int f_warn = 0;
        if (f_warn++ < 3) fprintf(stderr, "[GPU_UPLOAD_FAIL] unsupported flags=0x%08x (t=%p)\n", flags, (void*)t);
        return false;
    }
    size_t rawLen = 0;
    if (rmdlIsBlockQuantized(flags)) {
        int bSize = rmdlBlockSize(flags);
        size_t bBytes = rmdlBlockBytes(flags);
        rawLen = ((size_t)t->totalElements + (size_t)bSize - 1) / (size_t)bSize * bBytes;
    } else {
        return false;
    }

    if (rawLen == 0) return false;

    void* devPtr = g_cudaRmdlAlloc(rawLen);
    if (!devPtr) {
        static int a_warn = 0;
        if (a_warn++ < 3) fprintf(stderr, "[GPU_UPLOAD_FAIL] g_cudaRmdlAlloc failed for rawLen=%zu\n", rawLen);
        return false;
    }

    bool uploaded = false;
    if (g_cudaRmdlUploadAsync != NULL) {
        uploaded = (g_cudaRmdlUploadAsync(devPtr, t->gpuPointer, rawLen) != 0);
    } else if (g_cudaRmdlUpload != NULL) {
        uploaded = (g_cudaRmdlUpload(devPtr, t->gpuPointer, rawLen) != 0);
    }

    if (!uploaded) {
        g_cudaRmdlFree(devPtr);
        return false;
    }

    // Keep host quantized buffer (t->gpuPointer) alive so CPU fallback,
    // dequantize paths, and mmap tensors keep working. Only the device
    // copy is tracked in gpuDevice and freed by the GC.
    t->gpuDevice = devPtr;
    t->onGpu = true;
    t->intParam3 = 2; // Tag 2: RMDL CUDA weights
    return true;
}

void rmdlCudaUploadSync(void) {
    if (g_cudaRmdlUploadSync != NULL) {
        g_cudaRmdlUploadSync();
    }
}

void rmdlDispatchGemvMasked(const float* x, ObjTensor* W, float* y, int64_t inDim, int64_t outDim, const uint8_t* rowMask) {
    if (!W || !x || !y) return;
    uint32_t f = (uint32_t)W->intParam1;
    float sc = (float)W->scalarParam; if (sc == 0.0f) sc = 1.0f;

    if (W->onGpu && W->gpuDevice != NULL) {
        // Fast path first: engine buffers (h_buf/norm_buf/...) are pageable
        // host, weights are device — skip cudaPointerGetAttributes probing.
        if (f & RMDL_FLAG_Q4_0) {
            if (g_cudaRmdlGemvQ4Fast && g_cudaRmdlGemvQ4Fast(x, W->gpuDevice, y, (int)inDim, (int)outDim, rowMask)) return;
            if (g_cudaRmdlGemvQ4 && g_cudaRmdlGemvQ4(x, W->gpuDevice, y, (int)inDim, (int)outDim, rowMask)) return;
        } else if (f & RMDL_FLAG_Q8_0) {
            if (g_cudaRmdlGemvQ8Fast && g_cudaRmdlGemvQ8Fast(x, W->gpuDevice, y, (int)inDim, (int)outDim, rowMask)) return;
            if (g_cudaRmdlGemvQ8 && g_cudaRmdlGemvQ8(x, W->gpuDevice, y, (int)inDim, (int)outDim, rowMask)) return;
        }
        // CUDA unavailable or kernel failed: fall through to CPU AVX2
        // kernels on the retained host buffer instead of zeroing output.
    }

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

bool rmdlCudaResidentAvailable(void) {
    return rmdlCudaIsAvailable() && g_cudaRmdlGemvQ4Group && g_cudaRmdlGemvQ8Group;
}

// Grouped GEMV: N (weight, out) pairs sharing one input vector. One H2D
// upload + N device GEMVs + N D2H downloads + ONE stream sync. Callers pass
// only GPU-resident Q4_0/Q8_0 tensors; any mixed/other-quant entry returns
// false so the engine falls back to per-tensor dispatch (identical numerics).
bool rmdlCudaGroupGemv(const float* h_x, int64_t inDim,
                        ObjTensor** weights, float** h_outs,
                        int64_t* outDims, const uint8_t** masks, int n) {
    if (!h_x || !weights || !h_outs || !outDims || inDim <= 0 || n <= 0 || n > 16) return false;
    if (!rmdlCudaResidentAvailable()) return false;
    if (inDim > INT_MAX) return false;
    const void* devW[16];
    float* devY[16];
    int outs[16];
    const unsigned char* devM[16];
    int kind = 0; // 4 or 8 once first weight is inspected
    for (int i = 0; i < n; i++) {
        ObjTensor* W = weights[i];
        if (!W || !W->gpuDevice || !h_outs[i] || outDims[i] <= 0 || outDims[i] > INT_MAX) return false;
        uint32_t f = (uint32_t)W->intParam1;
        int k = (f & RMDL_FLAG_Q4_0) ? 4 : ((f & RMDL_FLAG_Q8_0) ? 8 : 0);
        if (!k) return false;
        if (!kind) kind = k;
        else if (kind != k) return false; // one kernel type per group
        devW[i] = W->gpuDevice;
        devY[i] = h_outs[i]; // DLL aliases device staging internally; treats as host out
        outs[i] = (int)outDims[i];
        devM[i] = masks ? masks[i] : NULL;
    }
    fn_cuda_rmdl_group fn = (kind == 4) ? g_cudaRmdlGemvQ4Group : g_cudaRmdlGemvQ8Group;
    return fn(h_x, (int)inDim, devW, (float**)devY, outs, devM, n, 0) != 0;
}

bool rmdlCudaFfnQ4(const float* h_norm, ObjTensor* wGate, ObjTensor* wUp, ObjTensor* wDown,
                   float* h_out, int64_t inDim, int64_t ffnDim, float dendAlpha) {
    if (!h_norm || !wGate || !wUp || !wDown || !h_out || inDim <= 0 || ffnDim <= 0) return false;
    if (!g_cudaRmdlFfnQ4) return false;
    if (!wGate->onGpu || !wGate->gpuDevice) return false;
    if (!wUp->onGpu || !wUp->gpuDevice) return false;
    if (!wDown->onGpu || !wDown->gpuDevice) return false;
    uint32_t fg = (uint32_t)wGate->intParam1;
    uint32_t fu = (uint32_t)wUp->intParam1;
    uint32_t fd = (uint32_t)wDown->intParam1;
    if (!(fg & RMDL_FLAG_Q4_0) || !(fu & RMDL_FLAG_Q4_0) || !(fd & RMDL_FLAG_Q4_0)) return false;
    return g_cudaRmdlFfnQ4(h_norm, wGate->gpuDevice, wUp->gpuDevice, wDown->gpuDevice, h_out, (int)inDim, (int)ffnDim, dendAlpha) != 0;
}

bool rmdlCudaFullResidentAvailable(void) {
    return rmdlCudaIsAvailable() && g_cudaResidentInit && g_cudaResidentForwardLayer && g_cudaResidentForwardFinish;
}

bool rmdlCudaFullResidentInit(int n_layers, int max_seq_len, int dim,
                              int n_heads, int n_kv_heads, int head_dim, int kv_dim,
                              int rope_dim, int ffn_dim, int vocab_size,
                              float norm_eps, float rope_theta, float scale_res, float scale_embd, float scale_lmhead) {
    if (!g_cudaResidentInit) return false;
    return g_cudaResidentInit(n_layers, max_seq_len, dim, n_heads, n_kv_heads, head_dim, kv_dim,
                              rope_dim, ffn_dim, vocab_size, norm_eps, rope_theta, scale_res, scale_embd, scale_lmhead) != 0;
}

void rmdlCudaFullResidentFree(void) {
    if (g_cudaResidentFree) g_cudaResidentFree();
}

void rmdlCudaFullResidentClearKv(void) {
    if (g_cudaResidentClearKv) g_cudaResidentClearKv();
}

bool rmdlCudaFullResidentUploadLayerNorms(int layer, const float* h_attn_norm, const float* h_ffn_norm,
                                          const float* h_q_norm, const float* h_k_norm) {
    if (!g_cudaResidentUploadLayerNorms) return false;
    return g_cudaResidentUploadLayerNorms(layer, h_attn_norm, h_ffn_norm, h_q_norm, h_k_norm) != 0;
}

bool rmdlCudaFullResidentUploadOutNorm(const float* h_out_norm) {
    if (!g_cudaResidentUploadOutNorm) return false;
    return g_cudaResidentUploadOutNorm(h_out_norm) != 0;
}

bool rmdlCudaFullResidentStageH(const float* h_embd) {
    if (!g_cudaResidentStageH) return false;
    return g_cudaResidentStageH(h_embd) != 0;
}

bool rmdlCudaFullResidentDequantEmbd(const void* d_embd, int64_t tokenId) {
    if (!g_cudaResidentDequantEmbd) return false;
    return g_cudaResidentDequantEmbd(d_embd, tokenId) != 0;
}

bool rmdlCudaFullResidentForwardLayer(int layer, int pos,
                                      const void* d_wQ, const void* d_wK, const void* d_wV, const void* d_wOut,
                                      const void* d_wGate, const void* d_wUp, const void* d_wDown, float dendAlpha,
                                      int is_out_q4, int is_down_q4) {
    if (!g_cudaResidentForwardLayer) return false;
    return g_cudaResidentForwardLayer(layer, pos, d_wQ, d_wK, d_wV, d_wOut, d_wGate, d_wUp, d_wDown, dendAlpha, is_out_q4, is_down_q4) != 0;
}

bool rmdlCudaFullResidentForwardFinish(const void* d_lmhead, int is_q4, float* h_logits) {
    if (!g_cudaResidentForwardFinish) return false;
    return g_cudaResidentForwardFinish(d_lmhead, is_q4, h_logits) != 0;
}

bool rmdlCudaFullResidentRegisterLayer(int layer,
                                      const void* d_wQ, const void* d_wK, const void* d_wV, const void* d_wOut,
                                      const void* d_wGate, const void* d_wUp, const void* d_wDown, float dendAlpha,
                                      int is_out_q4, int is_down_q4) {
    if (!g_cudaResidentRegisterLayer) return false;
    return g_cudaResidentRegisterLayer(layer, d_wQ, d_wK, d_wV, d_wOut, d_wGate, d_wUp, d_wDown, dendAlpha, is_out_q4, is_down_q4) != 0;
}

bool rmdlCudaFullResidentRegisterHead(const void* d_lmhead, int is_lmhead_q4, const void* d_embd, int is_embd_q8) {
    if (!g_cudaResidentRegisterHead) return false;
    return g_cudaResidentRegisterHead(d_lmhead, is_lmhead_q4, d_embd, is_embd_q8) != 0;
}

bool rmdlCudaFullResidentForwardToken(int64_t tokenId, int pos, float* outLogits) {
    if (!g_cudaResidentForwardToken) return false;
    return g_cudaResidentForwardToken(tokenId, pos, outLogits) != 0;
}

bool rmdlCudaFullResidentPrefillSequence(const int64_t* tokenIds, int count, int startPos, float* outLogits) {
    if (!g_cudaResidentPrefillSequence) return false;
    return g_cudaResidentPrefillSequence(tokenIds, count, startPos, outLogits) != 0;
}

float* rmdlCudaFullResidentGetPinnedLogits(void) {
    if (!g_cudaResidentGetPinnedLogits) return NULL;
    return g_cudaResidentGetPinnedLogits();
}

void rmdlCudaFullResidentSetPassiveActive(float neuron_thresh, uint64_t skip_mask, int skip_interval, int early_exit) {
    if (g_cudaResidentSetPassiveActive) {
        g_cudaResidentSetPassiveActive(neuron_thresh, skip_mask, skip_interval, early_exit);
    }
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
