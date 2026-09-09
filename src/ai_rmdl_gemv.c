#include "rudy/ai_rmdl_gemv.h"
#include "rudy/ai_model_format.h"
#include "rudy/ai_quant_pack.h"
#include "rudy/object.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    hsum = _mm_hadd_ps(hsum, hsum);
    hsum = _mm_hadd_ps(hsum, hsum);
    sumSq = _mm_cvtss_f32(hsum);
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
            float val = (float)pos * freq;
            float cosVal = cosf(val);
            float sinVal = sinf(val);

            float q0 = qH[ic];
            float q1 = qH[ic + half];
            qH[ic]        = q0 * cosVal - q1 * sinVal;
            qH[ic + half] = q0 * sinVal + q1 * cosVal;
        }
    }

    if (k && nKvHeads > 0) {
        for (int32_t h = 0; h < nKvHeads; h++) {
            float* kH = k + (h * headDim);
            for (int64_t ic = 0; ic < half; ic++) {
                float freq = 1.0f / powf(theta, (float)(ic * 2) / (float)ropeDim);
                float val = (float)pos * freq;
                float cosVal = cosf(val);
                float sinVal = sinf(val);

                float k0 = kH[ic];
                float k1 = kH[ic + half];
                kH[ic]        = k0 * cosVal - k1 * sinVal;
                kH[ic + half] = k0 * sinVal + k1 * cosVal;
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
    hsum = _mm_hadd_ps(hsum, hsum);
    hsum = _mm_hadd_ps(hsum, hsum);
    Sx = _mm_cvtss_f32(hsum);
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
    for (j = 0; j < nRows; j++) {
#else
    for (int64_t j = 0; j < outDim; j++) {
#endif
        const int8_t* row = raw + (int64_t)j * inDim;
        float dot = 0.0f;
#if defined(RUDY_HAS_AVX2)
        __m256 vacc0 = _mm256_setzero_ps();
        __m256 vacc1 = _mm256_setzero_ps();
        int64_t i = 0;
        for (; i + 16 <= inDim; i += 16) {
            __m128i q = _mm_loadu_si128((const __m128i*)(row + i));
            __m256 f_lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q));
            __m256 f_hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q, 8)));
            __m256 vx_lo = _mm256_loadu_ps(x + i);
            __m256 vx_hi = _mm256_loadu_ps(x + i + 8);
            vacc0 = _mm256_fmadd_ps(vx_lo, f_lo, vacc0);
            vacc1 = _mm256_fmadd_ps(vx_hi, f_hi, vacc1);
        }
        __m256 vacc = _mm256_add_ps(vacc0, vacc1);
        __m128 hsum = _mm_add_ps(_mm256_castps256_ps128(vacc), _mm256_extractf128_ps(vacc, 1));
        hsum = _mm_hadd_ps(hsum, hsum);
        hsum = _mm_hadd_ps(hsum, hsum);
        dot = _mm_cvtss_f32(hsum);
        for (; i < inDim; i++) dot += x[i] * (float)row[i];
#else
        for (int64_t i = 0; i < inDim; i++) dot += x[i] * (float)row[i];
#endif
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
            hsum = _mm_hadd_ps(hsum, hsum);
            hsum = _mm_hadd_ps(hsum, hsum);
            dot = _mm_cvtss_f32(hsum);
            for (; i < inDim; i++) dot += x[i] * row[i];
#else
            for (int64_t i = 0; i < inDim; i++) dot += x[i] * row[i];
#endif
        }
        y[j] = dot;
    }
}

static inline float fp16ToFp32Val(uint16_t h) {
    uint32_t sign = (h >> 15) & 0x0001;
    uint32_t exp  = (h >> 10) & 0x001f;
    uint32_t mant = h & 0x03ff;
    if (exp == 0) {
        if (mant == 0) {
            uint32_t res = sign << 31;
            float f; memcpy(&f, &res, 4); return f;
        }
        while (!(mant & 0x0400)) { mant <<= 1; exp--; }
        exp++; mant &= ~0x0400;
    } else if (exp == 31) {
        uint32_t res = (sign << 31) | 0x7f800000 | (mant << 13);
        float f; memcpy(&f, &res, 4); return f;
    }
    exp = exp + (127 - 15);
    mant = mant << 13;
    uint32_t res = (sign << 31) | (exp << 23) | mant;
    float f; memcpy(&f, &res, 4); return f;
}

void quantizeRowQ8_0(const float* x, void* vy, int64_t k) {
    if (!x || !vy || k <= 0) return;
    int64_t nb = (k + 31) / 32;
    RmdlBlockQ8_0* y = (RmdlBlockQ8_0*)vy;
    for (int64_t i = 0; i < nb; i++) {
        float amax = 0.0f;
        const float* src = x + i * 32;
        int count = (k - i * 32 < 32) ? (int)(k - i * 32) : 32;
        for (int j = 0; j < count; j++) {
            float v = fabsf(src[j]);
            if (v > amax) amax = v;
        }
        float d = amax / 127.0f;
        float id = (d > 1e-12f) ? (1.0f / d) : 0.0f;
        y[i].d = rmdlFloatToFp16(d);
        for (int j = 0; j < 32; j++) {
            if (j < count) {
                int q = (int)roundf(src[j] * id);
                if (q > 127) q = 127;
                if (q < -128) q = -128;
                y[i].qs[j] = (int8_t)q;
            } else {
                y[i].qs[j] = 0;
            }
        }
    }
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

void rmdlGemvQ8_0(const float* x, const void* weightBlocks, float* y, int64_t inDim, int64_t outDim) {
    if (!x || !weightBlocks || !y || inDim <= 0 || outDim <= 0) return;
    int64_t nb = inDim / 32;
    if (nb <= 0) return;

    RmdlBlockQ8_0 stack_q8_x[512];
    RmdlBlockQ8_0* q8_x = (nb <= 512) ? stack_q8_x : (RmdlBlockQ8_0*)malloc((size_t)nb * sizeof(RmdlBlockQ8_0));
    if (!q8_x) return;
    quantizeRowQ8_0(x, q8_x, inDim);

    const RmdlBlockQ8_0* wBlocks = (const RmdlBlockQ8_0*)weightBlocks;

#if defined(_OPENMP)
    long nRows = (long)outDim;
    long j;
#pragma omp parallel for schedule(static)
    for (j = 0; j < nRows; j++) {
#else
    for (int64_t j = 0; j < outDim; j++) {
#endif
        const RmdlBlockQ8_0* row = wBlocks + (int64_t)j * nb;

#if defined(RUDY_HAS_AVX2)
        __m256 acc = _mm256_setzero_ps();
        for (int64_t b = 0; b < nb; b++) {
            float d = fp16ToFp32Val(row[b].d) * fp16ToFp32Val(q8_x[b].d);
            const __m256 d_vec = _mm256_set1_ps(d);
            __m256i qw = _mm256_loadu_si256((const __m256i*)row[b].qs);
            __m256i qx = _mm256_loadu_si256((const __m256i*)q8_x[b].qs);
            __m256 q = mul_sum_i8_pairs_float_avx2(qw, qx);
            acc = _mm256_fmadd_ps(d_vec, q, acc);
        }
        __m128 hsum = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
        hsum = _mm_hadd_ps(hsum, hsum);
        hsum = _mm_hadd_ps(hsum, hsum);
        y[j] = _mm_cvtss_f32(hsum);
#else
        float total = 0.0f;
        for (int64_t b = 0; b < nb; b++) {
            float d = fp16ToFp32Val(row[b].d) * fp16ToFp32Val(q8_x[b].d);
            int32_t dot = 0;
            for (int k = 0; k < 32; k++) {
                dot += (int32_t)row[b].qs[k] * (int32_t)q8_x[b].qs[k];
            }
            total += (float)dot * d;
        }
        y[j] = total;
#endif
    }

    if (q8_x != stack_q8_x) free(q8_x);
}

void quantizeRowQ4_0(const float* x, void* vy, int64_t k) {
    if (!x || !vy || k <= 0) return;
    int64_t nb = (k + 31) / 32;
    RmdlBlockQ4_0* y = (RmdlBlockQ4_0*)vy;
    for (int64_t i = 0; i < nb; i++) {
        float amax = 0.0f;
        float maxVal = 0.0f;
        const float* src = x + i * 32;
        int count = (k - i * 32 < 32) ? (int)(k - i * 32) : 32;
        for (int j = 0; j < count; j++) {
            float v = src[j];
            if (amax < fabsf(v)) {
                amax = fabsf(v);
                maxVal = v;
            }
        }
        const float d = maxVal / -8.0f;
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        y[i].d = rmdlFloatToFp16(d);
        for (int j = 0; j < 16; j++) {
            float x0 = (j < count) ? src[j] * id : 0.0f;
            float x1 = (j + 16 < count) ? src[j + 16] * id : 0.0f;
            int q0 = (int)floorf(x0 + 8.5f);
            int q1 = (int)floorf(x1 + 8.5f);
            if (q0 < 0) q0 = 0; if (q0 > 15) q0 = 15;
            if (q1 < 0) q1 = 0; if (q1 > 15) q1 = 15;
            y[i].qs[j] = (uint8_t)(q0 | (q1 << 4));
        }
    }
}

void dequantizeRowQ4_0(const RmdlBlockQ4_0* x, float* y, int64_t k) {
    if (!x || !y || k <= 0) return;
    int64_t nb = (k + 31) / 32;
    for (int64_t i = 0; i < nb; i++) {
        float d = fp16ToFp32Val(x[i].d);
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

void rmdlGemvQ4_0(const float* x, const void* weightBlocks, float* y, int64_t inDim, int64_t outDim) {
    if (!x || !weightBlocks || !y || inDim <= 0 || outDim <= 0) return;
    int64_t nb = inDim / 32;
    if (nb <= 0) return;

    RmdlBlockQ8_0 stack_q8_x[512];
    RmdlBlockQ8_0* q8_x = (nb <= 512) ? stack_q8_x : (RmdlBlockQ8_0*)malloc((size_t)nb * sizeof(RmdlBlockQ8_0));
    if (!q8_x) return;
    quantizeRowQ8_0(x, q8_x, inDim);

    const RmdlBlockQ4_0* wBlocks = (const RmdlBlockQ4_0*)weightBlocks;

#if defined(_OPENMP)
    long nRows = (long)outDim;
    long j;
#pragma omp parallel for schedule(static)
    for (j = 0; j < nRows; j++) {
#else
    for (int64_t j = 0; j < outDim; j++) {
#endif
        const RmdlBlockQ4_0* row = wBlocks + (int64_t)j * nb;

#if defined(RUDY_HAS_AVX2)
        __m256 acc = _mm256_setzero_ps();
        const __m256i off = _mm256_set1_epi8(8);
        for (int64_t b = 0; b < nb; b++) {
            float d = fp16ToFp32Val(row[b].d) * fp16ToFp32Val(q8_x[b].d);
            const __m256 d_vec = _mm256_set1_ps(d);
            __m256i qw = bytes_from_nibbles_32(row[b].qs);
            qw = _mm256_sub_epi8(qw, off);
            __m256i qx = _mm256_loadu_si256((const __m256i*)q8_x[b].qs);
            __m256 q = mul_sum_i8_pairs_float_avx2(qw, qx);
            acc = _mm256_fmadd_ps(d_vec, q, acc);
        }
        __m128 hsum = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
        hsum = _mm_hadd_ps(hsum, hsum);
        hsum = _mm_hadd_ps(hsum, hsum);
        y[j] = _mm_cvtss_f32(hsum);
#else
        float total = 0.0f;
        for (int64_t b = 0; b < nb; b++) {
            float d = fp16ToFp32Val(row[b].d) * fp16ToFp32Val(q8_x[b].d);
            int32_t dot = 0;
            for (int k = 0; k < 16; k++) {
                int32_t v0 = (int32_t)(row[b].qs[k] & 0x0F) - 8;
                int32_t v1 = (int32_t)(row[b].qs[k] >> 4) - 8;
                dot += v0 * (int32_t)q8_x[b].qs[k];
                dot += v1 * (int32_t)q8_x[b].qs[k + 16];
            }
            total += (float)dot * d;
        }
        y[j] = total;
#endif
    }

    if (q8_x != stack_q8_x) free(q8_x);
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
            int q0 = (int)(b & 0x0F);
            if (q0 >= 8) q0 -= 16;
            int q1 = (int)((b >> 4) & 0x0F);
            if (q1 >= 8) q1 -= 16;
            dot += x[i] * (float)q0 + x[i + 1] * (float)q1;
        }
        if (i < inDim) {
            uint8_t b = row[i >> 1];
            int q0 = (int)(b & 0x0F);
            if (q0 >= 8) q0 -= 16;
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
        const uint8_t* row = raw + (int64_t)j * bytesPerRow;
        float dot = 0.0f;
        int64_t i = 0;
        for (; i + 3 < inDim; i += 4) {
            uint8_t b = row[i >> 2];
            for (int p = 0; p < 4; p++) {
                uint8_t code = (b >> (p * 2)) & 0x03;
                if (code == 1) dot += x[i + p];
                else if (code == 2) dot -= x[i + p];
            }
        }
        for (; i < inDim; i++) {
            int p = (int)(i & 3);
            uint8_t code = (row[i >> 2] >> (p * 2)) & 0x03;
            if (code == 1) dot += x[i];
            else if (code == 2) dot -= x[i];
        }
        y[j] = dot * scale;
    }
}

static void rmdlGemvInt2(const float* x, const uint8_t* raw, float scale,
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
        const uint8_t* row = raw + (int64_t)j * bytesPerRow;
        float dot = 0.0f;
        static const float qTable[4] = { 0.0f, 1.0f, -2.0f, -1.0f };
        int64_t i = 0;
        for (; i + 3 < inDim; i += 4) {
            uint8_t b = row[i >> 2];
            dot += x[i + 0] * qTable[b & 3];
            dot += x[i + 1] * qTable[(b >> 2) & 3];
            dot += x[i + 2] * qTable[(b >> 4) & 3];
            dot += x[i + 3] * qTable[(b >> 6) & 3];
        }
        for (; i < inDim; i++) {
            int p = (int)(i & 3);
            uint8_t code = (row[i >> 2] >> (p * 2)) & 3;
            dot += x[i] * qTable[code];
        }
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
        float sum = 0.0f;
        int64_t start = m * wPerBit;
        for (int g = 0; g < wPerBit && (start + g) < inDim; g++) {
            sum += x[start + g];
        }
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

void rmdlDispatchGemv(const float* x, ObjTensor* W, float* y, int64_t inDim, int64_t outDim) {
    if (!W || !x || !y) return;
    uint32_t flags = (uint32_t)W->intParam1;
    float scale = (float)W->scalarParam;
    if (scale == 0.0f) scale = 1.0f;

    if (flags & RMDL_FLAG_Q8_0) {
        rmdlGemvQ8_0(x, W->gpuPointer, y, inDim, outDim);
    } else if (flags & RMDL_FLAG_Q4_0) {
        rmdlGemvQ4_0(x, W->gpuPointer, y, inDim, outDim);
    } else if (flags & RMDL_FLAG_BIT1) {
        rmdlGemv1Bit(x, (const uint8_t*)W->gpuPointer, scale, y, inDim, outDim);
    } else if (flags & (RMDL_FLAG_BIT05 | RMDL_FLAG_BIT025 | RMDL_FLAG_BIT0125)) {
        rmdlGemvSubBit(x, (const uint8_t*)W->gpuPointer, scale, y, inDim, outDim, flags);
    } else if (flags & RMDL_FLAG_TERNARY) {
        rmdlGemvTernary(x, (const uint8_t*)W->gpuPointer, scale, y, inDim, outDim);
    } else if (flags & RMDL_FLAG_INT4) {
        rmdlGemvInt4(x, (const uint8_t*)W->gpuPointer, scale, y, inDim, outDim);
    } else if (flags & RMDL_FLAG_INT2) {
        rmdlGemvInt2(x, (const uint8_t*)W->gpuPointer, scale, y, inDim, outDim);
    } else if (flags & RMDL_FLAG_INT8) {
        rmdlGemvInt8(x, (const int8_t*)W->gpuPointer, scale, y, inDim, outDim);
    } else if (flags & (RMDL_FLAG_FP16 | RMDL_FLAG_BF16)) {
        rmdlGemvFp16(x, (const uint16_t*)W->gpuPointer, y, inDim, outDim);
    } else if (W->data != NULL) {
        rmdlGemvFloat(x, W->data, NULL, y, inDim, outDim);
    } else if (W->gpuPointer != NULL) {
        rmdlGemvFloat(x, NULL, (const float*)W->gpuPointer, y, inDim, outDim);
    }
}

void dequantize1DToFloat(ObjTensor* t, float* out, int64_t count) {
    if (!t || !out || count <= 0) return;
    uint32_t flags = (uint32_t)t->intParam1;
    float scale = (float)t->scalarParam;
    if (scale == 0.0f) scale = 1.0f;

    if (t->data != NULL) {
        for (int64_t i = 0; i < count && i < t->totalElements; i++) out[i] = (float)t->data[i];
    } else if (flags & RMDL_FLAG_Q8_0) {
        const RmdlBlockQ8_0* blocks = (const RmdlBlockQ8_0*)t->gpuPointer;
        if (blocks) {
            int64_t nb = (count + 31) / 32;
            int64_t idx = 0;
            for (int64_t b = 0; b < nb && idx < count; b++) {
                float d = fp16ToFp32Val(blocks[b].d);
                for (int k = 0; k < 32 && idx < count; k++) {
                    out[idx++] = (float)blocks[b].qs[k] * d;
                }
            }
        }
    } else if (flags & RMDL_FLAG_Q4_0) {
        const RmdlBlockQ4_0* blocks = (const RmdlBlockQ4_0*)t->gpuPointer;
        if (blocks) {
            dequantizeRowQ4_0(blocks, out, count);
        }
    } else if (flags & (RMDL_FLAG_FP16 | RMDL_FLAG_BF16)) {
        const uint16_t* raw = (const uint16_t*)t->gpuPointer;
        if (raw) {
            for (int64_t i = 0; i < count && i < t->totalElements; i++) out[i] = fp16ToFp32Val(raw[i]);
        }
    } else if (flags & RMDL_FLAG_INT4) {
        const uint8_t* raw = (const uint8_t*)t->gpuPointer;
        if (raw) {
            for (int64_t i = 0; i < count && i < t->totalElements; i++) {
                uint8_t b = raw[i >> 1];
                int q = (i & 1) ? (int)((b >> 4) & 0x0F) : (int)(b & 0x0F);
                if (q >= 8) q -= 16;
                out[i] = (float)q * scale;
            }
        }
    } else if (flags & RMDL_FLAG_INT2) {
        const uint8_t* raw = (const uint8_t*)t->gpuPointer;
        if (raw) {
            static const float qTable[4] = { 0.0f, 1.0f, -2.0f, -1.0f };
            for (int64_t i = 0; i < count && i < t->totalElements; i++) {
                int p = (int)(i & 3);
                uint8_t code = (raw[i >> 2] >> (p * 2)) & 0x03;
                out[i] = qTable[code] * scale;
            }
        }
    } else if (flags & (RMDL_FLAG_BIT05 | RMDL_FLAG_BIT025 | RMDL_FLAG_BIT0125)) {
        int wPerBit = rmdlSubBitWeightsPerBit(flags);
        const uint8_t* raw = (const uint8_t*)t->gpuPointer;
        if (raw) {
            for (int64_t i = 0; i < count && i < t->totalElements; i++) {
                int64_t bitIdx = i / wPerBit;
                uint8_t byte = raw[bitIdx >> 3];
                int bit = (int)(bitIdx & 7);
                out[i] = (byte & (1 << bit)) ? scale : -scale;
            }
        }
    } else if (flags & RMDL_FLAG_INT8) {
        const int8_t* raw = (const int8_t*)t->gpuPointer;
        if (raw) {
            for (int64_t i = 0; i < count && i < t->totalElements; i++) out[i] = (float)raw[i] * scale;
        }
    } else if (flags & RMDL_FLAG_TERNARY) {
        const uint8_t* raw = (const uint8_t*)t->gpuPointer;
        if (raw) {
            for (int64_t i = 0; i < count && i < t->totalElements; i++) {
                int p = (int)(i & 3);
                uint8_t code = (raw[i >> 2] >> (p * 2)) & 0x03;
                float val = (code == 1) ? 1.0f : ((code == 2) ? -1.0f : 0.0f);
                out[i] = val * scale;
            }
        }
    } else if (flags & RMDL_FLAG_BIT1) {
        const uint8_t* raw = (const uint8_t*)t->gpuPointer;
        if (raw) {
            for (int64_t i = 0; i < count && i < t->totalElements; i++) {
                out[i] = (raw[i / 8] & (1 << (i % 8))) ? scale : -scale;
            }
        }
    } else if (t->gpuPointer != NULL) {
        const float* raw = (const float*)t->gpuPointer;
        for (int64_t i = 0; i < count && i < t->totalElements; i++) out[i] = raw[i];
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
    } else if ((flags & RMDL_FLAG_Q8_0) && emb->gpuPointer != NULL) {
        int64_t nbPerRow = (dim + 31) / 32;
        const RmdlBlockQ8_0* row = ((const RmdlBlockQ8_0*)emb->gpuPointer) + tokenId * nbPerRow;
        for (int64_t b = 0; b < nbPerRow; b++) {
            float d = fp16ToFp32Val(row[b].d);
            for (int k = 0; k < 32; k++) {
                int64_t d_idx = b * 32 + k;
                if (d_idx < dim) out[d_idx] = (float)row[b].qs[k] * d;
            }
        }
    } else if ((flags & RMDL_FLAG_Q4_0) && emb->gpuPointer != NULL) {
        int64_t nbPerRow = (dim + 31) / 32;
        const RmdlBlockQ4_0* row = ((const RmdlBlockQ4_0*)emb->gpuPointer) + tokenId * nbPerRow;
        for (int64_t b = 0; b < nbPerRow; b++) {
            float d = fp16ToFp32Val(row[b].d);
            for (int k = 0; k < 16; k++) {
                int64_t d_idx0 = b * 32 + k;
                int64_t d_idx1 = b * 32 + k + 16;
                int q0 = (int)(row[b].qs[k] & 0x0F) - 8;
                int q1 = (int)(row[b].qs[k] >> 4) - 8;
                if (d_idx0 < dim) out[d_idx0] = (float)q0 * d;
                if (d_idx1 < dim) out[d_idx1] = (float)q1 * d;
            }
        }
    } else if ((flags & (RMDL_FLAG_FP16 | RMDL_FLAG_BF16)) && emb->gpuPointer != NULL) {
        const uint16_t* row = ((const uint16_t*)emb->gpuPointer) + tokenId * dim;
        for (int64_t d = 0; d < dim; d++) out[d] = fp16ToFp32Val(row[d]);
    } else if ((flags & RMDL_FLAG_INT8) && emb->gpuPointer != NULL) {
        const int8_t* row = ((const int8_t*)emb->gpuPointer) + tokenId * dim;
        for (int64_t d = 0; d < dim; d++) out[d] = (float)row[d] * scale;
    } else if ((flags & RMDL_FLAG_INT4) && emb->gpuPointer != NULL) {
        int64_t bytesPerRow = (dim + 1) / 2;
        const uint8_t* row = ((const uint8_t*)emb->gpuPointer) + tokenId * bytesPerRow;
        for (int64_t d = 0; d < dim; d++) {
            uint8_t byte = row[d / 2];
            int q = (d % 2 == 0) ? (int)(byte & 0x0F) : (int)(byte >> 4);
            if (q >= 8) q -= 16;
            out[d] = (float)q * scale;
        }
    } else if ((flags & RMDL_FLAG_INT2) && emb->gpuPointer != NULL) {
        int64_t bytesPerRow = (dim + 3) / 4;
        const uint8_t* row = ((const uint8_t*)emb->gpuPointer) + tokenId * bytesPerRow;
        static const float qTable[4] = { 0.0f, 1.0f, -2.0f, -1.0f };
        for (int64_t d = 0; d < dim; d++) {
            int p = (int)(d & 3);
            uint8_t code = (row[d >> 2] >> (p * 2)) & 0x03;
            out[d] = qTable[code] * scale;
        }
    } else if ((flags & RMDL_FLAG_TERNARY) && emb->gpuPointer != NULL) {
        int64_t bytesPerRow = (dim + 3) / 4;
        const uint8_t* row = ((const uint8_t*)emb->gpuPointer) + tokenId * bytesPerRow;
        for (int64_t d = 0; d < dim; d++) {
            uint8_t byte = row[d / 4];
            uint8_t code = (byte >> ((d % 4) * 2)) & 0x03;
            float v = (code == 1) ? scale : ((code == 2) ? -scale : 0.0f);
            out[d] = v;
        }
    } else if ((flags & RMDL_FLAG_BIT1) && emb->gpuPointer != NULL) {
        int64_t bytesPerRow = (dim + 7) / 8;
        const uint8_t* row = ((const uint8_t*)emb->gpuPointer) + tokenId * bytesPerRow;
        for (int64_t d = 0; d < dim; d++) {
            out[d] = (row[d / 8] & (1 << (d % 8))) ? scale : -scale;
        }
    } else if ((flags & (RMDL_FLAG_BIT05 | RMDL_FLAG_BIT025 | RMDL_FLAG_BIT0125)) && emb->gpuPointer != NULL) {
        int wPerBit = rmdlSubBitWeightsPerBit(flags);
        int64_t numBits = (dim + wPerBit - 1) / wPerBit;
        int64_t bytesPerRow = (numBits + 7) / 8;
        const uint8_t* row = ((const uint8_t*)emb->gpuPointer) + tokenId * bytesPerRow;
        for (int64_t d = 0; d < dim; d++) {
            int64_t bitIdx = d / wPerBit;
            uint8_t byte = row[bitIdx >> 3];
            int bit = (int)(bitIdx & 7);
            out[d] = (byte & (1 << bit)) ? scale : -scale;
        }
    } else if (emb->gpuPointer != NULL) {
        const float* row = ((const float*)emb->gpuPointer) + tokenId * dim;
        for (int64_t d = 0; d < dim; d++) out[d] = row[d];
    } else {
        memset(out, 0, (size_t)dim * sizeof(float));
    }
}
