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

void rmdlDispatchGemv(const float* x, ObjTensor* W, float* y, int64_t inDim, int64_t outDim) {
    if (!W || !x || !y) return;
    uint32_t flags = (uint32_t)W->intParam1;
    float scale = (float)W->scalarParam;
    if (scale == 0.0f) scale = 1.0f;

    if (flags & RMDL_FLAG_Q8_0) {
        rmdlGemvQ8_0(x, W->gpuPointer, y, inDim, outDim);
    } else if (flags & RMDL_FLAG_BIT1) {
        rmdlGemv1Bit(x, (const uint8_t*)W->gpuPointer, scale, y, inDim, outDim);
    } else if (flags & RMDL_FLAG_INT8) {
        rmdlGemvInt8(x, (const int8_t*)W->gpuPointer, scale, y, inDim, outDim);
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
    } else if (flags & RMDL_FLAG_FP16) {
        const uint16_t* raw = (const uint16_t*)t->gpuPointer;
        if (raw) {
            for (int64_t i = 0; i < count && i < t->totalElements; i++) out[i] = fp16ToFp32Val(raw[i]);
        }
    } else if (flags & RMDL_FLAG_INT8) {
        const int8_t* raw = (const int8_t*)t->gpuPointer;
        if (raw) {
            for (int64_t i = 0; i < count && i < t->totalElements; i++) out[i] = (float)raw[i] * scale;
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
