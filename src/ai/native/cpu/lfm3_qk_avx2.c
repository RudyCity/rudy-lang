#include "rudy/ai/native/cpu/lfm3_qk_avx2.h"
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if (defined(_WIN32) && (defined(_M_X64) || defined(_M_IX86))) || \
    (!defined(_WIN32) && (defined(__GNUC__) || defined(__clang__)) && \
     (defined(__x86_64__) || defined(__i386__)))
#define RUDY_LFM3_HOST_AVX2_BUILD 1
#include <immintrin.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
/* GCC/Clang x86 can compile this function per-target without enabling
 * AVX2 for unrelated code. The OS restores YMM state if the runtime
 * feature query is true, so older CPUs safely use scalar fallback. */
#define RUDY_LFM3_TARGET_AVX2 __attribute__((target("avx2")))
#endif

/* Windows checks hardware AVX2 AND OS-enabled XSAVE/YMM state.
 * This translation unit alone is compiled /arch:AVX2 on MSVC x64. */
bool rudy_lfm3_qk_avx2_available(void) {
    /* One atomic feature check per process; environment override must be
     * set before the first inference request (same as worker admission). */
#ifdef _WIN32
    static volatile LONG cached = -1;
    LONG value = InterlockedCompareExchange(&cached, -1, -1);
#else
    static int cached = -1;
    int value = __atomic_load_n(&cached, __ATOMIC_ACQUIRE);
#endif
    if (value == -1) {
        const char* off = getenv("RUDY_LFM3_DISABLE_AVX2");
#ifdef _WIN32
        const LONG enabled = (!off || strcmp(off, "1") != 0) &&
            IsProcessorFeaturePresent(PF_AVX2_INSTRUCTIONS_AVAILABLE);
        const LONG old = InterlockedCompareExchange(
            &cached, enabled ? 1L : 0L, -1L);
        value = old == -1 ? (enabled ? 1L : 0L) : old;
#else
        __builtin_cpu_init();
        const int enabled = (!off || strcmp(off, "1") != 0) &&
            __builtin_cpu_supports("avx2");
        int expected = -1;
        if (!__atomic_compare_exchange_n(&cached, &expected,
                enabled ? 1 : 0, false, __ATOMIC_RELEASE, __ATOMIC_ACQUIRE))
            value = expected;
        else
            value = enabled ? 1 : 0;
#endif
    }
    return value == 1;
}

#ifndef _WIN32
RUDY_LFM3_TARGET_AVX2
#endif
bool rudy_lfm3_q6_k_direct_avx2_enabled(void) {
#ifdef _WIN32
    static volatile LONG cached = -1;
    LONG value = InterlockedCompareExchange(&cached, -1, -1);
#else
    static int cached = -1;
    int value = __atomic_load_n(&cached, __ATOMIC_ACQUIRE);
#endif
    if (value == -1) {
        const char* flag = getenv("RUDY_LFM3_EXPERIMENTAL_Q6_DIRECT_DOT");
        const int enabled =
            flag && strcmp(flag, "1") == 0 && rudy_lfm3_qk_avx2_available();
#ifdef _WIN32
        const LONG old = InterlockedCompareExchange(
            &cached, enabled ? 1L : 0L, -1L);
        value = old == -1 ? (enabled ? 1L : 0L) : old;
#else
        int expected = -1;
        if (!__atomic_compare_exchange_n(
                &cached, &expected, enabled ? 1 : 0, false,
                __ATOMIC_RELEASE, __ATOMIC_ACQUIRE))
            value = expected;
        else
            value = enabled ? 1 : 0;
#endif
    }
    return value == 1;
}

#ifndef _WIN32
RUDY_LFM3_TARGET_AVX2
#endif
bool rudy_lfm3_qk_avx2_dot256(const float* weight,
                              const float* activation,
                              double* out_dot) {
    if (!weight || !activation || !out_dot) return false;
    const __m256 abs_mask = _mm256_castsi256_ps(
        _mm256_set1_epi32(0x7fffffff));
    const __m256 finite_limit = _mm256_set1_ps(FLT_MAX);
    __m256d sumlo = _mm256_setzero_pd();
    __m256d sumhi = _mm256_setzero_pd();
    for (unsigned i = 0; i < 256u; i += 8u) {
        const __m256 wf = _mm256_loadu_ps(weight + i);
        const __m256 af = _mm256_loadu_ps(activation + i);
        const __m256 wok = _mm256_cmp_ps(
            _mm256_and_ps(wf, abs_mask), finite_limit, _CMP_LE_OQ);
        const __m256 aok = _mm256_cmp_ps(
            _mm256_and_ps(af, abs_mask), finite_limit, _CMP_LE_OQ);
        if (_mm256_movemask_ps(_mm256_and_ps(wok, aok)) != 255)
            return false;
        const __m256d wl = _mm256_cvtps_pd(_mm256_castps256_ps128(wf));
        const __m256d al = _mm256_cvtps_pd(_mm256_castps256_ps128(af));
        const __m256d wh = _mm256_cvtps_pd(_mm256_extractf128_ps(wf, 1));
        const __m256d ah = _mm256_cvtps_pd(_mm256_extractf128_ps(af, 1));
        sumlo = _mm256_add_pd(sumlo, _mm256_mul_pd(wl, al));
        sumhi = _mm256_add_pd(sumhi, _mm256_mul_pd(wh, ah));
    }
    double lo[4], hi[4];
    _mm256_storeu_pd(lo, sumlo);
    _mm256_storeu_pd(hi, sumhi);
    double sum = 0.0;
    for (unsigned k = 0; k < 4u; ++k) sum += lo[k] + hi[k];
    if (!isfinite(sum)) return false;
    *out_dot = sum;
    return true;
}

/* Q6_K direct packed-block dot. This preserves the old arithmetic contract:
 * each quant value is converted to F32 as ((d * scale) * q), then the F32
 * weight and activation are widened to F64 for accumulation. The optimization
 * only removes the 256-float dequantization scratch store/load round trip. */
static float q6_fp16_to_f32(const uint8_t* p) {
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

#ifndef _WIN32
RUDY_LFM3_TARGET_AVX2
#endif
static bool q6_dot8(__m256i q32, float factor, const float* activation,
                    __m256d* sumlo, __m256d* sumhi) {
    const __m256 qf = _mm256_cvtepi32_ps(q32);
    const __m256 wf = _mm256_mul_ps(qf, _mm256_set1_ps(factor));
    const __m256 af = _mm256_loadu_ps(activation);
    const __m256 abs_mask = _mm256_castsi256_ps(
        _mm256_set1_epi32(0x7fffffff));
    const __m256 finite_limit = _mm256_set1_ps(FLT_MAX);
    const __m256 aok = _mm256_cmp_ps(
        _mm256_and_ps(af, abs_mask), finite_limit, _CMP_LE_OQ);
    if (_mm256_movemask_ps(aok) != 255) return false;

    const __m256d wl = _mm256_cvtps_pd(_mm256_castps256_ps128(wf));
    const __m256d al = _mm256_cvtps_pd(_mm256_castps256_ps128(af));
    const __m256d wh = _mm256_cvtps_pd(_mm256_extractf128_ps(wf, 1));
    const __m256d ah = _mm256_cvtps_pd(_mm256_extractf128_ps(af, 1));
    *sumlo = _mm256_add_pd(*sumlo, _mm256_mul_pd(wl, al));
    *sumhi = _mm256_add_pd(*sumhi, _mm256_mul_pd(wh, ah));
    return true;
}

#ifndef _WIN32
RUDY_LFM3_TARGET_AVX2
#endif
bool rudy_lfm3_q6_k_avx2_dot256_packed(const void* packed_block,
                                      const float* activation,
                                      double* out_dot) {
    if (!packed_block || !activation || !out_dot) return false;
    const uint8_t* src = (const uint8_t*)packed_block;
    const uint8_t* ql = src;
    const uint8_t* qh = src + 128;
    const int8_t* scales = (const int8_t*)(src + 192);
    const float d = q6_fp16_to_f32(src + 208);
    if (!isfinite(d)) return false;

    __m256d sumlo = _mm256_setzero_pd();
    __m256d sumhi = _mm256_setzero_pd();
    const __m128i bias = _mm_set1_epi8(32);

    for (unsigned group = 0; group < 8u; ++group) {
        const unsigned nibble_group = group & 3u;
        const unsigned chunk = group >> 2;
        for (unsigned half = 0; half < 2u; ++half) {
            const unsigned i = half * 16u;
            const uint8_t* low_ptr =
                ql + chunk * 64u + (nibble_group & 1u) * 32u + i;
            const uint8_t* high_ptr = qh + chunk * 32u + i;
            __m128i low = _mm_loadu_si128((const __m128i*)low_ptr);
            __m128i high = _mm_loadu_si128((const __m128i*)high_ptr);

            if (nibble_group >= 2u) {
                low = _mm_and_si128(low, _mm_set1_epi16(-3856));
                low = _mm_srli_epi16(low, 4);
            } else {
                low = _mm_and_si128(low, _mm_set1_epi8(0x0F));
            }

            switch (nibble_group) {
                case 0u:
                    high = _mm_and_si128(high, _mm_set1_epi8(0x03));
                    break;
                case 1u:
                    high = _mm_and_si128(high, _mm_set1_epi8(0x0C));
                    high = _mm_srli_epi16(high, 2);
                    break;
                case 2u:
                    high = _mm_and_si128(high, _mm_set1_epi8(0x30));
                    high = _mm_srli_epi16(high, 4);
                    break;
                default:
                    high = _mm_and_si128(high, _mm_set1_epi16(-16192));
                    high = _mm_srli_epi16(high, 6);
                    break;
            }
            high = _mm_slli_epi16(high, 4);
            const __m128i qbytes =
                _mm_sub_epi8(_mm_or_si128(low, high), bias);
            const float factor =
                d * (float)scales[group * 2u + half];

            const __m256i q0 = _mm256_cvtepi8_epi32(qbytes);
            const __m128i upper = _mm_srli_si128(qbytes, 8);
            const __m256i q1 = _mm256_cvtepi8_epi32(upper);
            const float* x = activation + group * 32u + i;
            if (!q6_dot8(q0, factor, x, &sumlo, &sumhi) ||
                !q6_dot8(q1, factor, x + 8u, &sumlo, &sumhi))
                return false;
        }
    }

    double lo[4], hi[4];
    _mm256_storeu_pd(lo, sumlo);
    _mm256_storeu_pd(hi, sumhi);
    double sum = 0.0;
    for (unsigned k = 0; k < 4u; ++k) sum += lo[k] + hi[k];
    if (!isfinite(sum)) return false;
    *out_dot = sum;
    return true;
}
#else
bool rudy_lfm3_qk_avx2_available(void) { return false; }
bool rudy_lfm3_q6_k_direct_avx2_enabled(void) { return false; }
bool rudy_lfm3_qk_avx2_dot256(const float* weight,
                              const float* activation,
                              double* out_dot) {
    (void)weight; (void)activation; (void)out_dot;
    return false;
}
bool rudy_lfm3_q6_k_avx2_dot256_packed(const void* packed_block,
                                      const float* activation,
                                      double* out_dot) {
    (void)packed_block; (void)activation; (void)out_dot;
    return false;
}
#endif
