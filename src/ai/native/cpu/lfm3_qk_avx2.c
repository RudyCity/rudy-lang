#include "rudy/ai/native/cpu/lfm3_qk_avx2.h"
#include <float.h>
#include <math.h>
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
#else
bool rudy_lfm3_qk_avx2_available(void) { return false; }
bool rudy_lfm3_qk_avx2_dot256(const float* weight,
                              const float* activation,
                              double* out_dot) {
    (void)weight; (void)activation; (void)out_dot;
    return false;
}
#endif
