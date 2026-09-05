#include "rudy/simd_vector.h"
#include <math.h>
#include <string.h>

#if (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86))
#include <immintrin.h>
#define RUDY_HAS_X86_INTRINSICS 1
#endif

bool simdIsAvx2Supported(void) {
#if defined(__AVX2__) || defined(_M_X64) || defined(__x86_64__)
    return true;
#else
    return false;
#endif
}

bool simdIsSse4Supported(void) {
#if defined(__SSE4_1__) || defined(_M_X64) || defined(__x86_64__)
    return true;
#else
    return false;
#endif
}

bool simdIsNeonSupported(void) {
#if defined(__ARM_NEON) || defined(__aarch64__)
    return true;
#else
    return false;
#endif
}

void simdVectorAdd(const double* a, const double* b, double* out, size_t n) {
    size_t i = 0;
#if defined(RUDY_HAS_X86_INTRINSICS)
    for (; i + 8 <= n; i += 8) {
        __m256d va0 = _mm256_loadu_pd(&a[i]);
        __m256d vb0 = _mm256_loadu_pd(&b[i]);
        __m256d va1 = _mm256_loadu_pd(&a[i + 4]);
        __m256d vb1 = _mm256_loadu_pd(&b[i + 4]);
        _mm256_storeu_pd(&out[i], _mm256_add_pd(va0, vb0));
        _mm256_storeu_pd(&out[i + 4], _mm256_add_pd(va1, vb1));
    }
    for (; i + 4 <= n; i += 4) {
        __m256d va = _mm256_loadu_pd(&a[i]);
        __m256d vb = _mm256_loadu_pd(&b[i]);
        _mm256_storeu_pd(&out[i], _mm256_add_pd(va, vb));
    }
#endif
    for (; i < n; i++) {
        out[i] = a[i] + b[i];
    }
}

void simdVectorSub(const double* a, const double* b, double* out, size_t n) {
    size_t i = 0;
#if defined(RUDY_HAS_X86_INTRINSICS)
    for (; i + 8 <= n; i += 8) {
        __m256d va0 = _mm256_loadu_pd(&a[i]);
        __m256d vb0 = _mm256_loadu_pd(&b[i]);
        __m256d va1 = _mm256_loadu_pd(&a[i + 4]);
        __m256d vb1 = _mm256_loadu_pd(&b[i + 4]);
        _mm256_storeu_pd(&out[i], _mm256_sub_pd(va0, vb0));
        _mm256_storeu_pd(&out[i + 4], _mm256_sub_pd(va1, vb1));
    }
    for (; i + 4 <= n; i += 4) {
        __m256d va = _mm256_loadu_pd(&a[i]);
        __m256d vb = _mm256_loadu_pd(&b[i]);
        _mm256_storeu_pd(&out[i], _mm256_sub_pd(va, vb));
    }
#endif
    for (; i < n; i++) {
        out[i] = a[i] - b[i];
    }
}

void simdVectorMul(const double* a, const double* b, double* out, size_t n) {
    size_t i = 0;
#if defined(RUDY_HAS_X86_INTRINSICS)
    for (; i + 8 <= n; i += 8) {
        __m256d va0 = _mm256_loadu_pd(&a[i]);
        __m256d vb0 = _mm256_loadu_pd(&b[i]);
        __m256d va1 = _mm256_loadu_pd(&a[i + 4]);
        __m256d vb1 = _mm256_loadu_pd(&b[i + 4]);
        _mm256_storeu_pd(&out[i], _mm256_mul_pd(va0, vb0));
        _mm256_storeu_pd(&out[i + 4], _mm256_mul_pd(va1, vb1));
    }
    for (; i + 4 <= n; i += 4) {
        __m256d va = _mm256_loadu_pd(&a[i]);
        __m256d vb = _mm256_loadu_pd(&b[i]);
        _mm256_storeu_pd(&out[i], _mm256_mul_pd(va, vb));
    }
#endif
    for (; i < n; i++) {
        out[i] = a[i] * b[i];
    }
}

void simdVectorDiv(const double* a, const double* b, double* out, size_t n) {
    size_t i = 0;
#if defined(RUDY_HAS_X86_INTRINSICS)
    for (; i + 4 <= n; i += 4) {
        __m256d va = _mm256_loadu_pd(&a[i]);
        __m256d vb = _mm256_loadu_pd(&b[i]);
        _mm256_storeu_pd(&out[i], _mm256_div_pd(va, vb));
    }
#endif
    for (; i < n; i++) {
        out[i] = a[i] / b[i];
    }
}

void simdVectorScale(const double* a, double scalar, double* out, size_t n) {
    size_t i = 0;
#if defined(RUDY_HAS_X86_INTRINSICS)
    __m256d vs = _mm256_set1_pd(scalar);
    for (; i + 8 <= n; i += 8) {
        __m256d va0 = _mm256_loadu_pd(&a[i]);
        __m256d va1 = _mm256_loadu_pd(&a[i + 4]);
        _mm256_storeu_pd(&out[i], _mm256_mul_pd(va0, vs));
        _mm256_storeu_pd(&out[i + 4], _mm256_mul_pd(va1, vs));
    }
    for (; i + 4 <= n; i += 4) {
        __m256d va = _mm256_loadu_pd(&a[i]);
        _mm256_storeu_pd(&out[i], _mm256_mul_pd(va, vs));
    }
#endif
    for (; i < n; i++) {
        out[i] = a[i] * scalar;
    }
}

double simdVectorDot(const double* a, const double* b, size_t n) {
    size_t i = 0;
    double total = 0.0;
#if defined(RUDY_HAS_X86_INTRINSICS)
    __m256d vsum0 = _mm256_setzero_pd();
    __m256d vsum1 = _mm256_setzero_pd();
    for (; i + 8 <= n; i += 8) {
        __m256d va0 = _mm256_loadu_pd(&a[i]);
        __m256d vb0 = _mm256_loadu_pd(&b[i]);
        __m256d va1 = _mm256_loadu_pd(&a[i + 4]);
        __m256d vb1 = _mm256_loadu_pd(&b[i + 4]);
        vsum0 = _mm256_add_pd(vsum0, _mm256_mul_pd(va0, vb0));
        vsum1 = _mm256_add_pd(vsum1, _mm256_mul_pd(va1, vb1));
    }
    vsum0 = _mm256_add_pd(vsum0, vsum1);
    for (; i + 4 <= n; i += 4) {
        __m256d va = _mm256_loadu_pd(&a[i]);
        __m256d vb = _mm256_loadu_pd(&b[i]);
        vsum0 = _mm256_add_pd(vsum0, _mm256_mul_pd(va, vb));
    }
    double acc[4];
    _mm256_storeu_pd(acc, vsum0);
    total = acc[0] + acc[1] + acc[2] + acc[3];
#endif
    for (; i < n; i++) {
        total += a[i] * b[i];
    }
    return total;
}

double simdVectorSum(const double* a, size_t n) {
    size_t i = 0;
    double total = 0.0;
#if defined(RUDY_HAS_X86_INTRINSICS)
    __m256d vsum0 = _mm256_setzero_pd();
    __m256d vsum1 = _mm256_setzero_pd();
    for (; i + 8 <= n; i += 8) {
        __m256d va0 = _mm256_loadu_pd(&a[i]);
        __m256d va1 = _mm256_loadu_pd(&a[i + 4]);
        vsum0 = _mm256_add_pd(vsum0, va0);
        vsum1 = _mm256_add_pd(vsum1, va1);
    }
    vsum0 = _mm256_add_pd(vsum0, vsum1);
    for (; i + 4 <= n; i += 4) {
        __m256d va = _mm256_loadu_pd(&a[i]);
        vsum0 = _mm256_add_pd(vsum0, va);
    }
    double acc[4];
    _mm256_storeu_pd(acc, vsum0);
    total = acc[0] + acc[1] + acc[2] + acc[3];
#endif
    for (; i < n; i++) {
        total += a[i];
    }
    return total;
}

void simdVectorRelu(const double* in, double* out, size_t n) {
    size_t i = 0;
#if defined(RUDY_HAS_X86_INTRINSICS)
    __m256d vzero = _mm256_setzero_pd();
    for (; i + 8 <= n; i += 8) {
        __m256d v0 = _mm256_loadu_pd(&in[i]);
        __m256d v1 = _mm256_loadu_pd(&in[i + 4]);
        _mm256_storeu_pd(&out[i], _mm256_max_pd(v0, vzero));
        _mm256_storeu_pd(&out[i + 4], _mm256_max_pd(v1, vzero));
    }
    for (; i + 4 <= n; i += 4) {
        __m256d v = _mm256_loadu_pd(&in[i]);
        _mm256_storeu_pd(&out[i], _mm256_max_pd(v, vzero));
    }
#endif
    for (; i < n; i++) {
        out[i] = in[i] > 0.0 ? in[i] : 0.0;
    }
}

void simdVectorSigmoid(const double* in, double* out, size_t n) {
    for (size_t i = 0; i < n; i++) {
        out[i] = 1.0 / (1.0 + exp(-in[i]));
    }
}

void simdVectorMatMul(const double* A, const double* B, double* C, size_t M, size_t K, size_t N) {
    memset(C, 0, M * N * sizeof(double));

    for (size_t i = 0; i < M; i++) {
        const size_t rowA = i * K;
        const size_t rowC = i * N;
        for (size_t k = 0; k < K; k++) {
            const double a_val = A[rowA + k];
            const size_t rowB = k * N;
            size_t j = 0;
#if defined(RUDY_HAS_X86_INTRINSICS)
            __m256d va = _mm256_set1_pd(a_val);
            for (; j + 8 <= N; j += 8) {
                __m256d vb0 = _mm256_loadu_pd(&B[rowB + j]);
                __m256d vb1 = _mm256_loadu_pd(&B[rowB + j + 4]);
                __m256d vc0 = _mm256_loadu_pd(&C[rowC + j]);
                __m256d vc1 = _mm256_loadu_pd(&C[rowC + j + 4]);
                vc0 = _mm256_add_pd(vc0, _mm256_mul_pd(va, vb0));
                vc1 = _mm256_add_pd(vc1, _mm256_mul_pd(va, vb1));
                _mm256_storeu_pd(&C[rowC + j], vc0);
                _mm256_storeu_pd(&C[rowC + j + 4], vc1);
            }
            for (; j + 4 <= N; j += 4) {
                __m256d vb = _mm256_loadu_pd(&B[rowB + j]);
                __m256d vc = _mm256_loadu_pd(&C[rowC + j]);
                vc = _mm256_add_pd(vc, _mm256_mul_pd(va, vb));
                _mm256_storeu_pd(&C[rowC + j], vc);
            }
#endif
            for (; j < N; j++) {
                C[rowC + j] += a_val * B[rowB + j];
            }
        }
    }
}
