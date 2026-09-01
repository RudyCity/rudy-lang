#include "rudy/simd_vector.h"
#include <math.h>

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
    // 4-lane unrolled loop (256-bit SIMD lane equivalent)
    for (; i + 4 <= n; i += 4) {
        out[i + 0] = a[i + 0] + b[i + 0];
        out[i + 1] = a[i + 1] + b[i + 1];
        out[i + 2] = a[i + 2] + b[i + 2];
        out[i + 3] = a[i + 3] + b[i + 3];
    }
    for (; i < n; i++) {
        out[i] = a[i] + b[i];
    }
}

void simdVectorSub(const double* a, const double* b, double* out, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        out[i + 0] = a[i + 0] - b[i + 0];
        out[i + 1] = a[i + 1] - b[i + 1];
        out[i + 2] = a[i + 2] - b[i + 2];
        out[i + 3] = a[i + 3] - b[i + 3];
    }
    for (; i < n; i++) {
        out[i] = a[i] - b[i];
    }
}

void simdVectorMul(const double* a, const double* b, double* out, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        out[i + 0] = a[i + 0] * b[i + 0];
        out[i + 1] = a[i + 1] * b[i + 1];
        out[i + 2] = a[i + 2] * b[i + 2];
        out[i + 3] = a[i + 3] * b[i + 3];
    }
    for (; i < n; i++) {
        out[i] = a[i] * b[i];
    }
}

void simdVectorDiv(const double* a, const double* b, double* out, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        out[i + 0] = a[i + 0] / b[i + 0];
        out[i + 1] = a[i + 1] / b[i + 1];
        out[i + 2] = a[i + 2] / b[i + 2];
        out[i + 3] = a[i + 3] / b[i + 3];
    }
    for (; i < n; i++) {
        out[i] = a[i] / b[i];
    }
}

void simdVectorScale(const double* a, double scalar, double* out, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        out[i + 0] = a[i + 0] * scalar;
        out[i + 1] = a[i + 1] * scalar;
        out[i + 2] = a[i + 2] * scalar;
        out[i + 3] = a[i + 3] * scalar;
    }
    for (; i < n; i++) {
        out[i] = a[i] * scalar;
    }
}

double simdVectorDot(const double* a, const double* b, size_t n) {
    double sum0 = 0.0, sum1 = 0.0, sum2 = 0.0, sum3 = 0.0;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        sum0 += a[i + 0] * b[i + 0];
        sum1 += a[i + 1] * b[i + 1];
        sum2 += a[i + 2] * b[i + 2];
        sum3 += a[i + 3] * b[i + 3];
    }
    double total = sum0 + sum1 + sum2 + sum3;
    for (; i < n; i++) {
        total += a[i] * b[i];
    }
    return total;
}

double simdVectorSum(const double* a, size_t n) {
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i + 0];
        s1 += a[i + 1];
        s2 += a[i + 2];
        s3 += a[i + 3];
    }
    double total = s0 + s1 + s2 + s3;
    for (; i < n; i++) {
        total += a[i];
    }
    return total;
}

void simdVectorRelu(const double* in, double* out, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        out[i + 0] = in[i + 0] > 0.0 ? in[i + 0] : 0.0;
        out[i + 1] = in[i + 1] > 0.0 ? in[i + 1] : 0.0;
        out[i + 2] = in[i + 2] > 0.0 ? in[i + 2] : 0.0;
        out[i + 3] = in[i + 3] > 0.0 ? in[i + 3] : 0.0;
    }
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
    for (size_t i = 0; i < M; i++) {
        for (size_t j = 0; j < N; j++) {
            double sum0 = 0.0, sum1 = 0.0, sum2 = 0.0, sum3 = 0.0;
            size_t k = 0;
            for (; k + 4 <= K; k += 4) {
                sum0 += A[i * K + (k + 0)] * B[(k + 0) * N + j];
                sum1 += A[i * K + (k + 1)] * B[(k + 1) * N + j];
                sum2 += A[i * K + (k + 2)] * B[(k + 2) * N + j];
                sum3 += A[i * K + (k + 3)] * B[(k + 3) * N + j];
            }
            double total = sum0 + sum1 + sum2 + sum3;
            for (; k < K; k++) {
                total += A[i * K + k] * B[k * N + j];
            }
            C[i * N + j] = total;
        }
    }
}
