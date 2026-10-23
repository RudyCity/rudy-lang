#include "rudy/runtime/simd_vector.h"
#include <math.h>
#include <string.h>

#if ((defined(__AVX2__) || defined(__AVX__)) || (defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))))
#include <immintrin.h>
#define RUDY_HAS_X86_INTRINSICS 1
#endif

bool simdIsAvx2Supported(void) {
#if defined(__AVX2__) || (defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86)))
    return true;
#else
    return false;
#endif
}

bool simdIsSse4Supported(void) {
#if defined(__SSE4_1__) || (defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86)))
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
        vsum0 = _mm256_fmadd_pd(va0, vb0, vsum0);
        vsum1 = _mm256_fmadd_pd(va1, vb1, vsum1);
    }
    vsum0 = _mm256_add_pd(vsum0, vsum1);
    for (; i + 4 <= n; i += 4) {
        __m256d va = _mm256_loadu_pd(&a[i]);
        __m256d vb = _mm256_loadu_pd(&b[i]);
        vsum0 = _mm256_fmadd_pd(va, vb, vsum0);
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
    if (!A || !B || !C || M == 0 || K == 0 || N == 0) return;

#if defined(RUDY_HAS_X86_INTRINSICS)
    // 1. Vector-Matrix Multiply Fast Path (M == 1, autoregressive token-by-token decoding)
    if (M == 1) {
        size_t j = 0;
        for (; j + 8 <= N; j += 8) {
            __m256d vc0 = _mm256_setzero_pd();
            __m256d vc1 = _mm256_setzero_pd();
            size_t k = 0;
            // 2x unrolled k loop
            for (; k + 2 <= K; k += 2) {
                __m256d va0 = _mm256_set1_pd(A[k]);
                __m256d va1 = _mm256_set1_pd(A[k + 1]);
                const double* bRow0 = B + k * N + j;
                const double* bRow1 = B + (k + 1) * N + j;
                __m256d vb0_0 = _mm256_loadu_pd(bRow0);
                __m256d vb1_0 = _mm256_loadu_pd(bRow0 + 4);
                __m256d vb0_1 = _mm256_loadu_pd(bRow1);
                __m256d vb1_1 = _mm256_loadu_pd(bRow1 + 4);
                vc0 = _mm256_fmadd_pd(va0, vb0_0, vc0);
                vc1 = _mm256_fmadd_pd(va0, vb1_0, vc1);
                vc0 = _mm256_fmadd_pd(va1, vb0_1, vc0);
                vc1 = _mm256_fmadd_pd(va1, vb1_1, vc1);
            }
            for (; k < K; k++) {
                __m256d va = _mm256_set1_pd(A[k]);
                const double* bRow = B + k * N + j;
                vc0 = _mm256_fmadd_pd(va, _mm256_loadu_pd(bRow), vc0);
                vc1 = _mm256_fmadd_pd(va, _mm256_loadu_pd(bRow + 4), vc1);
            }
            _mm256_storeu_pd(&C[j], vc0);
            _mm256_storeu_pd(&C[j + 4], vc1);
        }
        for (; j + 4 <= N; j += 4) {
            __m256d vc = _mm256_setzero_pd();
            for (size_t k = 0; k < K; k++) {
                __m256d va = _mm256_set1_pd(A[k]);
                __m256d vb = _mm256_loadu_pd(B + k * N + j);
                vc = _mm256_fmadd_pd(va, vb, vc);
            }
            _mm256_storeu_pd(&C[j], vc);
        }
        for (; j < N; j++) {
            double sum = 0.0;
            for (size_t k = 0; k < K; k++) {
                sum += A[k] * B[k * N + j];
            }
            C[j] = sum;
        }
        return;
    }

    // 2. Small sequence general GEMM (prompt token processing M <= 16)
    if (M <= 16) {
        memset(C, 0, M * N * sizeof(double));
        for (size_t i = 0; i < M; i++) {
            const size_t rowA = i * K;
            const size_t rowC = i * N;
            size_t j = 0;
            for (; j + 8 <= N; j += 8) {
                __m256d vc0 = _mm256_setzero_pd();
                __m256d vc1 = _mm256_setzero_pd();
                for (size_t k = 0; k < K; k++) {
                    __m256d va = _mm256_set1_pd(A[rowA + k]);
                    const double* bRow = B + k * N + j;
                    vc0 = _mm256_fmadd_pd(va, _mm256_loadu_pd(bRow), vc0);
                    vc1 = _mm256_fmadd_pd(va, _mm256_loadu_pd(bRow + 4), vc1);
                }
                _mm256_storeu_pd(&C[rowC + j], vc0);
                _mm256_storeu_pd(&C[rowC + j + 4], vc1);
            }
            for (; j + 4 <= N; j += 4) {
                __m256d vc = _mm256_setzero_pd();
                for (size_t k = 0; k < K; k++) {
                    __m256d va = _mm256_set1_pd(A[rowA + k]);
                    vc = _mm256_fmadd_pd(va, _mm256_loadu_pd(B + k * N + j), vc);
                }
                _mm256_storeu_pd(&C[rowC + j], vc);
            }
            for (; j < N; j++) {
                double sum = 0.0;
                for (size_t k = 0; k < K; k++) {
                    sum += A[rowA + k] * B[k * N + j];
                }
                C[rowC + j] = sum;
            }
        }
        return;
    }

    // 3. Cache-Blocked GEMM (M > 16) for large batch matrix multiplication
    memset(C, 0, M * N * sizeof(double));
    const size_t BLOCK_K = 64;
    const size_t BLOCK_J = 64;
    for (size_t k0 = 0; k0 < K; k0 += BLOCK_K) {
        size_t kMax = (k0 + BLOCK_K < K) ? k0 + BLOCK_K : K;
        for (size_t j0 = 0; j0 < N; j0 += BLOCK_J) {
            size_t jMax = (j0 + BLOCK_J < N) ? j0 + BLOCK_J : N;
            for (size_t i = 0; i < M; i++) {
                const size_t rowA = i * K;
                const size_t rowC = i * N;
                for (size_t k = k0; k < kMax; k++) {
                    __m256d va = _mm256_set1_pd(A[rowA + k]);
                    const size_t rowB = k * N;
                    size_t j = j0;
                    for (; j + 8 <= jMax; j += 8) {
                        __m256d vb0 = _mm256_loadu_pd(&B[rowB + j]);
                        __m256d vb1 = _mm256_loadu_pd(&B[rowB + j + 4]);
                        __m256d vc0 = _mm256_loadu_pd(&C[rowC + j]);
                        __m256d vc1 = _mm256_loadu_pd(&C[rowC + j + 4]);
                        vc0 = _mm256_fmadd_pd(va, vb0, vc0);
                        vc1 = _mm256_fmadd_pd(va, vb1, vc1);
                        _mm256_storeu_pd(&C[rowC + j], vc0);
                        _mm256_storeu_pd(&C[rowC + j + 4], vc1);
                    }
                    for (; j + 4 <= jMax; j += 4) {
                        __m256d vb = _mm256_loadu_pd(&B[rowB + j]);
                        __m256d vc = _mm256_loadu_pd(&C[rowC + j]);
                        vc = _mm256_fmadd_pd(va, vb, vc);
                        _mm256_storeu_pd(&C[rowC + j], vc);
                    }
                    for (; j < jMax; j++) {
                        C[rowC + j] += A[rowA + k] * B[rowB + j];
                    }
                }
            }
        }
    }
#else
    memset(C, 0, M * N * sizeof(double));
    for (size_t i = 0; i < M; i++) {
        const size_t rowA = i * K;
        const size_t rowC = i * N;
        for (size_t k = 0; k < K; k++) {
            const double a_val = A[rowA + k];
            const size_t rowB = k * N;
            for (size_t j = 0; j < N; j++) {
                C[rowC + j] += a_val * B[rowB + j];
            }
        }
    }
#endif
}

double simdVectorMax(const double* a, size_t n) {
    if (n == 0) return 0.0;
    size_t i = 0;
    double maxVal = a[0];
#if defined(RUDY_HAS_X86_INTRINSICS)
    if (n >= 4) {
        __m256d vmax0 = _mm256_loadu_pd(&a[0]);
        __m256d vmax1 = vmax0;
        i = 4;
        for (; i + 8 <= n; i += 8) {
            __m256d va0 = _mm256_loadu_pd(&a[i]);
            __m256d va1 = _mm256_loadu_pd(&a[i + 4]);
            vmax0 = _mm256_max_pd(vmax0, va0);
            vmax1 = _mm256_max_pd(vmax1, va1);
        }
        vmax0 = _mm256_max_pd(vmax0, vmax1);
        for (; i + 4 <= n; i += 4) {
            __m256d va = _mm256_loadu_pd(&a[i]);
            vmax0 = _mm256_max_pd(vmax0, va);
        }
        double acc[4];
        _mm256_storeu_pd(acc, vmax0);
        maxVal = acc[0];
        if (acc[1] > maxVal) maxVal = acc[1];
        if (acc[2] > maxVal) maxVal = acc[2];
        if (acc[3] > maxVal) maxVal = acc[3];
    }
#endif
    for (; i < n; i++) {
        if (a[i] > maxVal) maxVal = a[i];
    }
    return maxVal;
}

double simdVectorMin(const double* a, size_t n) {
    if (n == 0) return 0.0;
    size_t i = 0;
    double minVal = a[0];
#if defined(RUDY_HAS_X86_INTRINSICS)
    if (n >= 4) {
        __m256d vmin0 = _mm256_loadu_pd(&a[0]);
        __m256d vmin1 = vmin0;
        i = 4;
        for (; i + 8 <= n; i += 8) {
            __m256d va0 = _mm256_loadu_pd(&a[i]);
            __m256d va1 = _mm256_loadu_pd(&a[i + 4]);
            vmin0 = _mm256_min_pd(vmin0, va0);
            vmin1 = _mm256_min_pd(vmin1, va1);
        }
        vmin0 = _mm256_min_pd(vmin0, vmin1);
        for (; i + 4 <= n; i += 4) {
            __m256d va = _mm256_loadu_pd(&a[i]);
            vmin0 = _mm256_min_pd(vmin0, va);
        }
        double acc[4];
        _mm256_storeu_pd(acc, vmin0);
        minVal = acc[0];
        if (acc[1] < minVal) minVal = acc[1];
        if (acc[2] < minVal) minVal = acc[2];
        if (acc[3] < minVal) minVal = acc[3];
    }
#endif
    for (; i < n; i++) {
        if (a[i] < minVal) minVal = a[i];
    }
    return minVal;
}

void simdVectorTanh(const double* in, double* out, size_t n) {
    for (size_t i = 0; i < n; i++) {
        out[i] = tanh(in[i]);
    }
}

void simdMatrixTranspose(const double* in, double* out, size_t rows, size_t cols) {
    const size_t BLOCK = 32;
    for (size_t r0 = 0; r0 < rows; r0 += BLOCK) {
        size_t rmax = (r0 + BLOCK < rows) ? r0 + BLOCK : rows;
        for (size_t c0 = 0; c0 < cols; c0 += BLOCK) {
            size_t cmax = (c0 + BLOCK < cols) ? c0 + BLOCK : cols;
            for (size_t r = r0; r < rmax; r++) {
                const double* in_row = in + r * cols;
                for (size_t c = c0; c < cmax; c++) {
                    out[c * rows + r] = in_row[c];
                }
            }
        }
    }
}

void simdVectorGelu(const double* in, double* out, size_t n) {
    const double sqrt_2_over_pi = 0.7978845608028654;
    const double coeff = 0.044715;
    for (size_t i = 0; i < n; i++) {
        double x = in[i];
        double inner = sqrt_2_over_pi * (x + coeff * x * x * x);
        out[i] = 0.5 * x * (1.0 + tanh(inner));
    }
}

void simdVectorSoftmax(const double* in, double* out, size_t n) {
    if (n == 0) return;
    double maxVal = simdVectorMax(in, n);
    double sumExp = 0.0;
    for (size_t i = 0; i < n; i++) {
        out[i] = exp(in[i] - maxVal);
        sumExp += out[i];
    }
    double invSum = sumExp > 0.0 ? (1.0 / sumExp) : 1.0;
    simdVectorScale(out, invSum, out, n);
}

double simdVectorCosineSimilarity(const double* a, const double* b, size_t n) {
    if (n == 0) return 0.0;
    double dot = simdVectorDot(a, b, n);
    double normA = simdVectorDot(a, a, n);
    double normB = simdVectorDot(b, b, n);
    double denom = sqrt(normA) * sqrt(normB);
    return denom > 1e-12 ? (dot / denom) : 0.0;
}

int64_t simdVectorArgmax(const double* in, size_t n) {
    if (n == 0) return 0;
    int64_t bestIdx = 0;
    double maxVal = in[0];
    for (size_t i = 1; i < n; i++) {
        if (in[i] > maxVal) {
            maxVal = in[i];
            bestIdx = (int64_t)i;
        }
    }
    return bestIdx;
}

int64_t simdVectorArgmin(const double* in, size_t n) {
    if (n == 0) return 0;
    int64_t bestIdx = 0;
    double minVal = in[0];
    for (size_t i = 1; i < n; i++) {
        if (in[i] < minVal) {
            minVal = in[i];
            bestIdx = (int64_t)i;
        }
    }
    return bestIdx;
}

typedef struct {
    double val;
    int64_t idx;
} ValIdxPair;

static int compareValIdxDesc(const void* a, const void* b) {
    const ValIdxPair* pa = (const ValIdxPair*)a;
    const ValIdxPair* pb = (const ValIdxPair*)b;
    if (pb->val > pa->val) return 1;
    if (pb->val < pa->val) return -1;
    return 0;
}

void simdVectorTopK(const double* in, size_t n, size_t k, double* outVals, int64_t* outIndices) {
    if (n == 0 || k == 0) return;
    if (k > n) k = n;

    ValIdxPair* pairs = (ValIdxPair*)malloc(sizeof(ValIdxPair) * n);
    if (!pairs) return;

    for (size_t i = 0; i < n; i++) {
        pairs[i].val = in[i];
        pairs[i].idx = (int64_t)i;
    }

    qsort(pairs, n, sizeof(ValIdxPair), compareValIdxDesc);

    for (size_t i = 0; i < k; i++) {
        if (outVals) outVals[i] = pairs[i].val;
        if (outIndices) outIndices[i] = pairs[i].idx;
    }

    free(pairs);
}

void simdVectorFMA(const double* a, const double* b, const double* c, double* out, size_t n) {
    size_t i = 0;
#if defined(RUDY_HAS_X86_INTRINSICS)
    for (; i + 4 <= n; i += 4) {
        __m256d va = _mm256_loadu_pd(&a[i]);
        __m256d vb = _mm256_loadu_pd(&b[i]);
        __m256d vc = _mm256_loadu_pd(&c[i]);
        _mm256_storeu_pd(&out[i], _mm256_fmadd_pd(va, vb, vc));
    }
#endif
    for (; i < n; i++) {
        out[i] = a[i] * b[i] + c[i];
    }
}

double simdVectorVariance(const double* a, size_t n, bool isSample) {
    if (n <= (isSample ? 1 : 0)) return 0.0;
    double mean = simdVectorSum(a, n) / (double)n;
    double sumSq = 0.0;
    size_t i = 0;
#if defined(RUDY_HAS_X86_INTRINSICS)
    __m256d vmean = _mm256_set1_pd(mean);
    __m256d vsum = _mm256_setzero_pd();
    for (; i + 4 <= n; i += 4) {
        __m256d diff = _mm256_sub_pd(_mm256_loadu_pd(&a[i]), vmean);
        vsum = _mm256_add_pd(vsum, _mm256_mul_pd(diff, diff));
    }
    double tmp[4];
    _mm256_storeu_pd(tmp, vsum);
    sumSq = tmp[0] + tmp[1] + tmp[2] + tmp[3];
#endif
    for (; i < n; i++) {
        double diff = a[i] - mean;
        sumSq += diff * diff;
    }
    size_t denom = isSample ? (n - 1) : n;
    return sumSq / (double)(denom > 0 ? denom : 1);
}

double simdVectorStd(const double* a, size_t n, bool isSample) {
    return sqrt(simdVectorVariance(a, n, isSample));
}

void simdVectorNormalize(const double* in, double* out, size_t n, double eps) {
    if (n == 0) return;
    double mean = simdVectorSum(in, n) / (double)n;
    double variance = simdVectorVariance(in, n, false);
    double invStd = 1.0 / sqrt(variance + eps);
    size_t i = 0;
#if defined(RUDY_HAS_X86_INTRINSICS)
    __m256d vmean = _mm256_set1_pd(mean);
    __m256d vinv = _mm256_set1_pd(invStd);
    for (; i + 4 <= n; i += 4) {
        __m256d v = _mm256_sub_pd(_mm256_loadu_pd(&in[i]), vmean);
        _mm256_storeu_pd(&out[i], _mm256_mul_pd(v, vinv));
    }
#endif
    for (; i < n; i++) {
        out[i] = (in[i] - mean) * invStd;
    }
}

void simdVectorCumsum(const double* in, double* out, size_t n) {
    double running = 0.0;
    for (size_t i = 0; i < n; i++) {
        running += in[i];
        out[i] = running;
    }
}

void simdVectorExp(const double* in, double* out, size_t n) {
    for (size_t i = 0; i < n; i++) {
        out[i] = exp(in[i]);
    }
}

void simdVectorLog(const double* in, double* out, size_t n) {
    for (size_t i = 0; i < n; i++) {
        out[i] = (in[i] > 0.0) ? log(in[i]) : -HUGE_VAL;
    }
}

void simdVectorSqrt(const double* in, double* out, size_t n) {
    size_t i = 0;
#if defined(RUDY_HAS_X86_INTRINSICS)
    for (; i + 4 <= n; i += 4) {
        __m256d v = _mm256_loadu_pd(&in[i]);
        _mm256_storeu_pd(&out[i], _mm256_sqrt_pd(v));
    }
#endif
    for (; i < n; i++) {
        out[i] = (in[i] >= 0.0) ? sqrt(in[i]) : 0.0;
    }
}

void simdVectorAbs(const double* in, double* out, size_t n) {
    size_t i = 0;
#if defined(RUDY_HAS_X86_INTRINSICS)
    __m256d signMask = _mm256_set1_pd(-0.0);
    for (; i + 4 <= n; i += 4) {
        __m256d v = _mm256_loadu_pd(&in[i]);
        _mm256_storeu_pd(&out[i], _mm256_andnot_pd(signMask, v));
    }
#endif
    for (; i < n; i++) {
        out[i] = fabs(in[i]);
    }
}

void simdVectorPow(const double* in, double exponent, double* out, size_t n) {
    for (size_t i = 0; i < n; i++) {
        out[i] = pow(in[i], exponent);
    }
}

void simdVectorClamp(const double* in, double minVal, double maxVal, double* out, size_t n) {
    size_t i = 0;
#if defined(RUDY_HAS_X86_INTRINSICS)
    __m256d vmin = _mm256_set1_pd(minVal);
    __m256d vmax = _mm256_set1_pd(maxVal);
    for (; i + 4 <= n; i += 4) {
        __m256d v = _mm256_loadu_pd(&in[i]);
        v = _mm256_max_pd(vmin, _mm256_min_pd(vmax, v));
        _mm256_storeu_pd(&out[i], v);
    }
#endif
    for (; i < n; i++) {
        double v = in[i];
        if (v < minVal) v = minVal;
        else if (v > maxVal) v = maxVal;
        out[i] = v;
    }
}

void simdVectorRsqrt(const double* in, double* out, size_t n) {
    size_t i = 0;
#if defined(RUDY_HAS_X86_INTRINSICS)
    __m256d ones = _mm256_set1_pd(1.0);
    for (; i + 4 <= n; i += 4) {
        __m256d v = _mm256_loadu_pd(&in[i]);
        __m256d sq = _mm256_sqrt_pd(v);
        _mm256_storeu_pd(&out[i], _mm256_div_pd(ones, sq));
    }
#endif
    for (; i < n; i++) {
        out[i] = (in[i] > 0.0) ? (1.0 / sqrt(in[i])) : 0.0;
    }
}

void simdVectorSign(const double* in, double* out, size_t n) {
    for (size_t i = 0; i < n; i++) {
        double v = in[i];
        out[i] = (v > 0.0) ? 1.0 : ((v < 0.0) ? -1.0 : 0.0);
    }
}

void simdVectorRound(const double* in, double* out, size_t n) {
    size_t i = 0;
#if defined(RUDY_HAS_X86_INTRINSICS)
    for (; i + 4 <= n; i += 4) {
        __m256d v = _mm256_loadu_pd(&in[i]);
        _mm256_storeu_pd(&out[i], _mm256_round_pd(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    }
#endif
    for (; i < n; i++) {
        out[i] = round(in[i]);
    }
}

void simdVectorFloor(const double* in, double* out, size_t n) {
    size_t i = 0;
#if defined(RUDY_HAS_X86_INTRINSICS)
    for (; i + 4 <= n; i += 4) {
        __m256d v = _mm256_loadu_pd(&in[i]);
        _mm256_storeu_pd(&out[i], _mm256_floor_pd(v));
    }
#endif
    for (; i < n; i++) {
        out[i] = floor(in[i]);
    }
}

void simdVectorCeil(const double* in, double* out, size_t n) {
    size_t i = 0;
#if defined(RUDY_HAS_X86_INTRINSICS)
    for (; i + 4 <= n; i += 4) {
        __m256d v = _mm256_loadu_pd(&in[i]);
        _mm256_storeu_pd(&out[i], _mm256_ceil_pd(v));
    }
#endif
    for (; i < n; i++) {
        out[i] = ceil(in[i]);
    }
}

void simdVectorTrunc(const double* in, double* out, size_t n) {
    size_t i = 0;
#if defined(RUDY_HAS_X86_INTRINSICS)
    for (; i + 4 <= n; i += 4) {
        __m256d v = _mm256_loadu_pd(&in[i]);
        _mm256_storeu_pd(&out[i], _mm256_round_pd(v, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC));
    }
#endif
    for (; i < n; i++) {
        out[i] = trunc(in[i]);
    }
}

void simdVectorSquare(const double* in, double* out, size_t n) {
    size_t i = 0;
#if defined(RUDY_HAS_X86_INTRINSICS)
    for (; i + 4 <= n; i += 4) {
        __m256d v = _mm256_loadu_pd(&in[i]);
        _mm256_storeu_pd(&out[i], _mm256_mul_pd(v, v));
    }
#endif
    for (; i < n; i++) {
        out[i] = in[i] * in[i];
    }
}

void simdVectorReciprocal(const double* in, double* out, size_t n) {
    size_t i = 0;
#if defined(RUDY_HAS_X86_INTRINSICS)
    __m256d ones = _mm256_set1_pd(1.0);
    for (; i + 4 <= n; i += 4) {
        __m256d v = _mm256_loadu_pd(&in[i]);
        _mm256_storeu_pd(&out[i], _mm256_div_pd(ones, v));
    }
#endif
    for (; i < n; i++) {
        out[i] = (in[i] != 0.0) ? (1.0 / in[i]) : 0.0;
    }
}

void simdVectorMaxVec(const double* a, const double* b, double* out, size_t n) {
    size_t i = 0;
#if defined(RUDY_HAS_X86_INTRINSICS)
    for (; i + 4 <= n; i += 4) {
        __m256d va = _mm256_loadu_pd(&a[i]);
        __m256d vb = _mm256_loadu_pd(&b[i]);
        _mm256_storeu_pd(&out[i], _mm256_max_pd(va, vb));
    }
#endif
    for (; i < n; i++) {
        out[i] = (a[i] > b[i]) ? a[i] : b[i];
    }
}

void simdVectorMinVec(const double* a, const double* b, double* out, size_t n) {
    size_t i = 0;
#if defined(RUDY_HAS_X86_INTRINSICS)
    for (; i + 4 <= n; i += 4) {
        __m256d va = _mm256_loadu_pd(&a[i]);
        __m256d vb = _mm256_loadu_pd(&b[i]);
        _mm256_storeu_pd(&out[i], _mm256_min_pd(va, vb));
    }
#endif
    for (; i < n; i++) {
        out[i] = (a[i] < b[i]) ? a[i] : b[i];
    }
}

