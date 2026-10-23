#include "rudy/ai/ai_rmdl_lowrank.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#if ((defined(__AVX2__) || defined(__AVX__)) || (defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))))
#include <immintrin.h>
#define RUDY_HAS_AVX2 1
#endif

/* Standard linear algebra helpers */
static inline float dotProduct(const float* a, const float* b, int n) {
    float sum = 0.0f;
#if defined(RUDY_HAS_AVX2)
    int i = 0;
    __m256 vsum = _mm256_setzero_ps();
    for (; i + 7 < n; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        vsum = _mm256_add_ps(vsum, _mm256_mul_ps(va, vb));
    }
    float tmp[8];
    _mm256_storeu_ps(tmp, vsum);
    for (int j = 0; j < 8; j++) sum += tmp[j];
    for (; i < n; i++) sum += a[i] * b[i];
#else
    for (int i = 0; i < n; i++) sum += a[i] * b[i];
#endif
    return sum;
}

/* Pseudo-random deterministic initializer for test projection matrix */
static void initRandomMatrix(float* M, int rows, int cols, uint32_t seed) {
    uint32_t state = seed;
    for (int i = 0; i < rows * cols; i++) {
        state = state * 1664525u + 1013904223u;
        float r = (float)(state & 0xFFFF) / 65536.0f - 0.5f;
        M[i] = r;
    }
}

/* Gram-Schmidt orthogonalization for matrix Q [rows x rank] column-wise */
static void gramSchmidt(float* Q, int rows, int rank) {
    for (int j = 0; j < rank; j++) {
        float* qj = Q + (size_t)j * rows;

        // Subtract projections onto previous columns
        for (int k = 0; k < j; k++) {
            const float* qk = Q + (size_t)k * rows;
            float proj = dotProduct(qk, qj, rows);
            for (int r = 0; r < rows; r++) {
                qj[r] -= proj * qk[r];
            }
        }

        // Normalize
        float normSq = dotProduct(qj, qj, rows);
        float norm = (normSq > 1e-12f) ? sqrtf(normSq) : 1e-6f;
        float invNorm = 1.0f / norm;
        for (int r = 0; r < rows; r++) {
            qj[r] *= invNorm;
        }
    }
}

bool rmdlFactorizeMatrix(const float* W, int rows, int cols, int targetRank, float* outA, float* outB) {
    if (!W || !outA || !outB || rows <= 0 || cols <= 0 || targetRank <= 0) return false;

    int minDim = (rows < cols) ? rows : cols;
    if (targetRank > minDim) targetRank = minDim;

    // Allocate test matrix Omega [cols x targetRank]
    float* Omega = (float*)malloc((size_t)cols * (size_t)targetRank * sizeof(float));
    // Allocate projection Q [rows x targetRank]
    float* Q = (float*)malloc((size_t)rows * (size_t)targetRank * sizeof(float));

    if (!Omega || !Q) {
        if (Omega) free(Omega);
        if (Q) free(Q);
        return false;
    }

    initRandomMatrix(Omega, cols, targetRank, 42);

    // Compute Y = W * Omega: [rows x cols] * [cols x rank] -> [rows x rank]
    for (int j = 0; j < targetRank; j++) {
        float* qj = Q + (size_t)j * rows;
        for (int i = 0; i < rows; i++) {
            const float* wRow = W + (size_t)i * cols;
            float sum = 0.0f;
            for (int k = 0; k < cols; k++) {
                sum += wRow[k] * Omega[(size_t)k * targetRank + j];
            }
            qj[i] = sum;
        }
    }

    // Power iterations (q=1) for spectral gap sharpening: Y = W * (W^T * Y)
    float* WT_Y = (float*)malloc((size_t)cols * (size_t)targetRank * sizeof(float));
    if (WT_Y) {
        // WT_Y = W^T * Q
        for (int j = 0; j < targetRank; j++) {
            const float* qj = Q + (size_t)j * rows;
            float* wtyj = WT_Y + (size_t)j * cols;
            for (int c = 0; c < cols; c++) {
                float sum = 0.0f;
                for (int r = 0; r < rows; r++) {
                    sum += W[(size_t)r * cols + c] * qj[r];
                }
                wtyj[c] = sum;
            }
        }
        // Q = W * WT_Y
        for (int j = 0; j < targetRank; j++) {
            const float* wtyj = WT_Y + (size_t)j * cols;
            float* qj = Q + (size_t)j * rows;
            for (int r = 0; r < rows; r++) {
                qj[r] = dotProduct(W + (size_t)r * cols, wtyj, cols);
            }
        }
        free(WT_Y);
    }

    // Orthonormalize columns of Q
    gramSchmidt(Q, rows, targetRank);

    // outA = Q: [rows x rank]
    for (int r = 0; r < rows; r++) {
        for (int j = 0; j < targetRank; j++) {
            outA[(size_t)r * targetRank + j] = Q[(size_t)j * rows + r];
        }
    }

    // outB = Q^T * W: [rank x cols]
    for (int j = 0; j < targetRank; j++) {
        const float* qj = Q + (size_t)j * rows;
        float* bRow = outB + (size_t)j * cols;
        for (int c = 0; c < cols; c++) {
            float sum = 0.0f;
            for (int r = 0; r < rows; r++) {
                sum += qj[r] * W[(size_t)r * cols + c];
            }
            bRow[c] = sum;
        }
    }

    free(Omega);
    free(Q);
    return true;
}

bool rmdlApplyLowRankCompression(float* W, int rows, int cols, int targetRank, RmdlLowRankStats* stats) {
    if (!W || rows <= 0 || cols <= 0 || targetRank <= 0) return false;

    int minDim = (rows < cols) ? rows : cols;
    if (targetRank >= minDim) {
        if (stats) {
            stats->rows = rows;
            stats->cols = cols;
            stats->rank = minDim;
            stats->compressionRatio = 1.0f;
            stats->reconstructionMse = 0.0;
        }
        return true;
    }

    float* A = (float*)malloc((size_t)rows * (size_t)targetRank * sizeof(float));
    float* B = (float*)malloc((size_t)targetRank * (size_t)cols * sizeof(float));

    if (!A || !B) {
        if (A) free(A);
        if (B) free(B);
        return false;
    }

    bool ok = rmdlFactorizeMatrix(W, rows, cols, targetRank, A, B);
    if (!ok) {
        free(A);
        free(B);
        return false;
    }

    double totalDiffSq = 0.0;
    size_t totalElems = (size_t)rows * (size_t)cols;

    // Reconstruct W_rec = A * B in-place
    for (int r = 0; r < rows; r++) {
        const float* aRow = A + (size_t)r * targetRank;
        float* wRow = W + (size_t)r * cols;
        for (int c = 0; c < cols; c++) {
            float orig = wRow[c];
            float sum = 0.0f;
            for (int k = 0; k < targetRank; k++) {
                sum += aRow[k] * B[(size_t)k * cols + c];
            }
            wRow[c] = sum;
            double diff = (double)(orig - sum);
            totalDiffSq += diff * diff;
        }
    }

    if (stats) {
        stats->rows = rows;
        stats->cols = cols;
        stats->rank = targetRank;
        size_t origParams = (size_t)rows * (size_t)cols;
        size_t rankParams = (size_t)(rows + cols) * (size_t)targetRank;
        stats->compressionRatio = (origParams > 0) ? (float)rankParams / (float)origParams : 1.0f;
        stats->reconstructionMse = (totalElems > 0) ? (totalDiffSq / (double)totalElems) : 0.0;
    }

    free(A);
    free(B);
    return true;
}
