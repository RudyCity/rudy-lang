#include "rudy/ai/ai_rmdl_prune.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#if ((defined(__AVX2__) || defined(__AVX__)) || (defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))))
#include <immintrin.h>
#define RUDY_HAS_AVX2 1
#endif

static int compareFloats(const void* a, const void* b) {
    float fa = *(const float*)a;
    float fb = *(const float*)b;
    if (fa < fb) return -1;
    if (fa > fb) return 1;
    return 0;
}

float rmdlCalculateMagnitudeThreshold(const float* weights, size_t count, float pruneRatio) {
    if (!weights || count == 0 || pruneRatio <= 0.0f) return 0.0f;
    if (pruneRatio >= 1.0f) return 1e30f;

    /* Sample up to 32768 weights evenly to approximate quantile with O(K log K) */
    size_t sampleCap = 32768;
    size_t sampleCount = count < sampleCap ? count : sampleCap;
    float* samples = (float*)malloc(sampleCount * sizeof(float));
    if (!samples) return 0.0f;

    size_t step = count / sampleCount;
    if (step == 0) step = 1;

    for (size_t i = 0; i < sampleCount; i++) {
        size_t idx = i * step;
        if (idx >= count) idx = count - 1;
        samples[i] = fabsf(weights[idx]);
    }

    qsort(samples, sampleCount, sizeof(float), compareFloats);

    size_t targetIdx = (size_t)((float)sampleCount * pruneRatio);
    if (targetIdx >= sampleCount) targetIdx = sampleCount - 1;

    float threshold = samples[targetIdx];
    free(samples);
    return threshold;
}

size_t rmdlApplyMagnitudePruning(float* weights, size_t count, float pruneRatio, RmdlPruneStats* stats) {
    if (!weights || count == 0 || pruneRatio <= 0.0f) {
        if (stats) {
            stats->pruneRatio = pruneRatio;
            stats->threshold = 0.0f;
            stats->totalWeights = count;
            stats->prunedWeights = 0;
            stats->effectiveSparsity = 0.0f;
        }
        return 0;
    }

    float threshold = rmdlCalculateMagnitudeThreshold(weights, count, pruneRatio);
    return rmdlApplyThresholdPruning(weights, count, threshold, stats);
}

size_t rmdlApplyThresholdPruning(float* weights, size_t count, float threshold, RmdlPruneStats* stats) {
    if (!weights || count == 0) return 0;

    size_t prunedCount = 0;

#if defined(RUDY_HAS_AVX2)
    size_t i = 0;
    __m256 vThresh = _mm256_set1_ps(threshold);
    __m256 vSignMask = _mm256_set1_ps(-0.0f); // Mask out sign bit for fabsf

    for (; i + 7 < count; i += 8) {
        __m256 vW = _mm256_loadu_ps(weights + i);
        __m256 vAbs = _mm256_andnot_ps(vSignMask, vW);
        __m256 mask = _mm256_cmp_ps(vAbs, vThresh, _CMP_LE_OQ);
        int bitmask = _mm256_movemask_ps(mask);

        if (bitmask != 0) {
            __m256 vZero = _mm256_setzero_ps();
            __m256 vRes = _mm256_blendv_ps(vW, vZero, mask);
            _mm256_storeu_ps(weights + i, vRes);

            for (int b = 0; b < 8; b++) {
                if (bitmask & (1 << b)) prunedCount++;
            }
        }
    }

    for (; i < count; i++) {
        if (fabsf(weights[i]) <= threshold) {
            weights[i] = 0.0f;
            prunedCount++;
        }
    }
#else
    for (size_t i = 0; i < count; i++) {
        if (fabsf(weights[i]) <= threshold) {
            weights[i] = 0.0f;
            prunedCount++;
        }
    }
#endif

    if (stats) {
        stats->threshold = threshold;
        stats->totalWeights = count;
        stats->prunedWeights = prunedCount;
        stats->effectiveSparsity = (count > 0) ? (float)prunedCount / (float)count : 0.0f;
    }

    return prunedCount;
}
