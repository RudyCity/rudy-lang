#ifndef RUDY_AI_LORA_SVD_H
#define RUDY_AI_LORA_SVD_H

#include "rudy/common.h"
#include "rudy/ai/ai_rmdl_lora.h"
#include "rudy/core/value.h"

#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    char studentPath[256];
    char teacherPath[256];
    char outputPath[256];
    int rank;
    int layersProcessed;
    double residualRmseBefore;
    double residualRmseAfter;
    double durationMs;
} RmdlLoraSvdStats;

/**
 * Fast SVD Residual Extractor:
 * Computes E = W_teacher - W_student for every transformer projection,
 * factors E ≈ B * A via OpenMP Randomized SVD (rank 4..16),
 * and saves the resulting adapter as a binary .lora file.
 */
bool rmdlExtractLoraSvd(const char* studentPath,
                        const char* teacherPath,
                        const char* outLoraPath,
                        int rank,
                        RmdlLoraSvdStats* stats);

/**
 * Low-level truncated SVD factorization:
 * Computes E ≈ B * A where E is [m x n], B is [m x r], A is [r x n].
 */
void rmdlTruncatedSvd(const float* E, int m, int n, int r, float* outB, float* outA);

/**
 * Native Rudy language binding: torch.lora.extract_svd(student, teacher, outPath, options)
 */
Value torchLoraExtractSvdNative(int argCount, Value* args);

#ifdef __cplusplus
}
#endif

#endif // RUDY_AI_LORA_SVD_H
