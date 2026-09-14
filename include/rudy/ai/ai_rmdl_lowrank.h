#ifndef RUDY_AI_RMDL_LOWRANK_H
#define RUDY_AI_RMDL_LOWRANK_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int rows;
    int cols;
    int rank;
    float compressionRatio;
    double reconstructionMse;
} RmdlLowRankStats;

/*
 * Factorize matrix W [rows x cols] into A [rows x rank] and B [rank x cols]
 * using Randomized/Power-Iteration Singular Value Decomposition (SVD).
 */
bool rmdlFactorizeMatrix(const float* W, int rows, int cols, int targetRank, float* outA, float* outB);

/*
 * In-place Truncated Low-Rank Reconstruction:
 * W [rows x cols] is replaced with its rank-R projection A * B.
 * Filters high-frequency spectral noise and compresses parameter manifold.
 */
bool rmdlApplyLowRankCompression(float* W, int rows, int cols, int targetRank, RmdlLowRankStats* stats);

#ifdef __cplusplus
}
#endif

#endif /* RUDY_AI_RMDL_LOWRANK_H */
