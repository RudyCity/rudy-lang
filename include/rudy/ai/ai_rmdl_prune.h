#ifndef RUDY_AI_RMDL_PRUNE_H
#define RUDY_AI_RMDL_PRUNE_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    float pruneRatio;         /* Target pruning ratio [0.0, 1.0) */
    float threshold;          /* Cutoff threshold for zeroing */
    size_t totalWeights;      /* Total elements processed */
    size_t prunedWeights;     /* Number of weights zeroed */
    float effectiveSparsity;  /* Actually achieved sparsity */
} RmdlPruneStats;

/* Calculate optimal magnitude cutoff threshold for given target prune ratio */
float rmdlCalculateMagnitudeThreshold(const float* weights, size_t count, float pruneRatio);

/* Apply magnitude pruning in-place: weights with |w| <= threshold are set to 0.0f */
size_t rmdlApplyMagnitudePruning(float* weights, size_t count, float pruneRatio, RmdlPruneStats* stats);

/* Apply absolute threshold pruning in-place: weights with |w| <= threshold are set to 0.0f */
size_t rmdlApplyThresholdPruning(float* weights, size_t count, float threshold, RmdlPruneStats* stats);

#ifdef __cplusplus
}
#endif

#endif /* RUDY_AI_RMDL_PRUNE_H */
