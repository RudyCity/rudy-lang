#ifndef RUDY_AI_LORA_TRAIN_H
#define RUDY_AI_LORA_TRAIN_H

#include "rudy/common.h"
#include "rudy/ai/ai_rmdl_lora.h"
#include "rudy/core/value.h"

#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    char modelPath[256];
    char outLoraPath[256];
    char datasetPath[256];
    int epochs;
    float learningRate;
    int rank;
    int samplesTrained;
    double initialLoss;
    double finalLoss;
    double durationMs;
} RmdlLoraTrainStats;

/**
 * Fast Local LoRA Trainer:
 * Freezes base model (1-bit / 2-bit / 3-bit / 4-bit) and trains
 * low-rank adapter matrices (A, B) using in-place SGD with Momentum (beta=0.9)
 * over calibration reasoning samples or custom dataset.
 */
bool rmdlTrainLora(const char* modelPath,
                   const char* outLoraPath,
                   const char* datasetPath,
                   int epochs,
                   float lr,
                   int rank,
                   RmdlLoraTrainStats* stats);

/**
 * Native Rudy language binding: torch.lora.train(modelPath, outLoraPath, [options])
 */
Value torchLoraTrainNative(int argCount, Value* args);

#ifdef __cplusplus
}
#endif

#endif // RUDY_AI_LORA_TRAIN_H
