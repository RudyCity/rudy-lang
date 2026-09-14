#ifndef RUDY_AI_RETRAIN_DISTILL_H
#define RUDY_AI_RETRAIN_DISTILL_H

#include "rudy/common.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    char inputModel[256];
    char outputModel[256];
    char targetPrecision[32];
    int epochs;
    float learningRate;
    float temperature;
    char datasetPath[256];
    int batchSize;
    int maxTokens;
    char teacherModel[256];
    double initialLoss;
    double finalLoss;
    double teacherAlignment;
    double durationMs;
} RmdlRetrainStats;

// Core C API for QAT Distillation Retraining (Supports both GGUF and RMDL input, with optional Teacher)
bool rmdlRetrainModelEx(const char* inputPath, const char* outputPath, const char* precision,
                       int epochs, float lr, float temperature, const char* datasetPath,
                       int batchSize, int maxTokens, const char* teacherPath, RmdlRetrainStats* stats);

bool rmdlRetrainModel(const char* inputPath, const char* outputPath, const char* precision,
                      int epochs, float lr, float temperature, const char* datasetPath,
                      int batchSize, int maxTokens, RmdlRetrainStats* stats);

// Native bindings for Rudy language (torch.retrain_model & torch.distill_step)
Value torchRetrainModelNative(int argCount, Value* args);
Value torchDistillStepNative(int argCount, Value* args);
double computeTokenKlDivergence(const double* teacherLogits, const double* studentLogits, int64_t vocabSize, double temperature);

// CLI handler for `rudy retrain-model` and `rudy retrain`
int handleRetrainCommand(int argc, const char** argv);

#ifdef __cplusplus
}
#endif

#endif // RUDY_AI_RETRAIN_DISTILL_H
