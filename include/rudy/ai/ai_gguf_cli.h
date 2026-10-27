#ifndef RUDY_AI_GGUF_CLI_H
#define RUDY_AI_GGUF_CLI_H

#include "rudy/common.h"
#include <stdbool.h>
#include <stddef.h>

bool resolveModelPath(const char* inputPath, char* outPath, size_t outSize);
bool isGgufFile(const char* filePath);
typedef struct {
    char architecture[128];
    char name[256];
    uint64_t parameters;
    uint64_t layers;
    uint64_t embedding;
    uint64_t context;
    uint64_t attentionHeads;
    uint64_t fileBytes;
} GgufModelStats;
bool ggufReadModelStats(const char* filePath, GgufModelStats* stats);
bool ggufQueryGpuMemory(uint64_t* freeBytes, uint64_t* totalBytes);
bool ggufQueryRamMemory(uint64_t* freeBytes, uint64_t* totalBytes);
double ggufEstimateKvGiB(const GgufModelStats* stats, int nCtx);
int ggufRecommendContext(const GgufModelStats* stats, int requested, double freeRamGiB);
int ggufRecommendGpuLayers(const GgufModelStats* stats, int nCtx, double freeVramGiB);
int ggufInspectCli(const char* filePath);
int ggufRunModelCli(const char* filePath, const char* prompt, bool benchMode, int iters,
                    int gpuLayers, int nCtx, int maxTokens,
                    int tierMode, double ramBudgetGiB, double vramBudgetGiB,
                    bool adaptivePasses, double nextPassVramGiB);

#endif // RUDY_AI_GGUF_CLI_H
