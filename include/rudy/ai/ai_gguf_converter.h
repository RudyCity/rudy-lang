#ifndef RUDY_AI_GGUF_CONVERTER_H
#define RUDY_AI_GGUF_CONVERTER_H

#include "rudy/common.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    char architecture[64];
    uint32_t version;
    uint32_t totalLayers;
    uint32_t convertedLayers;
    uint32_t totalTensors;
    uint32_t convertedTensors;
    uint64_t totalParameters;
    uint64_t inputBytes;
    uint64_t outputBytes;
    uint32_t vocabSize;
    uint32_t embeddingDim;
    uint32_t contextLength;
    uint32_t headCount;
    double durationMs;
    bool topicIndexed;
    uint32_t numTopics;
    float coreRatio;
    bool dendritic;
    uint32_t numDendrites;
    bool pruned;
    float pruneRatio;
    bool lowRank;
    uint32_t lowRankDim;
    bool kvCompressed;
    char kvQuant[16];
    bool distilled;
    char teacherModel[64];
} GgufConvertStats;

// Core C API for GGUF to RMDL conversion
bool convertGgufToRmdl(const char* ggufPath, const char* rmdlPath, const char* precision, int maxLayers, GgufConvertStats* stats);

// Native bindings for Rudy language (gguf.to_rmdl, torch.convert_gguf, etc.)
Value ggufToRmdlNative(int argCount, Value* args);
Value torchConvertGgufNative(int argCount, Value* args);

// CLI handler for `rudy gguf-to-rmdl`
int handleGgufToRmdlCommand(int argc, const char** argv);

#ifdef __cplusplus
}
#endif

#endif // RUDY_AI_GGUF_CONVERTER_H
