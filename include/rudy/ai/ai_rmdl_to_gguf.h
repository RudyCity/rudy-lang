#ifndef RUDY_AI_RMDL_TO_GGUF_H
#define RUDY_AI_RMDL_TO_GGUF_H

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
} RmdlToGgufStats;

/* Core C API for RMDL to GGUF conversion */
bool convertRmdlToGguf(const char* rmdlPath, const char* ggufPath, const char* precision, RmdlToGgufStats* stats);
bool convertRmdlToGgufEx(const char* rmdlPath, const char* ggufPath, const char* precision, const char* loraPath, float loraScale, RmdlToGgufStats* stats);
bool exportDictToGguf(ObjDict* model, const char* ggufPath, const char* precision, ObjDict* extraMeta, RmdlToGgufStats* stats);

/* Native language bindings for Rudy */
Value rmdlToGgufNative(int argCount, Value* args);
Value ggufFromRmdlNative(int argCount, Value* args);
Value torchExportGgufNative(int argCount, Value* args);

/* CLI command handler for `rudy rmdl-to-gguf` */
int handleRmdlToGgufCommand(int argc, const char** argv);

#ifdef __cplusplus
}
#endif

#endif /* RUDY_AI_RMDL_TO_GGUF_H */
