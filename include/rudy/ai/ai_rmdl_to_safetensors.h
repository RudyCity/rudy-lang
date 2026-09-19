#ifndef RUDY_AI_RMDL_TO_SAFETENSORS_H
#define RUDY_AI_RMDL_TO_SAFETENSORS_H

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
    uint32_t totalTensors;
    uint64_t totalParameters;
    uint64_t inputBytes;
    uint64_t outputBytes;
    double durationMs;
    uint32_t numShards;
} RmdlToSafetensorsStats;

/* Core C API: Convert .rmdl container to standard Hugging Face .safetensors */
bool convertRmdlToSafetensors(const char* rmdlPath, const char* safetensorsPath, const char* precision, RmdlToSafetensorsStats* stats);
bool convertRmdlToSafetensorsEx(const char* rmdlPath, const char* safetensorsPath, const char* precision, const char* loraPath, float loraScale, uint64_t maxShardBytes, RmdlToSafetensorsStats* stats);

/* Native language bindings for Rudy (safetensors.from_rmdl, rmdl.to_safetensors) */
Value rmdlToSafetensorsNative(int argCount, Value* args);
Value safetensorsFromRmdlNative(int argCount, Value* args);

/* CLI command handler for `rudy rmdl-to-safetensors` */
int handleRmdlToSafetensorsCommand(int argc, const char** argv);

#ifdef __cplusplus
}
#endif

#endif /* RUDY_AI_RMDL_TO_SAFETENSORS_H */
