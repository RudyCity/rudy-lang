#ifndef RUDY_AI_MLX_CONVERTER_H
#define RUDY_AI_MLX_CONVERTER_H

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
    bool isQuantized;
    int quantBits;
    int groupSize;
} MlxConvertStats;

// Core C API for MLX / SafeTensors to RMDL conversion
bool convertMlxToRmdl(const char* inputPath, const char* rmdlPath, const char* precision, int maxLayers, MlxConvertStats* stats);

// Native bindings for Rudy language (safetensors.to_rmdl, mlx.to_rmdl, mlx.load, torch.convert_mlx)
Value mlxToRmdlNative(int argCount, Value* args);
Value safetensorsToRmdlNative(int argCount, Value* args);
Value mlxLoadNative(int argCount, Value* args);

// CLI handler for `rudy mlx-to-rmdl` and `rudy safetensors-to-rmdl`
int handleMlxToRmdlCommand(int argc, const char** argv);

#ifdef __cplusplus
}
#endif

#endif // RUDY_AI_MLX_CONVERTER_H
