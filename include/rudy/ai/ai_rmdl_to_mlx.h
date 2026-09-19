#ifndef RUDY_AI_RMDL_TO_MLX_H
#define RUDY_AI_RMDL_TO_MLX_H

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
} RmdlToMlxStats;

/* Core C API: Convert .rmdl container to Apple MLX model directory (config.json + model.safetensors) */
bool convertRmdlToMlx(const char* rmdlPath, const char* outDir, const char* precision, RmdlToMlxStats* stats);
bool convertRmdlToMlxEx(const char* rmdlPath, const char* outDir, const char* precision, const char* loraPath, float loraScale, RmdlToMlxStats* stats);

/* Native language bindings for Rudy (mlx.from_rmdl, rmdl.to_mlx) */
Value rmdlToMlxNative(int argCount, Value* args);
Value mlxFromRmdlNative(int argCount, Value* args);

/* CLI command handler for `rudy rmdl-to-mlx` */
int handleRmdlToMlxCommand(int argc, const char** argv);

#ifdef __cplusplus
}
#endif

#endif /* RUDY_AI_RMDL_TO_MLX_H */
