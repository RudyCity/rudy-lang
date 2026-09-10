#ifndef RUDY_ONNX_ENGINE_H
#define RUDY_ONNX_ENGINE_H

#include "rudy/common.h"
#include "rudy/core/value.h"
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

// =============================================================================
// ONNX Runtime C API Dynamic Loader & Tensor Engine
// =============================================================================

typedef struct {
    char modelPath[512];
    bool isLoaded;
    int numInputs;
    int numOutputs;
    char inputNames[8][64];
    char outputNames[8][64];
} OnnxSession;

void initOnnxEngine(void);
void freeOnnxEngine(void);

bool isOnnxAvailable(void);
const char* getOnnxVersion(void);

OnnxSession* onnxSessionCreate(const char* modelPath);
void onnxSessionFree(OnnxSession* session);
Value onnxSessionRun(OnnxSession* session, Value inputDict);

// Factory function returning onnx module dictionary
Value createOnnxModule(void);

#ifdef __cplusplus
}
#endif

#endif // RUDY_ONNX_ENGINE_H
