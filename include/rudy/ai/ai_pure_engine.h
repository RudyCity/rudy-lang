#ifndef RUDY_AI_PURE_ENGINE_H
#define RUDY_AI_PURE_ENGINE_H

#include "rudy/common.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"

#ifdef __cplusplus
extern "C" {
#endif

// Pure C11 autoregressive sequence generator for RMDL/Sequential neural models
ObjString* rmdlAutoregressiveGeneratePure(ObjDict* modelDict, const char* prompt,
                                          int maxTokens, double temp, double top_p,
                                          int top_k, ObjDict* tokDict, bool isChat);

#ifdef __cplusplus
}
#endif

#endif // RUDY_AI_PURE_ENGINE_H
