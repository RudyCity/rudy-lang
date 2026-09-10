#ifndef RUDY_LLM_PIPELINE_H
#define RUDY_LLM_PIPELINE_H

#include "rudy/common.h"
#include "rudy/core/value.h"
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

// Initialize and register native LLM, RAG, and AI pipeline modules
void initLlmPipelineModules(void);

// Module factory functions for Rudy VM
Value createLlmModule(void);
Value createRagModule(void);

#ifdef __cplusplus
}
#endif

#endif // RUDY_LLM_PIPELINE_H
