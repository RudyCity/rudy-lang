#ifndef RUDY_AI_SERVING_H
#define RUDY_AI_SERVING_H

#include "rudy/common.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"

#ifdef __cplusplus
extern "C" {
#endif

// =============================================================================
// Zero-Dependency OpenAI-Compatible HTTP & SSE Streaming Inference Server
// =============================================================================

Value torchServingCreateServerNative(int argCount, Value* args);
Value torchServingHandleRequestNative(int argCount, Value* args);
Value torchServingStartNative(int argCount, Value* args);
Value torchServingPagedBlockPoolNative(int argCount, Value* args);
Value torchServingContinuousBatchSchedulerNative(int argCount, Value* args);
Value openaiServeNative(int argCount, Value* args);

bool servingDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult);

// CLI handler for `rudy serve <model.rmdl> [--port 8080]`
int handleServeCommand(int argc, const char** argv);

// Test seam: runs the ChatML prompt assembler without a live socket. Used by
// tests/test_suite_security_p0.c to pin the bounded-offset behaviour (FIX-03).
bool rudyTestExtractChatMLPrompt(const char* json, char* outPrompt, size_t maxPromptLen);

// Core HTTP & SSE Streaming Server Runner
int runAiHttpServer(const char* modelPath, int port, const char* host, const char* modelName,
                    int nGpuLayers, int nCtx, int nThreads);

// Register torch.serving under torchMod
void registerAiServingModules(ObjModule* torchMod);

#ifdef __cplusplus
}
#endif

#endif // RUDY_AI_SERVING_H
