#ifndef RUDY_AI_GENERATION_H
#define RUDY_AI_GENERATION_H

#include "rudy/common.h"
#include "rudy/object.h"
#include "rudy/value.h"

#ifdef __cplusplus
extern "C" {
#endif

// =============================================================================
// Fast Native Byte-Pair Encoding (BPE) Tokenizer
// =============================================================================

Value torchTokenizerBpeNative(int argCount, Value* args);
Value torchTokenizerDefaultNative(int argCount, Value* args);
bool tokenizerDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult);

// =============================================================================
// Multi-Strategy Autoregressive Generation & Sampling Kernels
// =============================================================================

Value torchGenerationSampleNative(int argCount, Value* args);
Value torchGenerationChatTemplateNative(int argCount, Value* args);
Value torchGenerationExtractThinkingNative(int argCount, Value* args);

// Register torch.tokenizer and torch.generation under torchMod
void registerAiGenerationModules(ObjModule* torchMod);

#ifdef __cplusplus
}
#endif

#endif // RUDY_AI_GENERATION_H
