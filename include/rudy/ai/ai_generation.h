#ifndef RUDY_AI_GENERATION_H
#define RUDY_AI_GENERATION_H

#include "rudy/common.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"

#ifdef __cplusplus
extern "C" {
#endif

// =============================================================================
// Fast Native Byte-Pair Encoding (BPE) Tokenizer
// =============================================================================

Value torchTokenizerBpeNative(int argCount, Value* args);
Value torchTokenizerDefaultNative(int argCount, Value* args);
bool tokenizerDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult);
Value bpeEncodeText(ObjDict* tokDict, const char* text, int textLen);
Value bpeDecodeTokens(ObjDict* tokDict, Value tokensVal);
ObjTensor* prepareModelInputTensor(ObjDict* dict, ObjTensor* inTokens);

// =============================================================================
// Multi-Strategy Autoregressive Generation & Sampling Kernels
// =============================================================================

Value torchGenerationSampleNative(int argCount, Value* args);
Value torchGenerationChatTemplateNative(int argCount, Value* args);
Value torchGenerationExtractThinkingNative(int argCount, Value* args);

// End-to-End Autoregressive Model Generation (.rmdl & Native Models)
Value torchModelGenerateNative(int argCount, Value* args);
Value torchModelChatNative(int argCount, Value* args);
bool modelDispatchGenerate(ObjDict* dict, const char* methodName, int argCount, Value* args, Value* outResult);
int rmdlRunTextGenerationCli(const char* modelPath, const char* prompt, int maxTokens, double temp);
int rmdlRunTextGenerationCliEx(const char* modelPath, const char* prompt, int maxTokens, double temp, const char* loraPath);
int rmdlRunTextGenerationCliPure(const char* modelPath, const char* prompt, int maxTokens, double temp);

// Register torch.tokenizer, torch.generation, torch.generate and torch.chat under torchMod
void registerAiGenerationModules(ObjModule* torchMod);

#ifdef __cplusplus
}
#endif

#endif // RUDY_AI_GENERATION_H
