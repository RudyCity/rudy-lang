#ifndef RUDY_AI_BPE_H
#define RUDY_AI_BPE_H

#include "rudy/common.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"

#ifdef __cplusplus
extern "C" {
#endif

// =============================================================================
// Fast Native Byte-Pair Encoding (BPE) Tokenizer with Rank-Priority Merges
// =============================================================================

Value torchTokenizerBpeNative(int argCount, Value* args);
Value torchTokenizerDefaultNative(int argCount, Value* args);
bool tokenizerDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult);
Value bpeEncodeText(ObjDict* tokDict, const char* text, int textLen);
Value bpeDecodeTokens(ObjDict* tokDict, Value tokensVal);

#ifdef __cplusplus
}
#endif

#endif // RUDY_AI_BPE_H
