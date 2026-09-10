#ifndef RUDY_AI_FRONTIER_ARCH_H
#define RUDY_AI_FRONTIER_ARCH_H

#include "rudy/common.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"

// RINA-inspired Frontier Layers & Inference Engines
Value nnGatedResidualNative(int argCount, Value* args);
Value nnLNSNormNative(int argCount, Value* args);
Value nnComplexLinearNative(int argCount, Value* args);
Value nnNGramEmbeddingNative(int argCount, Value* args);
Value nnCrossAttentionNative(int argCount, Value* args);
Value torchKVCacheNative(int argCount, Value* args);
Value torchSpeculativeDecoderNative(int argCount, Value* args);

// Adinda-inspired Frontier Architectures & Optimizers
Value nnHybridModelNative(int argCount, Value* args);
Value nnTextJEPANative(int argCount, Value* args);
Value nnAgenticToolCallerNative(int argCount, Value* args);
Value optimMuonNative(int argCount, Value* args);
bool optimStepMuon(ObjDict* opt);

// Dynamic Forward & Optimization Dispatch
bool nnForwardFrontierArch(const char* typeName, ObjDict* dict, int argCount, Value* args, Value* outResult);

#endif // RUDY_AI_FRONTIER_ARCH_H
