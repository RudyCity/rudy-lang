#ifndef RUDY_AI_ADVANCED_ARCH_H
#define RUDY_AI_ADVANCED_ARCH_H

#include "rudy/common.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"

// RINA-inspired Generative & Attention Architectures
Value nnMLANative(int argCount, Value* args);
Value nnMoENative(int argCount, Value* args);
Value nnRoPENative(int argCount, Value* args);
Value nnKDANative(int argCount, Value* args);
Value nnMatryoshkaEmbeddingNative(int argCount, Value* args);
Value torchApplyRotaryEmbNative(int argCount, Value* args);
Value torchMrlSliceNative(int argCount, Value* args);

// Adinda-inspired Streaming, JEPA & RL Objectives
Value nnTTTLinearNative(int argCount, Value* args);
Value nnTTTSequenceNative(int argCount, Value* args);
Value nnVICRegLossNative(int argCount, Value* args);
Value nnGRPOLossNative(int argCount, Value* args);
Value nnLatentAnomalyDetectorNative(int argCount, Value* args);
Value nnLatentWorldModelNative(int argCount, Value* args);

// Dynamic Forward Evaluation Dispatch
bool nnForwardAdvancedArch(const char* typeName, ObjDict* dict, int argCount, Value* args, Value* outResult);

#endif // RUDY_AI_ADVANCED_ARCH_H
