#ifndef RUDY_TORCH_OPS_H
#define RUDY_TORCH_OPS_H

#include "rudy/common.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"

// Register additional PyTorch parity tensor operations in torch module
void registerTorchOpsModule(ObjModule* torchMod);

// Native function declarations
Value torchSplitNative(int argCount, Value* args);
Value torchChunkNative(int argCount, Value* args);
Value torchVarNative(int argCount, Value* args);
Value torchStdNative(int argCount, Value* args);
Value torchCumsumNative(int argCount, Value* args);
Value torchScaledDotProductAttentionNative(int argCount, Value* args);
Value torchSplitHeadsNative(int argCount, Value* args);
Value torchMergeHeadsNative(int argCount, Value* args);
Value torchQuantGemvNative(int argCount, Value* args);
Value torchQuantDequantizeNative(int argCount, Value* args);
Value torchGenerationSampleStreamNative(int argCount, Value* args);
Value torchSwiGLUNative(int argCount, Value* args);
Value torchGLUNative(int argCount, Value* args);
Value nnSwiGLUNative(int argCount, Value* args);
Value torchGenerationGenerateNative(int argCount, Value* args);

#endif // RUDY_TORCH_OPS_H
