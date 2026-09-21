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

// Math & Elementwise Functions
Value torchRsqrtNative(int argCount, Value* args);
Value torchSignNative(int argCount, Value* args);
Value torchRoundNative(int argCount, Value* args);
Value torchFloorNative(int argCount, Value* args);
Value torchCeilNative(int argCount, Value* args);
Value torchTruncNative(int argCount, Value* args);
Value torchLog1pNative(int argCount, Value* args);
Value torchExpm1Native(int argCount, Value* args);
Value torchSquareNative(int argCount, Value* args);
Value torchReciprocalNative(int argCount, Value* args);
Value torchMaximumNative(int argCount, Value* args);
Value torchMinimumNative(int argCount, Value* args);
Value torchClampMinNative(int argCount, Value* args);
Value torchClampMaxNative(int argCount, Value* args);

// Neural Network Activations & Layers
Value nnMishNative(int argCount, Value* args);
Value nnSoftplusNative(int argCount, Value* args);
Value nnELUNative(int argCount, Value* args);
Value nnSELUNative(int argCount, Value* args);
Value nnHardswishNative(int argCount, Value* args);
Value nnHardsigmoidNative(int argCount, Value* args);

// Loss Functions
Value nnHuberLossNative(int argCount, Value* args);

// Functional Utilities
Value functionalPadNative(int argCount, Value* args);
Value functionalOneHotNative(int argCount, Value* args);
Value functionalLogSoftmaxNative(int argCount, Value* args);

#endif // RUDY_TORCH_OPS_H
