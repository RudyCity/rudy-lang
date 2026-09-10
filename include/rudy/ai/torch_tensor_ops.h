#ifndef RUDY_TORCH_TENSOR_OPS_H
#define RUDY_TORCH_TENSOR_OPS_H

#include "rudy/common.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"

// Native PyTorch tensor manipulation operations
Value torchTriuNative(int argCount, Value* args);
Value torchTrilNative(int argCount, Value* args);
Value torchMaskedFillNative(int argCount, Value* args);
Value torchPermuteNative(int argCount, Value* args);
Value torchGatherNative(int argCount, Value* args);

// Registration into torch module
void registerTorchTensorOpsModule(ObjModule* torchMod);

#endif // RUDY_TORCH_TENSOR_OPS_H
