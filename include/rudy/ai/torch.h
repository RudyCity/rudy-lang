#ifndef RUDY_TORCH_H
#define RUDY_TORCH_H

#include "rudy/common.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"

// Factory & Tensor Construction
Value torchTensorNative(int argCount, Value* args);
Value torchZerosNative(int argCount, Value* args);
Value torchOnesNative(int argCount, Value* args);
Value torchRandnNative(int argCount, Value* args);
Value torchRandNative(int argCount, Value* args);
Value torchArangeNative(int argCount, Value* args);
Value torchLinspaceNative(int argCount, Value* args);
Value torchEyeNative(int argCount, Value* args);
Value torchFullNative(int argCount, Value* args);
Value torchEmptyNative(int argCount, Value* args);

// Operations & Math
Value torchAddNative(int argCount, Value* args);
Value torchSubNative(int argCount, Value* args);
Value torchMulNative(int argCount, Value* args);
Value torchDivNative(int argCount, Value* args);
Value torchDotNative(int argCount, Value* args);
Value torchNegNative(int argCount, Value* args);
Value torchArgmaxNative(int argCount, Value* args);
Value torchArgminNative(int argCount, Value* args);
Value torchTopkNative(int argCount, Value* args);
Value torchWhereNative(int argCount, Value* args);
Value torchZerosLikeNative(int argCount, Value* args);
Value torchOnesLikeNative(int argCount, Value* args);
Value torchRandnLikeNative(int argCount, Value* args);
Value torchEmptyLikeNative(int argCount, Value* args);
Value torchFullLikeNative(int argCount, Value* args);
Value torchCosineSimilarityNative(int argCount, Value* args);
Value torchMatmulNative(int argCount, Value* args);
Value torchCatNative(int argCount, Value* args);
Value torchStackNative(int argCount, Value* args);
Value torchClampNative(int argCount, Value* args);
Value torchFlattenNative(int argCount, Value* args);
Value torchReshapeNative(int argCount, Value* args);
Value torchSqueezeNative(int argCount, Value* args);
Value torchUnsqueezeNative(int argCount, Value* args);
Value torchTransposeNative(int argCount, Value* args);
Value torchExpNative(int argCount, Value* args);
Value torchLogNative(int argCount, Value* args);
Value torchSqrtNative(int argCount, Value* args);
Value torchAbsNative(int argCount, Value* args);
Value torchPowNative(int argCount, Value* args);
Value torchSinNative(int argCount, Value* args);
Value torchCosNative(int argCount, Value* args);
Value torchTanhNative(int argCount, Value* args);
Value torchSigmoidNative(int argCount, Value* args);
Value torchReLUNative(int argCount, Value* args);
Value torchSoftmaxNative(int argCount, Value* args);
Value torchSumNative(int argCount, Value* args);
Value torchMeanNative(int argCount, Value* args);
Value torchMaxNative(int argCount, Value* args);
Value torchMinNative(int argCount, Value* args);
Value torchNormNative(int argCount, Value* args);

// Engine & State
Value torchManualSeedNative(int argCount, Value* args);
Value torchNoGradNative(int argCount, Value* args);
Value torchSaveNative(int argCount, Value* args);
Value torchLoadNative(int argCount, Value* args);

// CUDA / Device APIs
Value torchCudaIsAvailableNative(int argCount, Value* args);
Value torchCudaDeviceCountNative(int argCount, Value* args);
Value torchCudaDeviceNameNative(int argCount, Value* args);
Value torchCudaEmptyCacheNative(int argCount, Value* args);
Value torchCudaMemoryAllocatedNative(int argCount, Value* args);

// Autograd Module Shims
Value torchAutogradBackwardNative(int argCount, Value* args);
Value torchAutogradZeroGradNative(int argCount, Value* args);
Value torchAutogradGradNative(int argCount, Value* args);
Value torchAutogradSetGradEnabledNative(int argCount, Value* args);

// torch.utils.data (Dataset & DataLoader)
Value torchDataTensorDatasetNative(int argCount, Value* args);
Value torchDataDataLoaderNative(int argCount, Value* args);

// Registration
void registerTorchModule(void);

#endif // RUDY_TORCH_H
