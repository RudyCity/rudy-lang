#ifndef RUDY_NN_H
#define RUDY_NN_H

#include "rudy/common.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"

Value nnLinearNative(int argCount, Value* args);
Value nnSequentialNative(int argCount, Value* args);
Value nnReLUNative(int argCount, Value* args);
Value nnSigmoidNative(int argCount, Value* args);
Value nnTanhNative(int argCount, Value* args);
Value nnSoftmaxNative(int argCount, Value* args);
Value nnGELUNative(int argCount, Value* args);
Value nnSiLUNative(int argCount, Value* args);
Value nnIdentityNative(int argCount, Value* args);
Value nnLeReLUNative(int argCount, Value* args);
Value nnDropoutNative(int argCount, Value* args);
Value nnFlattenNative(int argCount, Value* args);
Value nnMSELossNative(int argCount, Value* args);
Value nnCrossEntropyLossNative(int argCount, Value* args);
Value nnBCELossNative(int argCount, Value* args);
Value nnBCEWithLogitsLossNative(int argCount, Value* args);
Value nnL1LossNative(int argCount, Value* args);
Value nnCosineEmbeddingLossNative(int argCount, Value* args);
Value nnTripletMarginLossNative(int argCount, Value* args);
Value nnNLLLossNative(int argCount, Value* args);
Value nnEmbeddingNative(int argCount, Value* args);
Value nnLayerNormNative(int argCount, Value* args);
Value nnRMSNormNative(int argCount, Value* args);
Value nnMultiheadAttentionNative(int argCount, Value* args);
Value nnConv2dNative(int argCount, Value* args);
Value nnMaxPool2dNative(int argCount, Value* args);
Value nnAvgPool2dNative(int argCount, Value* args);
Value nnLoRALinearNative(int argCount, Value* args);
Value nnBitLinearNative(int argCount, Value* args);
Value nnModuleNative(int argCount, Value* args);

Value optimSGDNative(int argCount, Value* args);
Value optimAdamNative(int argCount, Value* args);
Value optimAdamWNative(int argCount, Value* args);
Value optimRMSpropNative(int argCount, Value* args);
Value optimStepNative(int argCount, Value* args);
Value optimZeroGradNative(int argCount, Value* args);

Value nnForwardDict(ObjDict* dict, int argCount, Value* args);

#endif // RUDY_NN_H