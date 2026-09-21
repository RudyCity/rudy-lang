#ifndef RUDY_NN_EXTRA_H
#define RUDY_NN_EXTRA_H

#include "rudy/common.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"

// Extra Neural Network Layers (Transformers, Vision, PEFT, Quantization)
Value nnEmbeddingNative(int argCount, Value* args);
Value nnLayerNormNative(int argCount, Value* args);
Value nnRMSNormNative(int argCount, Value* args);
Value nnMultiheadAttentionNative(int argCount, Value* args);
Value nnConv2dNative(int argCount, Value* args);
Value nnMaxPool2dNative(int argCount, Value* args);
Value nnAvgPool2dNative(int argCount, Value* args);
Value nnAdaptiveAvgPool2dNative(int argCount, Value* args);
Value nnConv1dNative(int argCount, Value* args);
Value nnLoRALinearNative(int argCount, Value* args);
Value nnBitLinearNative(int argCount, Value* args);

// Functional wrappers (torch.nn.functional)
Value nnFunctionalConv2dNative(int argCount, Value* args);
Value nnFunctionalConv1dNative(int argCount, Value* args);
Value nnFunctionalMaxPool2dNative(int argCount, Value* args);
Value nnFunctionalAvgPool2dNative(int argCount, Value* args);
Value nnFunctionalAdaptiveAvgPool2dNative(int argCount, Value* args);

// Forward execution helper for extra layers
bool nnForwardExtra(const char* typeName, ObjDict* dict, int argCount, Value* args, Value* outResult);

// Learning Rate Schedulers (torch.optim.lr_scheduler)
Value schedulerStepLRNative(int argCount, Value* args);
Value schedulerCosineAnnealingLRNative(int argCount, Value* args);
Value schedulerLinearLRNative(int argCount, Value* args);
Value schedulerMultiStepLRNative(int argCount, Value* args);
Value schedulerStepNative(int argCount, Value* args);
Value schedulerGetLastLRNative(int argCount, Value* args);

// Model Formats: SafeTensors & ONNX
Value safetensorsSaveNative(int argCount, Value* args);
Value safetensorsLoadNative(int argCount, Value* args);
Value torchOnnxExportNative(int argCount, Value* args);

// Training Visualizer & Plotting
Value plotLossNative(int argCount, Value* args);

#endif // RUDY_NN_EXTRA_H
