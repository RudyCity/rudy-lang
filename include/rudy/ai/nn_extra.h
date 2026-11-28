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
Value nnFunctionalFlashAttention2Native(int argCount, Value* args);

// Generative Vision & Convolutional Extensions
Value nnConvTranspose2dNative(int argCount, Value* args);
Value nnUpsampleNative(int argCount, Value* args);
Value nnPixelShuffleNative(int argCount, Value* args);
Value nnPatchEmbedNative(int argCount, Value* args);

// Vision Transforms (torchvision.transforms)
Value nnTransformsComposeNative(int argCount, Value* args);
Value nnTransformsResizeNative(int argCount, Value* args);
Value nnTransformsNormalizeNative(int argCount, Value* args);
Value nnTransformsRandomCropNative(int argCount, Value* args);
Value nnTransformsRandomHorizontalFlipNative(int argCount, Value* args);
Value nnTransformsToTensorNative(int argCount, Value* args);

// Recurrent & Time-Series Networks
Value nnRNNNative(int argCount, Value* args);
Value nnLSTMNative(int argCount, Value* args);
Value nnGRUNative(int argCount, Value* args);
Value nnCTCLossNative(int argCount, Value* args);
Value nnSinusoidalPositionalEncodingNative(int argCount, Value* args);
Value nnALiBiNative(int argCount, Value* args);

// Graph Neural Networks (torch.nn.geometric)
Value nnGCNConvNative(int argCount, Value* args);
Value nnGATConvNative(int argCount, Value* args);
Value nnSAGEConvNative(int argCount, Value* args);
Value nnGlobalMeanPoolNative(int argCount, Value* args);
Value nnGlobalMaxPoolNative(int argCount, Value* args);
Value nnGlobalAddPoolNative(int argCount, Value* args);

// Post-Training Quantization (torch.quantization & nn.Linear4bit / 8bit)
Value nnLinear4bitNative(int argCount, Value* args);
Value nnLinear8bitNative(int argCount, Value* args);
Value torchQuantizeDynamicNative(int argCount, Value* args);

// PEFT & Parameter-Efficient Fine-Tuning (torch.peft / peft)
Value peftLoraConfigNative(int argCount, Value* args);
Value peftGetPeftModelNative(int argCount, Value* args);

// Forward execution helper for extra layers
bool nnForwardExtra(const char* typeName, ObjDict* dict, int argCount, Value* args, Value* outResult);

// Learning Rate Schedulers (torch.optim.lr_scheduler)
Value schedulerStepLRNative(int argCount, Value* args);
Value schedulerCosineAnnealingLRNative(int argCount, Value* args);
Value schedulerCosineAnnealingWarmRestartsNative(int argCount, Value* args);
Value schedulerOneCycleLRNative(int argCount, Value* args);
Value schedulerLinearLRNative(int argCount, Value* args);
Value schedulerMultiStepLRNative(int argCount, Value* args);
Value schedulerStepNative(int argCount, Value* args);
Value schedulerGetLastLRNative(int argCount, Value* args);

// Model Formats: SafeTensors & ONNX
Value safetensorsSaveNative(int argCount, Value* args);
Value safetensorsSaveF64Native(int argCount, Value* args);
Value safetensorsLoadNative(int argCount, Value* args);
Value torchOnnxExportNative(int argCount, Value* args);

// Training Visualizer & Plotting
Value plotLossNative(int argCount, Value* args);

#endif // RUDY_NN_EXTRA_H
