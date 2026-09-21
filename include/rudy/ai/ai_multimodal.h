#ifndef RUDY_AI_MULTIMODAL_H
#define RUDY_AI_MULTIMODAL_H

#include "rudy/common.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"

// =============================================================================
// Vision-Language & Multimodal Architecture (torch.multimodal)
// =============================================================================

// CLIP Vision Transformer & Text Transformer
Value nnCLIPVisionModelNative(int argCount, Value* args);
Value nnCLIPTextModelNative(int argCount, Value* args);
Value nnCLIPModelNative(int argCount, Value* args);
Value nnCLIPContrastiveLossNative(int argCount, Value* args);

// Perceiver Visual Resampler (cross-attention visual patch to LLM token latent compression)
Value nnPerceiverResamplerNative(int argCount, Value* args);

// Whisper Audio Transformer Encoder (1D Conv + Sinusoidal Pos + Transformer)
Value nnWhisperAudioEncoderNative(int argCount, Value* args);

// Forward execution helper for multimodal dicts
bool nnForwardMultimodal(const char* typeName, ObjDict* dict, int argCount, Value* args, Value* outResult);

// Module registration under torchMod
void registerAiMultimodalModules(ObjModule* torchMod);

#endif // RUDY_AI_MULTIMODAL_H
