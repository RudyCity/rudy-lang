#ifndef RUDY_AI_DENDRITIC_LORA_H
#define RUDY_AI_DENDRITIC_LORA_H

#include "rudy/common.h"
#include "rudy/core/value.h"
#include "rudy/core/object.h"

// ============================================================================
// Dendritic-LoRA (D-LoRA) Non-Linear Adapters (v7.227.0)
// ============================================================================

// nn.DendriticLoRA(in_features, out_features, [rank=4], [num_dendrites=2], [alpha=1.0], [bias=False])
Value nnDendriticLoRANative(int argCount, Value* args);

// Forward evaluation dispatch hook
bool nnForwardDendriticLoRA(const char* typeName, ObjDict* dict, int argCount, Value* args, Value* outResult);

// Registration hook into torch.nn
void registerDendriticLoRAModule(ObjModule* torchMod, ObjModule* nnMod);

#endif // RUDY_AI_DENDRITIC_LORA_H
