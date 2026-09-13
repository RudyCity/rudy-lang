#ifndef RUDY_AI_DENDRITIC_ARCH_H
#define RUDY_AI_DENDRITIC_ARCH_H

#include "rudy/common.h"
#include "rudy/core/value.h"
#include "rudy/core/object.h"

// ============================================================================
// Native Dendritic Micro-Neuron Architecture Module Constructors
// ============================================================================

// nn.DendriticLinear(in_features, out_features, [num_dendrites=4], [activation="silu"], [bias=True])
Value nnDendriticLinearNative(int argCount, Value* args);

// nn.MicroNeuronLayer(in_features, out_features, [micro_dim=16], [bias=True])
Value nnMicroNeuronLayerNative(int argCount, Value* args);

// Dynamic forward evaluation dispatch hook for DendriticLinear & MicroNeuronLayer
bool nnForwardDendriticArch(const char* typeName, ObjDict* dict, int argCount, Value* args, Value* outResult);

// Module registration hook into torch.nn
void registerDendriticArchModule(ObjModule* torchMod, ObjModule* nnMod);

#endif // RUDY_AI_DENDRITIC_ARCH_H