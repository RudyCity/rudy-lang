#ifndef RUDY_AI_DENDRITIC_TRANSFORMER_H
#define RUDY_AI_DENDRITIC_TRANSFORMER_H

#include "rudy/common.h"
#include "rudy/core/value.h"
#include "rudy/core/object.h"

// ============================================================================
// Biologically Inspired Dendritic Transformer & FFN Architecture (v7.227.0)
// ============================================================================

// nn.DendriticFFN(d_model, d_ffn, [num_dendrites=4], [activation="silu"])
Value nnDendriticFFNNative(int argCount, Value* args);

// nn.DendriticTransformerBlock(d_model, n_heads, d_ffn, [num_dendrites=4])
Value nnDendriticTransformerBlockNative(int argCount, Value* args);

// nn.DendriticBridge(dim, [num_dendrites=4], [alpha=0.1])
Value nnDendriticBridgeNative(int argCount, Value* args);

// Forward evaluation dispatch hook
bool nnForwardDendriticTransformer(const char* typeName, ObjDict* dict, int argCount, Value* args, Value* outResult);

// Automatic Dendritic Bridge injection into models
Value injectDendriticBridgesIntoModel(Value modelVal, int branches, double alpha);
bool rmdlInjectDendriticBridgesFile(const char* inPath, const char* outPath, int branches, double alpha);

// Registration hook into torch.nn
void registerDendriticTransformerModule(ObjModule* torchMod, ObjModule* nnMod);

#endif // RUDY_AI_DENDRITIC_TRANSFORMER_H
