#ifndef RUDY_AI_SSM_H
#define RUDY_AI_SSM_H

#include "rudy/common.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"

// =============================================================================
// Linear-Time Sequence & Next-Gen State Space Models (torch.ssm)
// =============================================================================

// Selective Scan Kernel: F.selective_scan(u, delta, A, B, C, D)
Value torchSsmSelectiveScanNative(int argCount, Value* args);

// Mamba & MambaBlock Layer Architecture
Value nnMambaBlockNative(int argCount, Value* args);
Value nnMambaNative(int argCount, Value* args);

// Mixture of Depths (MoD): Dynamic Top-k Token Capacity Routing
Value nnMoDNative(int argCount, Value* args);

// Hybrid Local-Global Attention (Sliding Window + Global Landmark Tokens)
Value nnHybridAttentionNative(int argCount, Value* args);

// Forward execution helper for SSM and dynamic routing dicts
bool nnForwardSsm(const char* typeName, ObjDict* dict, int argCount, Value* args, Value* outResult);

// Module registration under torchMod
void registerAiSsmModules(ObjModule* torchMod);

#endif // RUDY_AI_SSM_H
