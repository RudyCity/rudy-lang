#ifndef RUDY_AI_DEEPSEEK_ARCH_H
#define RUDY_AI_DEEPSEEK_ARCH_H

#include "rudy/common.h"
#include "rudy/core/value.h"
#include "rudy/core/object.h"

// ============================================================================
// Native DeepSeek V4.1-Flash Architecture Module Constructors
// ============================================================================

// nn.CSA2(dim, num_q, num_kv, head_dim, [mode="full"], [anchor_id=0], [ffn_mult=3.4], [eps=1e-6], [theta=1e7])
Value nnCSA2Native(int argCount, Value* args);

// nn.Engram(dim, [num_slots=512])
Value nnEngramNative(int argCount, Value* args);

// torch.CSA2Cache(num_layers, max_seq_len, num_heads, head_dim)
Value torchCSA2CacheNative(int argCount, Value* args);

// Dynamic forward evaluation dispatch hook for CSA2, Engram, and KVCache
bool nnForwardDeepSeekArch(const char* typeName, ObjDict* dict, int argCount, Value* args, Value* outResult);

// Module registration
void registerDeepSeekArchModule(ObjModule* torchMod, ObjModule* nnMod);

#endif // RUDY_AI_DEEPSEEK_ARCH_H
