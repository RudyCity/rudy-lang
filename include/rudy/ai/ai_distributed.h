#ifndef RUDY_AI_DISTRIBUTED_H
#define RUDY_AI_DISTRIBUTED_H

#include "rudy/common.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"

// =============================================================================
// Distributed & Sharded Training Primitives (torch.distributed)
// =============================================================================

// Tensor Parallelism (TP) Column-Parallel & Row-Parallel Linear Layers
Value nnColumnParallelLinearNative(int argCount, Value* args);
Value nnRowParallelLinearNative(int argCount, Value* args);

// Fully Sharded Data Parallel (FSDP / ZeRO-3) Wrapper & Memory Telemetry
Value torchDistributedFsdpNative(int argCount, Value* args);

// Pipeline Parallelism (PP) Stage Partitioning & 1F1B Micro-batch Scheduling
Value torchDistributedPipelineParallelNative(int argCount, Value* args);

// Forward execution helper for distributed dicts
bool nnForwardDistributed(const char* typeName, ObjDict* dict, int argCount, Value* args, Value* outResult);

// Module registration under torchMod
void registerAiDistributedModules(ObjModule* torchMod);

#endif // RUDY_AI_DISTRIBUTED_H
