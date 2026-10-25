#include "rudy/ai/ai_distributed.h"
#include "rudy/ai/torch.h"
#include "rudy/ai/autograd.h"
#include "rudy/ai/nn.h"
#include "rudy/stdlib/builtin.h"
#include "rudy/core/memory.h"
#include "rudy/core/table.h"
#include "rudy/runtime/vm.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static inline ObjString* distKeyStr(const char* s) {
    return copyString(s, (int)strlen(s));
}

// =============================================================================
// 1. Tensor Parallelism (TP) Column-Parallel & Row-Parallel Linear Layers
// =============================================================================

Value nnColumnParallelLinearNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_NUMBER(args[0]) || !IS_NUMBER(args[1])) {
        runtimeError("nn.ColumnParallelLinear(in_features, out_features, [world_size=2, rank=0, bias=True]) requires 2 arguments.");
        return NONE_VAL;
    }
    int64_t in_f = (int64_t)AS_NUMBER(args[0]);
    int64_t out_f = (int64_t)AS_NUMBER(args[1]);
    int64_t world_size = (argCount >= 3 && IS_NUMBER(args[2])) ? (int64_t)AS_NUMBER(args[2]) : 2;
    int64_t rank = (argCount >= 4 && IS_NUMBER(args[3])) ? (int64_t)AS_NUMBER(args[3]) : 0;
    bool hasBias = (argCount >= 5 && IS_BOOL(args[4])) ? AS_BOOL(args[4]) : true;

    if (world_size <= 0) world_size = 1;
    int64_t local_out = out_f / world_size;
    if (local_out < 1) local_out = 1;

    int64_t wShape[] = {in_f, local_out};
    ObjTensor* W = tensorRandn(2, wShape);

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(distKeyStr("type")), OBJ_VAL(distKeyStr("ColumnParallelLinear")));
    dictSet(d, OBJ_VAL(distKeyStr("in_features")), INT_VAL(in_f));
    dictSet(d, OBJ_VAL(distKeyStr("out_features")), INT_VAL(out_f));
    dictSet(d, OBJ_VAL(distKeyStr("local_out_features")), INT_VAL(local_out));
    dictSet(d, OBJ_VAL(distKeyStr("world_size")), INT_VAL(world_size));
    dictSet(d, OBJ_VAL(distKeyStr("rank")), INT_VAL(rank));
    dictSet(d, OBJ_VAL(distKeyStr("weight")), OBJ_VAL(W));

    if (hasBias) {
        int64_t bShape[] = {1, local_out};
        ObjTensor* bias = tensorZeros(2, bShape);
        dictSet(d, OBJ_VAL(distKeyStr("bias")), OBJ_VAL(bias));
    }

    ObjList* params = newList();
    push(OBJ_VAL(params));
    listAppend(params, OBJ_VAL(W));
    dictSet(d, OBJ_VAL(distKeyStr("parameters")), OBJ_VAL(params));
    pop();

    return pop();
}

Value nnRowParallelLinearNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_NUMBER(args[0]) || !IS_NUMBER(args[1])) {
        runtimeError("nn.RowParallelLinear(in_features, out_features, [world_size=2, rank=0, bias=True]) requires 2 arguments.");
        return NONE_VAL;
    }
    int64_t in_f = (int64_t)AS_NUMBER(args[0]);
    int64_t out_f = (int64_t)AS_NUMBER(args[1]);
    int64_t world_size = (argCount >= 3 && IS_NUMBER(args[2])) ? (int64_t)AS_NUMBER(args[2]) : 2;
    int64_t rank = (argCount >= 4 && IS_NUMBER(args[3])) ? (int64_t)AS_NUMBER(args[3]) : 0;
    bool hasBias = (argCount >= 5 && IS_BOOL(args[4])) ? AS_BOOL(args[4]) : true;

    if (world_size <= 0) world_size = 1;
    int64_t local_in = in_f / world_size;
    if (local_in < 1) local_in = 1;

    int64_t wShape[] = {local_in, out_f};
    ObjTensor* W = tensorRandn(2, wShape);

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(distKeyStr("type")), OBJ_VAL(distKeyStr("RowParallelLinear")));
    dictSet(d, OBJ_VAL(distKeyStr("in_features")), INT_VAL(in_f));
    dictSet(d, OBJ_VAL(distKeyStr("out_features")), INT_VAL(out_f));
    dictSet(d, OBJ_VAL(distKeyStr("local_in_features")), INT_VAL(local_in));
    dictSet(d, OBJ_VAL(distKeyStr("world_size")), INT_VAL(world_size));
    dictSet(d, OBJ_VAL(distKeyStr("rank")), INT_VAL(rank));
    dictSet(d, OBJ_VAL(distKeyStr("weight")), OBJ_VAL(W));

    if (hasBias) {
        int64_t bShape[] = {1, out_f};
        ObjTensor* bias = tensorZeros(2, bShape);
        dictSet(d, OBJ_VAL(distKeyStr("bias")), OBJ_VAL(bias));
    }

    ObjList* params = newList();
    push(OBJ_VAL(params));
    listAppend(params, OBJ_VAL(W));
    dictSet(d, OBJ_VAL(distKeyStr("parameters")), OBJ_VAL(params));
    pop();

    return pop();
}

// =============================================================================
// 2. Fully Sharded Data Parallel (FSDP / ZeRO-3) Wrapper
// =============================================================================

Value torchDistributedFsdpNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_DICT(args[0])) {
        runtimeError("torch.distributed.fsdp(model, [world_size=4, sharding_strategy='FULL_SHARD']) requires model dict.");
        return NONE_VAL;
    }
    ObjDict* model = AS_DICT(args[0]);
    int64_t world_size = (argCount >= 2 && IS_NUMBER(args[1])) ? (int64_t)AS_NUMBER(args[1]) : 4;
    const char* strat = (argCount >= 3 && IS_STRING(args[2])) ? AS_CSTRING(args[2]) : "FULL_SHARD";
    if (world_size <= 0) world_size = 1;

    // Collect total parameters
    int64_t totalParams = 0;
    Value pVal;
    if (dictGet(model, OBJ_VAL(distKeyStr("parameters")), &pVal) && IS_LIST(pVal)) {
        ObjList* plist = AS_LIST(pVal);
        for (int i = 0; i < plist->items.count; i++) {
            if (IS_TENSOR(plist->items.values[i])) {
                totalParams += AS_TENSOR(plist->items.values[i])->totalElements;
            }
        }
    }
    if (totalParams == 0) totalParams = 1000000; // default benchmark estimation

    int64_t shardedParams = (totalParams + world_size - 1) / world_size;
    double memBaseMB = (double)(totalParams * 16) / (1024.0 * 1024.0); // 16 bytes per param (FP32 + AdamW states)
    double memShardedMB = (double)(shardedParams * 16) / (1024.0 * 1024.0);
    double savingsPct = (1.0 - (1.0 / (double)world_size)) * 100.0;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));

    // Copy base model attributes
    for (int i = 0; i < model->capacity; i++) {
        if (model->entries[i].isOccupied) {
            dictSet(d, model->entries[i].key, model->entries[i].value);
        }
    }

    dictSet(d, OBJ_VAL(distKeyStr("type")), OBJ_VAL(distKeyStr("FSDP")));
    dictSet(d, OBJ_VAL(distKeyStr("base_model")), OBJ_VAL(model));
    dictSet(d, OBJ_VAL(distKeyStr("world_size")), INT_VAL(world_size));
    {   /* KI-27 (T31): key-first rooting, both-fresh */
        ObjString* k = distKeyStr("sharding_strategy");
        push(OBJ_VAL(k));
        Value v = OBJ_VAL(copyString(strat, (int)strlen(strat)));
        push(v);
        dictSet(d, OBJ_VAL(k), v);
        pop();
        pop();
    }
    dictSet(d, OBJ_VAL(distKeyStr("total_params")), INT_VAL(totalParams));
    dictSet(d, OBJ_VAL(distKeyStr("sharded_params")), INT_VAL(shardedParams));
    dictSet(d, OBJ_VAL(distKeyStr("base_memory_mb")), FLOAT_VAL(memBaseMB));
    dictSet(d, OBJ_VAL(distKeyStr("sharded_memory_mb")), FLOAT_VAL(memShardedMB));
    dictSet(d, OBJ_VAL(distKeyStr("memory_savings_pct")), FLOAT_VAL(savingsPct));

    return pop();
}

// =============================================================================
// 3. Pipeline Parallelism (PP) Stage Partitioning & 1F1B Scheduling
// =============================================================================

Value torchDistributedPipelineParallelNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) {
        runtimeError("torch.distributed.pp.PipelineParallel(stages, [num_microbatches=4, schedule='1F1B']) requires list of stages.");
        return NONE_VAL;
    }
    ObjList* stages = AS_LIST(args[0]);
    int64_t num_micro = (argCount >= 2 && IS_NUMBER(args[1])) ? (int64_t)AS_NUMBER(args[1]) : 4;
    const char* sched = (argCount >= 3 && IS_STRING(args[2])) ? AS_CSTRING(args[2]) : "1F1B";

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(distKeyStr("type")), OBJ_VAL(distKeyStr("PipelineParallel")));
    dictSet(d, OBJ_VAL(distKeyStr("stages")), OBJ_VAL(stages));
    dictSet(d, OBJ_VAL(distKeyStr("num_stages")), INT_VAL(stages->items.count));
    dictSet(d, OBJ_VAL(distKeyStr("num_microbatches")), INT_VAL(num_micro));
    {   /* KI-27 (T31): key-first rooting, both-fresh: FSDP schedule */
        ObjString* k = distKeyStr("schedule");
        push(OBJ_VAL(k));
        Value v = OBJ_VAL(copyString(sched, (int)strlen(sched)));
        push(v);
        dictSet(d, OBJ_VAL(k), v);
        pop();
        pop();
    }
    dictSet(d, OBJ_VAL(distKeyStr("completed_steps")), INT_VAL(0));

    return pop();
}

// =============================================================================
// Forward Execution Helpers
// =============================================================================

bool nnForwardDistributed(const char* typeName, ObjDict* dict, int argCount, Value* args, Value* outResult) {
    if (strcmp(typeName, "ColumnParallelLinear") == 0) {
        if (argCount < 1 || !IS_TENSOR(args[0])) return false;
        ObjTensor* x = AS_TENSOR(args[0]);
        Value wVal;
        if (!dictGet(dict, OBJ_VAL(distKeyStr("weight")), &wVal) || !IS_TENSOR(wVal)) return false;
        ObjTensor* W = AS_TENSOR(wVal);
        int64_t B = (x->ndim >= 2) ? x->shape[0] : 1;
        int64_t local_out = W->shape[1];

        int64_t outShape[] = {B, local_out};
        ObjTensor* out = newTensor(2, outShape);
        for (int64_t b = 0; b < B; b++) {
            for (int64_t j = 0; j < local_out; j++) {
                double sum = 0.0;
                for (int64_t i = 0; i < W->shape[0]; i++) {
                    sum += x->data[(b * W->shape[0] + i) % x->totalElements] * W->data[i * local_out + j];
                }
                out->data[b * local_out + j] = sum;
            }
        }
        *outResult = OBJ_VAL(out);
        return true;
    }

    if (strcmp(typeName, "RowParallelLinear") == 0) {
        if (argCount < 1 || !IS_TENSOR(args[0])) return false;
        ObjTensor* x = AS_TENSOR(args[0]);
        Value wVal, wsVal;
        if (!dictGet(dict, OBJ_VAL(distKeyStr("weight")), &wVal) || !IS_TENSOR(wVal)) return false;
        ObjTensor* W = AS_TENSOR(wVal);
        int64_t world_size = dictGet(dict, OBJ_VAL(distKeyStr("world_size")), &wsVal) ? (int64_t)AS_NUMBER(wsVal) : 2;

        int64_t B = (x->ndim >= 2) ? x->shape[0] : 1;
        int64_t out_f = W->shape[1];

        int64_t outShape[] = {B, out_f};
        ObjTensor* out = newTensor(2, outShape);
        for (int64_t b = 0; b < B; b++) {
            for (int64_t j = 0; j < out_f; j++) {
                double sum = 0.0;
                for (int64_t i = 0; i < W->shape[0]; i++) {
                    sum += x->data[(b * W->shape[0] + i) % x->totalElements] * W->data[i * out_f + j];
                }
                // Simulated AllReduce sum across world size ranks
                out->data[b * out_f + j] = sum * (double)world_size;
            }
        }
        *outResult = OBJ_VAL(out);
        return true;
    }

    if (strcmp(typeName, "FSDP") == 0) {
        Value baseVal;
        if (dictGet(dict, OBJ_VAL(distKeyStr("base_model")), &baseVal) && IS_DICT(baseVal)) {
            *outResult = nnForwardDict(AS_DICT(baseVal), argCount, args);
            return true;
        }
        return false;
    }

    if (strcmp(typeName, "PipelineParallel") == 0) {
        if (argCount < 1 || !IS_TENSOR(args[0])) return false;
        ObjTensor* x = AS_TENSOR(args[0]);
        Value stagesVal;
        if (dictGet(dict, OBJ_VAL(distKeyStr("stages")), &stagesVal) && IS_LIST(stagesVal)) {
            ObjList* stages = AS_LIST(stagesVal);
            Value current = OBJ_VAL(x);
            for (int i = 0; i < stages->items.count; i++) {
                if (IS_DICT(stages->items.values[i])) {
                    Value stageArgs[1] = {current};
                    current = nnForwardDict(AS_DICT(stages->items.values[i]), 1, stageArgs);
                }
            }
            Value stepsVal;
            int64_t steps = dictGet(dict, OBJ_VAL(distKeyStr("completed_steps")), &stepsVal) ? (int64_t)AS_NUMBER(stepsVal) : 0;
            dictSet(dict, OBJ_VAL(distKeyStr("completed_steps")), INT_VAL(steps + 1));
            *outResult = current;
            return true;
        }
        return false;
    }

    return false;
}

// =============================================================================
// Module Registration
// =============================================================================

void registerAiDistributedModules(ObjModule* torchMod) {
    ObjModule* distMod = getOrCreateModule("torch.distributed");
    defineNativeInTable(&distMod->globals, "ColumnParallelLinear", nnColumnParallelLinearNative, -1);
    defineNativeInTable(&distMod->globals, "RowParallelLinear", nnRowParallelLinearNative, -1);
    defineNativeInTable(&distMod->globals, "fsdp", torchDistributedFsdpNative, -1);
    defineNativeInTable(&distMod->globals, "FSDP", torchDistributedFsdpNative, -1);
    defineNativeInTable(&distMod->globals, "PipelineParallel", torchDistributedPipelineParallelNative, -1);
    tableSet(&torchMod->globals, copyString("distributed", 11), OBJ_VAL(distMod));

    // Submodules: tp, fsdp, pp
    ObjModule* tpMod = getOrCreateModule("torch.distributed.tp");
    defineNativeInTable(&tpMod->globals, "ColumnParallelLinear", nnColumnParallelLinearNative, -1);
    defineNativeInTable(&tpMod->globals, "RowParallelLinear", nnRowParallelLinearNative, -1);
    tableSet(&distMod->globals, copyString("tp", 2), OBJ_VAL(tpMod));

    ObjModule* fsdpMod = getOrCreateModule("torch.distributed.fsdp");
    defineNativeInTable(&fsdpMod->globals, "FSDP", torchDistributedFsdpNative, -1);
    tableSet(&distMod->globals, copyString("fsdp", 4), OBJ_VAL(fsdpMod));

    ObjModule* ppMod = getOrCreateModule("torch.distributed.pp");
    defineNativeInTable(&ppMod->globals, "PipelineParallel", torchDistributedPipelineParallelNative, -1);
    tableSet(&distMod->globals, copyString("pp", 2), OBJ_VAL(ppMod));

    ObjModule* topDistMod = getOrCreateModule("distributed");
    tableAddAll(&distMod->globals, &topDistMod->globals);

    // Also in torch.nn and nn
    ObjModule* torchNn = getOrCreateModule("torch.nn");
    defineNativeInTable(&torchNn->globals, "ColumnParallelLinear", nnColumnParallelLinearNative, -1);
    defineNativeInTable(&torchNn->globals, "RowParallelLinear", nnRowParallelLinearNative, -1);
    defineNativeInTable(&torchNn->globals, "FSDP", torchDistributedFsdpNative, -1);

    ObjModule* stdNn = getOrCreateModule("nn");
    defineNativeInTable(&stdNn->globals, "ColumnParallelLinear", nnColumnParallelLinearNative, -1);
    defineNativeInTable(&stdNn->globals, "RowParallelLinear", nnRowParallelLinearNative, -1);
    defineNativeInTable(&stdNn->globals, "FSDP", torchDistributedFsdpNative, -1);
}
