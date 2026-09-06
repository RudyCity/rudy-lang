#include "rudy/torch_ops.h"
#include "rudy/nn.h"
#include "rudy/builtin.h"
#include "rudy/simd_vector.h"
#include "rudy/memory.h"
#include "rudy/vm.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

Value torchSplitNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_TENSOR(args[0]) || !IS_INT(args[1])) {
        runtimeError("torch.split(tensor, split_size, [dim=0]) requires a tensor and split_size.");
        return NONE_VAL;
    }
    ObjTensor* t = AS_TENSOR(args[0]);
    int64_t splitSize = AS_INT(args[1]);
    if (splitSize <= 0) {
        runtimeError("torch.split() split_size must be positive.");
        return NONE_VAL;
    }

    ObjList* res = newList();
    push(OBJ_VAL(res));

    if (t->ndim == 1) {
        int64_t offset = 0;
        while (offset < t->totalElements) {
            int64_t curSize = t->totalElements - offset;
            if (curSize > splitSize) curSize = splitSize;
            int64_t shape[1] = { curSize };
            ObjTensor* chunk = newTensor(1, shape);
            push(OBJ_VAL(chunk));
            memcpy(chunk->data, t->data + offset, sizeof(double) * (size_t)curSize);
            listAppend(res, OBJ_VAL(chunk));
            pop();
            offset += curSize;
        }
        pop();
        return OBJ_VAL(res);
    }

    runtimeError("torch.split() currently supports 1D tensors.");
    pop();
    return NONE_VAL;
}

Value torchChunkNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_TENSOR(args[0]) || !IS_INT(args[1])) {
        runtimeError("torch.chunk(tensor, chunks, [dim=0]) requires a tensor and chunk count.");
        return NONE_VAL;
    }
    ObjTensor* t = AS_TENSOR(args[0]);
    int64_t chunks = AS_INT(args[1]);
    if (chunks <= 0) {
        runtimeError("torch.chunk() chunks must be positive.");
        return NONE_VAL;
    }
    int64_t splitSize = (t->totalElements + chunks - 1) / chunks;
    Value splitArgs[2] = { args[0], INT_VAL(splitSize) };
    return torchSplitNative(2, splitArgs);
}

Value torchVarNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.var(input, [unbiased=True]) requires a tensor.");
        return NONE_VAL;
    }
    ObjTensor* t = AS_TENSOR(args[0]);
    bool unbiased = (argCount >= 2 && IS_BOOL(args[1])) ? AS_BOOL(args[1]) : true;
    double v = simdVectorVariance(t->data, (size_t)t->totalElements, unbiased);
    return FLOAT_VAL(v);
}

Value torchStdNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.std(input, [unbiased=True]) requires a tensor.");
        return NONE_VAL;
    }
    ObjTensor* t = AS_TENSOR(args[0]);
    bool unbiased = (argCount >= 2 && IS_BOOL(args[1])) ? AS_BOOL(args[1]) : true;
    double s = simdVectorStd(t->data, (size_t)t->totalElements, unbiased);
    return FLOAT_VAL(s);
}

Value torchCumsumNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.cumsum(input, [dim=0]) requires a tensor.");
        return NONE_VAL;
    }
    ObjTensor* t = AS_TENSOR(args[0]);
    ObjTensor* res = newTensor(t->ndim, t->shape);
    push(OBJ_VAL(res));
    simdVectorCumsum(t->data, res->data, (size_t)t->totalElements);
    pop();
    return OBJ_VAL(res);
}

void registerTorchOpsModule(ObjModule* torchMod) {
    defineNativeInTable(&torchMod->globals, "split", torchSplitNative, -1);
    defineNativeInTable(&torchMod->globals, "chunk", torchChunkNative, -1);
    defineNativeInTable(&torchMod->globals, "var", torchVarNative, -1);
    defineNativeInTable(&torchMod->globals, "std", torchStdNative, -1);
    defineNativeInTable(&torchMod->globals, "cumsum", torchCumsumNative, -1);

    ObjModule* nnMod = getOrCreateModule("torch.nn");
    defineNativeInTable(&nnMod->globals, "SiLU", nnSiLUNative, -1);
    defineNativeInTable(&nnMod->globals, "Identity", nnIdentityNative, -1);
    defineNativeInTable(&nnMod->globals, "BCEWithLogitsLoss", nnBCEWithLogitsLossNative, -1);

    ObjModule* functionalMod = getOrCreateModule("torch.nn.functional");
    defineNativeInTable(&functionalMod->globals, "silu", nnSiLUNative, 1);
    defineNativeInTable(&functionalMod->globals, "bce_with_logits_loss", nnBCEWithLogitsLossNative, 2);
}
