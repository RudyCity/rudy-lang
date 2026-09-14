#include "rudy/ai/ai_dendritic_lora.h"
#include "rudy/ai/ai_dendritic_arch.h"
#include "rudy/ai/nn.h"
#include "rudy/ai/autograd.h"
#include "rudy/ai/torch_ops.h"
#include "rudy/core/memory.h"
#include "rudy/runtime/vm.h"
#include "rudy/stdlib/builtin.h"
#include <math.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>

// ============================================================================
// 1. nn.DendriticLoRA Constructor
// ============================================================================

Value nnDendriticLoRANative(int argCount, Value* args) {
    if (argCount < 2 || !IS_NUMBER(args[0]) || !IS_NUMBER(args[1])) {
        runtimeError("nn.DendriticLoRA(in_features, out_features, [rank=4], [num_dendrites=2], [alpha=1.0], [bias=False]) requires in_features and out_features.");
        return NONE_VAL;
    }
    int64_t in_features = (int64_t)AS_NUMBER(args[0]);
    int64_t out_features = (int64_t)AS_NUMBER(args[1]);
    int64_t rank = 4;
    int64_t num_dendrites = 2;
    double alpha = 1.0;
    bool use_bias = false;

    if (argCount >= 3 && IS_NUMBER(args[2])) rank = (int64_t)AS_NUMBER(args[2]);
    if (argCount >= 4 && IS_NUMBER(args[3])) num_dendrites = (int64_t)AS_NUMBER(args[3]);
    if (argCount >= 5 && IS_NUMBER(args[4])) alpha = AS_NUMBER(args[4]);
    if (argCount >= 6 && IS_BOOL(args[5])) use_bias = AS_BOOL(args[5]);

    if (rank < 1) rank = 1;
    if (num_dendrites < 1) num_dendrites = 1;

    // 1. Base Weight W_base [in_features, out_features] (frozen base model)
    int64_t baseShape[2] = { in_features, out_features };
    ObjTensor* wBase = tensorRandn(2, baseShape);
    push(OBJ_VAL(wBase));
    wBase->requiresGrad = false;
    double baseScale = sqrt(2.0 / (double)(in_features > 0 ? in_features : 1));
    for (int64_t i = 0; i < wBase->totalElements; i++) wBase->data[i] *= baseScale;

    // 2. Non-Linear Dendritic Adapter Down-Projection (in_features -> rank)
    Value dlArgs[4];
    dlArgs[0] = NUMBER_VAL((double)in_features);
    dlArgs[1] = NUMBER_VAL((double)rank);
    dlArgs[2] = NUMBER_VAL((double)num_dendrites);
    dlArgs[3] = OBJ_VAL(copyString("silu", 4));
    push(dlArgs[3]);

    Value dlVal = nnDendriticLinearNative(4, dlArgs);
    pop(); // dlArgs[3]
    if (!IS_DICT(dlVal)) { pop(); return NONE_VAL; }
    push(dlVal);
    ObjDict* dlDict = AS_DICT(dlVal);

    // 3. Adapter Up-Projection W_up [rank, out_features] (initialized to zero)
    int64_t upShape[2] = { rank, out_features };
    ObjTensor* wUp = tensorZeros(2, upShape);
    push(OBJ_VAL(wUp));
    wUp->requiresGrad = true;

    // 4. Optional Bias [1, out_features]
    ObjTensor* biasTensor = NULL;
    if (use_bias) {
        int64_t biasShape[2] = { 1, out_features };
        biasTensor = tensorZeros(2, biasShape);
        push(OBJ_VAL(biasTensor));
        biasTensor->requiresGrad = true;
    }

    // 5. Parameter list (trainable adapter parameters only)
    ObjList* params = newList();
    push(OBJ_VAL(params));

    Value dlParamsVal;
    if (dictGetByCString(dlDict, "parameters", &dlParamsVal) && IS_LIST(dlParamsVal)) {
        ObjList* dlParams = AS_LIST(dlParamsVal);
        for (int i = 0; i < dlParams->items.count; i++) {
            listAppend(params, dlParams->items.values[i]);
        }
    }
    listAppend(params, OBJ_VAL(wUp));
    if (biasTensor) listAppend(params, OBJ_VAL(biasTensor));

    double scaleFactor = (rank > 0) ? (alpha / (double)rank) : 1.0;

    // 6. Container dictionary
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "type", OBJ_VAL(copyString("DendriticLoRA", 13)));
    dictSetByCString(d, "in_features", INT_VAL(in_features));
    dictSetByCString(d, "out_features", INT_VAL(out_features));
    dictSetByCString(d, "rank", INT_VAL(rank));
    dictSetByCString(d, "num_dendrites", INT_VAL(num_dendrites));
    dictSetByCString(d, "alpha", NUMBER_VAL(alpha));
    dictSetByCString(d, "scale", NUMBER_VAL(scaleFactor));
    dictSetByCString(d, "merged", BOOL_VAL(false));
    dictSetByCString(d, "w_base", OBJ_VAL(wBase));
    dictSetByCString(d, "dendritic_down", dlVal);
    dictSetByCString(d, "w_up", OBJ_VAL(wUp));
    if (biasTensor) dictSetByCString(d, "bias", OBJ_VAL(biasTensor));
    dictSetByCString(d, "parameters", OBJ_VAL(params));

    pop(); // d
    pop(); // params
    if (biasTensor) pop(); // biasTensor
    pop(); // wUp
    pop(); // dlVal
    pop(); // wBase

    return OBJ_VAL(d);
}

// ============================================================================
// 2. Forward Evaluation Dispatch Hook
// ============================================================================

bool nnForwardDendriticLoRA(const char* typeName, ObjDict* dict, int argCount, Value* args, Value* outResult) {
    if (dict == NULL || argCount < 1 || !IS_TENSOR(args[0])) return false;
    if (strcmp(typeName, "DendriticLoRA") != 0) return false;

    ObjTensor* x = AS_TENSOR(args[0]);

    Value wbVal, dlVal, wuVal, scVal, mgVal;
    if (!dictGetByCString(dict, "w_base", &wbVal) || !IS_TENSOR(wbVal) ||
        !dictGetByCString(dict, "dendritic_down", &dlVal) || !IS_DICT(dlVal) ||
        !dictGetByCString(dict, "w_up", &wuVal) || !IS_TENSOR(wuVal) ||
        !dictGetByCString(dict, "scale", &scVal) || !IS_NUMBER(scVal)) {
        return false;
    }

    ObjTensor* wBase = AS_TENSOR(wbVal);
    ObjDict* dlDict = AS_DICT(dlVal);
    ObjTensor* wUp = AS_TENSOR(wuVal);
    double scale = AS_NUMBER(scVal);

    bool isMerged = (dictGetByCString(dict, "merged", &mgVal) && IS_BOOL(mgVal)) ? AS_BOOL(mgVal) : false;

    Value bVal;
    ObjTensor* bias = (dictGetByCString(dict, "bias", &bVal) && IS_TENSOR(bVal)) ? AS_TENSOR(bVal) : NULL;

    // If already merged into base weight: Y = X * W_base (+ bias)
    if (isMerged) {
        ObjTensor* y = autogradMatMul(x, wBase);
        if (!y) return false;
        if (bias) {
            push(OBJ_VAL(y));
            ObjTensor* yb = autogradAdd(y, bias);
            pop();
            *outResult = OBJ_VAL(yb);
            return true;
        }
        *outResult = OBJ_VAL(y);
        return true;
    }

    // 1. Base path: Y_base = X * W_base
    ObjTensor* yBase = autogradMatMul(x, wBase);
    if (!yBase) return false;
    push(OBJ_VAL(yBase));

    // 2. Dendritic adapter path: H_down = DendriticLinear(X)
    Value dlOutVal = nnForwardDict(dlDict, 1, args);
    if (!IS_TENSOR(dlOutVal)) { pop(); return false; }
    ObjTensor* hDown = AS_TENSOR(dlOutVal);
    push(OBJ_VAL(hDown));

    // 3. Up-projection: Y_up = H_down * W_up
    ObjTensor* yUp = autogradMatMul(hDown, wUp);
    pop(); // hDown
    if (!yUp) { pop(); return false; }
    push(OBJ_VAL(yUp));

    // 4. Modulate with scale alpha/rank: Y_adapt = Y_up * scale
    int64_t scaleShape[2] = { 1, 1 };
    ObjTensor* scaleTensor = newTensor(2, scaleShape);
    scaleTensor->data[0] = scale;
    push(OBJ_VAL(scaleTensor));

    ObjTensor* yAdapt = autogradMul(yUp, scaleTensor);
    pop(); // scaleTensor
    pop(); // yUp
    if (!yAdapt) { pop(); return false; }
    push(OBJ_VAL(yAdapt));

    // 5. Combine base + adapter: Y = Y_base + Y_adapt
    ObjTensor* yTotal = autogradAdd(yBase, yAdapt);
    pop(); // yAdapt
    pop(); // yBase
    if (!yTotal) return false;

    // 6. Optional bias
    if (bias) {
        push(OBJ_VAL(yTotal));
        ObjTensor* yBiased = autogradAdd(yTotal, bias);
        pop();
        *outResult = OBJ_VAL(yBiased);
        return true;
    }

    *outResult = OBJ_VAL(yTotal);
    return true;
}

// ============================================================================
// 3. Module Registration Hook
// ============================================================================

void registerDendriticLoRAModule(ObjModule* torchMod, ObjModule* nnMod) {
    (void)torchMod;
    defineNativeInTable(&nnMod->globals, "DendriticLoRA", nnDendriticLoRANative, -1);
}
