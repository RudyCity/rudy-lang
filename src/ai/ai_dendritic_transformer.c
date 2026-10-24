#include "rudy/ai/ai_dendritic_transformer.h"
#include "rudy/ai/ai_dendritic_arch.h"
#include "rudy/ai/ai_model_format.h"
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
// 1. nn.DendriticFFN Constructor
// ============================================================================

Value nnDendriticFFNNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_NUMBER(args[0]) || !IS_NUMBER(args[1])) {
        runtimeError("nn.DendriticFFN(d_model, d_ffn, [num_dendrites=8], [activation='silu']) requires d_model and d_ffn.");
        return NONE_VAL;
    }
    int64_t d_model = (int64_t)AS_NUMBER(args[0]);
    int64_t d_ffn = (int64_t)AS_NUMBER(args[1]);
    int64_t num_dendrites = 8;
    const char* act = "silu";

    if (argCount >= 3 && IS_NUMBER(args[2])) {
        num_dendrites = (int64_t)AS_NUMBER(args[2]);
    }
    if (argCount >= 4 && IS_STRING(args[3])) {
        act = AS_CSTRING(args[3]);
    }
    if (num_dendrites < 1) num_dendrites = 1;

    // 1. Construct internal DendriticLinear layer (d_model -> d_ffn)
    Value dlArgs[4];
    dlArgs[0] = NUMBER_VAL((double)d_model);
    dlArgs[1] = NUMBER_VAL((double)d_ffn);
    dlArgs[2] = NUMBER_VAL((double)num_dendrites);
    dlArgs[3] = OBJ_VAL(copyString(act, (int)strlen(act)));
    push(dlArgs[3]);

    Value dlVal = nnDendriticLinearNative(4, dlArgs);
    pop(); // dlArgs[3]
    if (!IS_DICT(dlVal)) return NONE_VAL;
    push(dlVal);
    ObjDict* dlDict = AS_DICT(dlVal);

    // 2. Down-projection matrix W_down [d_ffn, d_model] and bias b_down [1, d_model]
    int64_t shapeDown[2] = { d_ffn, d_model };
    int64_t shapeBias[2] = { 1, d_model };
    ObjTensor* wDown = tensorRandn(2, shapeDown);
    push(OBJ_VAL(wDown));
    wDown->requiresGrad = true;
    double scale = sqrt(2.0 / (double)(d_ffn > 0 ? d_ffn : 1));
    for (int64_t i = 0; i < wDown->totalElements; i++) wDown->data[i] *= scale;

    ObjTensor* bDown = tensorZeros(2, shapeBias);
    push(OBJ_VAL(bDown));
    bDown->requiresGrad = true;

    // 3. Aggregate parameters
    ObjList* params = newList();
    push(OBJ_VAL(params));

    Value dlParamsVal;
    if (dictGetByCString(dlDict, "parameters", &dlParamsVal) && IS_LIST(dlParamsVal)) {
        ObjList* dlParams = AS_LIST(dlParamsVal);
        for (int i = 0; i < dlParams->items.count; i++) {
            listAppend(params, dlParams->items.values[i]);
        }
    }
    listAppend(params, OBJ_VAL(wDown));
    listAppend(params, OBJ_VAL(bDown));

    // 4. Construct container dictionary
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "type", OBJ_VAL(copyString("DendriticFFN", 12)));
    dictSetByCString(d, "d_model", INT_VAL(d_model));
    dictSetByCString(d, "d_ffn", INT_VAL(d_ffn));
    dictSetByCString(d, "num_dendrites", INT_VAL(num_dendrites));
    dictSetByCString(d, "dendritic_layer", dlVal);
    dictSetByCString(d, "w_down", OBJ_VAL(wDown));
    dictSetByCString(d, "b_down", OBJ_VAL(bDown));
    dictSetByCString(d, "parameters", OBJ_VAL(params));

    pop(); // d
    pop(); // params
    pop(); // bDown
    pop(); // wDown
    pop(); // dlVal

    return OBJ_VAL(d);
}

// ============================================================================
// 2. nn.DendriticTransformerBlock Constructor
// ============================================================================

Value nnDendriticTransformerBlockNative(int argCount, Value* args) {
    if (argCount < 3 || !IS_NUMBER(args[0]) || !IS_NUMBER(args[1]) || !IS_NUMBER(args[2])) {
        runtimeError("nn.DendriticTransformerBlock(d_model, n_heads, d_ffn, [num_dendrites=8]) requires dimensions.");
        return NONE_VAL;
    }
    int64_t d_model = (int64_t)AS_NUMBER(args[0]);
    int64_t n_heads = (int64_t)AS_NUMBER(args[1]);
    int64_t d_ffn = (int64_t)AS_NUMBER(args[2]);
    int64_t num_dendrites = 8;
    if (argCount >= 4 && IS_NUMBER(args[3])) {
        num_dendrites = (int64_t)AS_NUMBER(args[3]);
    }

    ObjList* params = newList();
    push(OBJ_VAL(params));

    // 1. Multihead Attention module
    Value attnArgs[2] = { NUMBER_VAL((double)d_model), NUMBER_VAL((double)n_heads) };
    Value attnVal = nnMultiheadAttentionNative(2, attnArgs);
    if (!IS_DICT(attnVal)) { pop(); return NONE_VAL; }
    push(attnVal);

    // 2. Pre-Attention RMSNorm & Pre-FFN RMSNorm
    Value normArgs[1] = { NUMBER_VAL((double)d_model) };
    Value norm1Val = nnRMSNormNative(1, normArgs);
    if (!IS_DICT(norm1Val)) { pop(); pop(); return NONE_VAL; }
    push(norm1Val);

    Value norm2Val = nnRMSNormNative(1, normArgs);
    if (!IS_DICT(norm2Val)) { pop(); pop(); pop(); return NONE_VAL; }
    push(norm2Val);

    // 3. Dendritic FFN
    Value ffnArgs[3] = { NUMBER_VAL((double)d_model), NUMBER_VAL((double)d_ffn), NUMBER_VAL((double)num_dendrites) };
    Value ffnVal = nnDendriticFFNNative(3, ffnArgs);
    if (!IS_DICT(ffnVal)) { pop(); pop(); pop(); pop(); return NONE_VAL; }
    push(ffnVal);

    // Helper to collect parameters
    ObjDict* subDicts[4] = { AS_DICT(attnVal), AS_DICT(norm1Val), AS_DICT(norm2Val), AS_DICT(ffnVal) };
    for (int k = 0; k < 4; k++) {
        Value pVal;
        if (dictGetByCString(subDicts[k], "parameters", &pVal) && IS_LIST(pVal)) {
            ObjList* subList = AS_LIST(pVal);
            for (int i = 0; i < subList->items.count; i++) {
                listAppend(params, subList->items.values[i]);
            }
        }
    }

    // 4. Container dictionary
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "type", OBJ_VAL(copyString("DendriticTransformerBlock", 25)));
    dictSetByCString(d, "d_model", INT_VAL(d_model));
    dictSetByCString(d, "n_heads", INT_VAL(n_heads));
    dictSetByCString(d, "d_ffn", INT_VAL(d_ffn));
    dictSetByCString(d, "num_dendrites", INT_VAL(num_dendrites));
    dictSetByCString(d, "attn", attnVal);
    dictSetByCString(d, "norm1", norm1Val);
    dictSetByCString(d, "norm2", norm2Val);
    dictSetByCString(d, "ffn", ffnVal);
    dictSetByCString(d, "parameters", OBJ_VAL(params));

    pop(); // d
    pop(); // ffnVal
    pop(); // norm2Val
    pop(); // norm1Val
    pop(); // attnVal
    pop(); // params

    return OBJ_VAL(d);
}

// ============================================================================
// 3. nn.DendriticBridge Constructor (Biological Residual Bridging Adapter)
// ============================================================================

Value nnDendriticBridgeNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_NUMBER(args[0])) {
        runtimeError("nn.DendriticBridge(dim, [num_dendrites=4], [alpha=0.1]) requires dim.");
        return NONE_VAL;
    }
    int64_t dim = (int64_t)AS_NUMBER(args[0]);
    int64_t num_dendrites = 4;
    double alpha = 0.1;

    if (argCount >= 2 && IS_NUMBER(args[1])) {
        num_dendrites = (int64_t)AS_NUMBER(args[1]);
    }
    if (argCount >= 3 && IS_NUMBER(args[2])) {
        alpha = AS_NUMBER(args[2]);
    }
    if (num_dendrites < 1) num_dendrites = 1;

    // Internal DendriticLinear module (dim -> dim)
    Value dlArgs[4];
    dlArgs[0] = NUMBER_VAL((double)dim);
    dlArgs[1] = NUMBER_VAL((double)dim);
    dlArgs[2] = NUMBER_VAL((double)num_dendrites);
    dlArgs[3] = OBJ_VAL(copyString("silu", 4));
    push(dlArgs[3]);

    Value dlVal = nnDendriticLinearNative(4, dlArgs);
    pop(); // dlArgs[3]
    if (!IS_DICT(dlVal)) return NONE_VAL;
    push(dlVal);
    ObjDict* dlDict = AS_DICT(dlVal);

    // Aggregate parameters
    ObjList* params = newList();
    push(OBJ_VAL(params));
    Value dlParamsVal;
    if (dictGetByCString(dlDict, "parameters", &dlParamsVal) && IS_LIST(dlParamsVal)) {
        ObjList* dlParams = AS_LIST(dlParamsVal);
        for (int i = 0; i < dlParams->items.count; i++) {
            listAppend(params, dlParams->items.values[i]);
        }
    }

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "type", OBJ_VAL(copyString("DendriticBridge", 15)));
    dictSetByCString(d, "dim", INT_VAL(dim));
    dictSetByCString(d, "num_dendrites", INT_VAL(num_dendrites));
    dictSetByCString(d, "alpha", FLOAT_VAL(alpha));
    dictSetByCString(d, "dendritic_layer", dlVal);
    dictSetByCString(d, "parameters", OBJ_VAL(params));

    pop(); // d
    pop(); // params
    pop(); // dlVal
    return OBJ_VAL(d);
}

// ============================================================================
// 4. Forward Evaluation Dispatch Hook
// ============================================================================

bool nnForwardDendriticTransformer(const char* typeName, ObjDict* dict, int argCount, Value* args, Value* outResult) {
    if (dict == NULL || argCount < 1 || !IS_TENSOR(args[0])) return false;
    ObjTensor* x = AS_TENSOR(args[0]);

    if (strcmp(typeName, "DendriticFFN") == 0) {
        Value dlVal, wdVal, bdVal;
        if (!dictGetByCString(dict, "dendritic_layer", &dlVal) || !IS_DICT(dlVal) ||
            !dictGetByCString(dict, "w_down", &wdVal) || !IS_TENSOR(wdVal) ||
            !dictGetByCString(dict, "b_down", &bdVal) || !IS_TENSOR(bdVal)) {
            return false;
        }
        ObjDict* dlDict = AS_DICT(dlVal);
        ObjTensor* wDown = AS_TENSOR(wdVal);
        ObjTensor* bDown = AS_TENSOR(bdVal);

        // 1. Forward through DendriticLinear
        Value dlOutVal = nnForwardDict(dlDict, argCount, args);
        if (!IS_TENSOR(dlOutVal)) return false;
        ObjTensor* h = AS_TENSOR(dlOutVal);
        push(OBJ_VAL(h));

        // 2. Linear down-projection: Y = H * W_down + b_down
        ObjTensor* y = autogradMatMul(h, wDown);
        pop(); // h
        if (!y) return false;
        push(OBJ_VAL(y));

        ObjTensor* out = autogradAdd(y, bDown);
        pop(); // y
        if (!out) return false;

        *outResult = OBJ_VAL(out);
        return true;
    }

    if (strcmp(typeName, "DendriticTransformerBlock") == 0) {
        Value attnVal, norm1Val, norm2Val, ffnVal;
        if (!dictGetByCString(dict, "attn", &attnVal) || !IS_DICT(attnVal) ||
            !dictGetByCString(dict, "norm1", &norm1Val) || !IS_DICT(norm1Val) ||
            !dictGetByCString(dict, "norm2", &norm2Val) || !IS_DICT(norm2Val) ||
            !dictGetByCString(dict, "ffn", &ffnVal) || !IS_DICT(ffnVal)) {
            return false;
        }
        ObjDict* attnDict = AS_DICT(attnVal);
        ObjDict* norm1Dict = AS_DICT(norm1Val);
        ObjDict* norm2Dict = AS_DICT(norm2Val);
        ObjDict* ffnDict = AS_DICT(ffnVal);

        // 1. Pre-attention norm: x_norm1 = norm1(x)
        Value xVal = OBJ_VAL(x);
        Value xNorm1Val = nnForwardDict(norm1Dict, 1, &xVal);
        if (!IS_TENSOR(xNorm1Val)) return false;
        push(xNorm1Val);

        // 2. Multi-head self-attention: attn_out = attn(x_norm1)
        Value attnOutVal = nnForwardDict(attnDict, 1, &xNorm1Val);
        pop(); // xNorm1Val
        if (!IS_TENSOR(attnOutVal)) return false;
        push(attnOutVal);

        // 3. Residual connection 1: x1 = x + attn_out
        ObjTensor* x1 = autogradAdd(x, AS_TENSOR(attnOutVal));
        pop(); // attnOutVal
        if (!x1) return false;
        push(OBJ_VAL(x1));

        // 4. Pre-FFN norm: x_norm2 = norm2(x1)
        Value x1Val = OBJ_VAL(x1);
        Value xNorm2Val = nnForwardDict(norm2Dict, 1, &x1Val);
        if (!IS_TENSOR(xNorm2Val)) { pop(); return false; }
        push(xNorm2Val);

        // 5. Dendritic FFN: ffn_out = ffn(x_norm2)
        Value ffnOutVal = nnForwardDict(ffnDict, 1, &xNorm2Val);
        pop(); // xNorm2Val
        if (!IS_TENSOR(ffnOutVal)) { pop(); return false; }
        push(ffnOutVal);

        // 6. Residual connection 2: y = x1 + ffn_out
        ObjTensor* y = autogradAdd(x1, AS_TENSOR(ffnOutVal));
        pop(); // ffnOutVal
        pop(); // x1
        if (!y) return false;

        *outResult = OBJ_VAL(y);
        return true;
    }

    if (strcmp(typeName, "DendriticBridge") == 0) {
        Value dlVal, alphaVal;
        if (!dictGetByCString(dict, "dendritic_layer", &dlVal) || !IS_DICT(dlVal)) {
            return false;
        }
        double alpha = 0.1;
        if (dictGetByCString(dict, "alpha", &alphaVal) && IS_NUMBER(alphaVal)) {
            alpha = AS_NUMBER(alphaVal);
        }

        // 1. Forward through dendritic spine layer: h_bridge = DendriticLinear(x)
        Value xVal = OBJ_VAL(x);
        Value hVal = nnForwardDict(AS_DICT(dlVal), 1, &xVal);
        if (!IS_TENSOR(hVal)) return false;
        push(hVal);

        // 2. Scale by alpha: h_scaled = alpha * h_bridge
        ObjTensor* hScaled = autogradScalarMul(AS_TENSOR(hVal), alpha);
        pop(); // hVal
        if (!hScaled) return false;
        push(OBJ_VAL(hScaled));

        // 3. Biological residual bridge: y = x + h_scaled
        ObjTensor* y = autogradAdd(x, hScaled);
        pop(); // hScaled
        if (!y) return false;

        *outResult = OBJ_VAL(y);
        return true;
    }

    return false;
}

// ============================================================================
// 5. Automatic Dendritic Bridge Injection Engine
// ============================================================================

Value injectDendriticBridgesIntoModel(Value modelVal, int branches, double alpha) {
    if (branches <= 0) branches = 8;
    if (alpha <= 0.0) alpha = 0.10;

    if (IS_DICT(modelVal)) {
        ObjDict* d = AS_DICT(modelVal);
        int64_t dim = 2048;
        Value dimVal;
        if (dictGetByCString(d, "dim", &dimVal) && IS_INT(dimVal)) dim = dimVal.as.integer;
        else if (dictGetByCString(d, "hidden_size", &dimVal) && IS_INT(dimVal)) dim = dimVal.as.integer;

        int numLayers = 8;
        Value layersVal;
        if (dictGetByCString(d, "num_layers", &layersVal) && IS_INT(layersVal)) {
            numLayers = (int)layersVal.as.integer;
        } else if (dictGetByCString(d, "layers", &layersVal) && IS_LIST(layersVal)) {
            numLayers = (int)AS_LIST(layersVal)->items.count;
        }

        ObjList* bridgeList = newList();
        push(OBJ_VAL(bridgeList));

        int numBridges = (numLayers > 2) ? (numLayers / 2) : 1;
        for (int i = 0; i < numBridges; i++) {
            Value bArgs[3] = { INT_VAL(dim), INT_VAL(branches), FLOAT_VAL(alpha) };
            Value bridgeVal = nnDendriticBridgeNative(3, bArgs);
            listAppend(bridgeList, bridgeVal);
        }

        dictSetByCString(d, "dendritic_bridges", OBJ_VAL(bridgeList));
        dictSetByCString(d, "has_dendritic_bridges", BOOL_VAL(true));
        dictSetByCString(d, "num_dendritic_bridges", INT_VAL(numBridges));
        dictSetByCString(d, "bridge_branches", INT_VAL(branches));
        dictSetByCString(d, "bridge_alpha", FLOAT_VAL(alpha));

        pop(); // bridgeList
        return modelVal;
    }

    return NONE_VAL;
}

bool rmdlInjectDendriticBridgesFile(const char* inPath, const char* outPath, int branches, double alpha) {
    if (!inPath || !outPath) return false;
    if (branches <= 0) branches = 8;
    if (alpha <= 0.0) alpha = 0.10;

    FILE* src = fopen(inPath, "rb");
    if (!src) {
        fprintf(stderr, "[!] Error: Cannot open source RMDL file '%s'\n", inPath);
        return false;
    }

    RmdlHeader header;
    if (fread(&header, sizeof(RmdlHeader), 1, src) != 1) { fclose(src); return false; }
    if (memcmp(header.magic, "RMDL", 4) != 0) { fclose(src); return false; }    if (header.version > RMDL_VERSION) { fprintf(stderr, "[Dendritic] Error: '%s' is RMDL v%u; this build supports v%d (refusing future version)\n", inPath, header.version, RMDL_VERSION); fclose(src); return false; }

    char* oldMeta = (char*)malloc(header.metadataLen + 1);
    size_t metaGot = fread(oldMeta, 1, header.metadataLen, src);
    oldMeta[metaGot] = '\0';

    long currentPos = ftell(src);
    fseek(src, 0, SEEK_END);
    long totalSz = ftell(src);
    long restSz = totalSz - currentPos;
    fseek(src, currentPos, SEEK_SET);

    uint8_t* restBuf = (uint8_t*)malloc(restSz);
    restSz = (long)fread(restBuf, 1, (size_t)restSz, src);
    fclose(src);

    char appendStr[256];
    snprintf(appendStr, sizeof(appendStr), ";dendritic=true;num_dendrites=%d;dendritic_act=silu;dendritic_alpha=%.4f", branches, alpha);
    
    if (strstr(oldMeta, "dendritic=true")) {
        FILE* dst = fopen(outPath, "wb");
        fwrite(&header, sizeof(RmdlHeader), 1, dst);
        fwrite(oldMeta, 1, metaGot, dst);
        fwrite(restBuf, 1, restSz, dst);
        fclose(dst);
        free(oldMeta); free(restBuf);
        return true;
    }

    uint32_t newMetaLen = (uint32_t)metaGot + (uint32_t)strlen(appendStr);
    char* newMeta = (char*)malloc(newMetaLen + 1);
    strcpy(newMeta, oldMeta);
    strcat(newMeta, appendStr);

    header.metadataLen = newMetaLen;

    FILE* dst = fopen(outPath, "wb");
    if (!dst) {
        free(oldMeta); free(newMeta); free(restBuf);
        fprintf(stderr, "[!] Error: Cannot open target RMDL file '%s'\n", outPath);
        return false;
    }

    fwrite(&header, sizeof(RmdlHeader), 1, dst);
    fwrite(newMeta, 1, newMetaLen, dst);
    fwrite(restBuf, 1, restSz, dst);
    fclose(dst);

    free(oldMeta);
    free(newMeta);
    free(restBuf);

    printf("[Dendritic Bridge] Successfully injected biological bridge metadata (%d branches, alpha=%.2f) -> '%s'\n",
           branches, alpha, outPath);
    return true;
}

static Value nativeInjectDendriticBridges(int argCount, Value* args) {
    if (argCount < 1) {
        runtimeError("Expected at least 1 argument (model) for inject_dendritic_bridges");
        return NONE_VAL;
    }
    Value modelVal = args[0];
    int branches = (argCount >= 2 && IS_INT(args[1])) ? (int)args[1].as.integer : 8;
    double alpha = (argCount >= 3 && IS_NUMBER(args[2])) ? AS_NUMBER(args[2]) : 0.10;

    if (IS_STRING(modelVal)) {
        const char* inPath = AS_CSTRING(modelVal);
        const char* outPath = inPath;
        char buf[512];
        if (argCount >= 4 && IS_STRING(args[3])) {
            outPath = AS_CSTRING(args[3]);
        } else {
            snprintf(buf, sizeof(buf), "%s_dendritic.rmdl", inPath);
            outPath = buf;
        }
        bool ok = rmdlInjectDendriticBridgesFile(inPath, outPath, branches, alpha);
        return ok ? OBJ_VAL(copyString(outPath, (int)strlen(outPath))) : NONE_VAL;
    }

    return injectDendriticBridgesIntoModel(modelVal, branches, alpha);
}

// ============================================================================
// 6. Module Registration Hook
// ============================================================================

void registerDendriticTransformerModule(ObjModule* torchMod, ObjModule* nnMod) {
    if (nnMod) {
        defineNativeInTable(&nnMod->globals, "DendriticFFN", nnDendriticFFNNative, -1);
        defineNativeInTable(&nnMod->globals, "DendriticTransformerBlock", nnDendriticTransformerBlockNative, -1);
        defineNativeInTable(&nnMod->globals, "DendriticBridge", nnDendriticBridgeNative, -1);
    }
    if (torchMod) {
        defineNativeInTable(&torchMod->globals, "inject_dendritic_bridges", nativeInjectDendriticBridges, -1);
    }
}


