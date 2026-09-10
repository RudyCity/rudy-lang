#include "rudy/ai/nn_extra.h"
#include "rudy/ai/autograd.h"
#include "rudy/ai/cuda_autograd.h"
#include "rudy/core/memory.h"
#include "rudy/runtime/simd_vector.h"
#include "rudy/ai/ai_quant_stream.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define keyStr copyCString

// ============================================================================
// 1. Transformer & Vision Neural Network Layer Constructors
// ============================================================================

Value nnEmbeddingNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_NUMBER(args[0]) || !IS_NUMBER(args[1])) {
        runtimeError("nn.Embedding(num_embeddings, embedding_dim) requires 2 arguments.");
        return NONE_VAL;
    }
    int64_t num_embeddings = (int64_t)AS_NUMBER(args[0]);
    int64_t embedding_dim = (int64_t)AS_NUMBER(args[1]);

    int64_t shape[] = {num_embeddings, embedding_dim};
    ObjTensor* weight = tensorRandn(2, shape);
    push(OBJ_VAL(weight));
    double scale = 1.0 / sqrt((double)embedding_dim);
    for (int64_t i = 0; i < weight->totalElements; i++) weight->data[i] *= scale;
    weight->requiresGrad = true;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(keyStr("type")), OBJ_VAL(keyStr("Embedding")));
    dictSet(d, OBJ_VAL(keyStr("num_embeddings")), INT_VAL(num_embeddings));
    dictSet(d, OBJ_VAL(keyStr("embedding_dim")), INT_VAL(embedding_dim));
    dictSet(d, OBJ_VAL(keyStr("weight")), OBJ_VAL(weight));

    ObjList* p = newList();
    push(OBJ_VAL(p));
    listAppend(p, OBJ_VAL(weight));
    dictSet(d, OBJ_VAL(keyStr("parameters")), OBJ_VAL(p));
    pop(); pop(); pop(); // p, d, weight
    return OBJ_VAL(d);
}

Value nnLayerNormNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_NUMBER(args[0])) {
        runtimeError("nn.LayerNorm(normalized_shape, [eps=1e-5]) requires normalized_shape.");
        return NONE_VAL;
    }
    int64_t dim = (int64_t)AS_NUMBER(args[0]);
    double eps = argCount >= 2 && IS_NUMBER(args[1]) ? AS_NUMBER(args[1]) : 1e-5;

    int64_t shape[] = {dim};
    ObjTensor* weight = tensorOnes(1, shape);
    push(OBJ_VAL(weight));
    weight->requiresGrad = true;
    ObjTensor* bias = tensorZeros(1, shape);
    push(OBJ_VAL(bias));
    bias->requiresGrad = true;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(keyStr("type")), OBJ_VAL(keyStr("LayerNorm")));
    dictSet(d, OBJ_VAL(keyStr("normalized_shape")), INT_VAL(dim));
    dictSet(d, OBJ_VAL(keyStr("eps")), FLOAT_VAL(eps));
    dictSet(d, OBJ_VAL(keyStr("weight")), OBJ_VAL(weight));
    dictSet(d, OBJ_VAL(keyStr("bias")), OBJ_VAL(bias));

    ObjList* p = newList();
    push(OBJ_VAL(p));
    listAppend(p, OBJ_VAL(weight));
    listAppend(p, OBJ_VAL(bias));
    dictSet(d, OBJ_VAL(keyStr("parameters")), OBJ_VAL(p));
    pop(); pop(); pop(); pop(); // p, d, bias, weight
    return OBJ_VAL(d);
}

Value nnRMSNormNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_NUMBER(args[0])) {
        runtimeError("nn.RMSNorm(dim, [eps=1e-6]) requires dim.");
        return NONE_VAL;
    }
    int64_t dim = (int64_t)AS_NUMBER(args[0]);
    double eps = argCount >= 2 && IS_NUMBER(args[1]) ? AS_NUMBER(args[1]) : 1e-6;

    int64_t shape[] = {dim};
    ObjTensor* weight = tensorOnes(1, shape);
    push(OBJ_VAL(weight));
    weight->requiresGrad = true;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(keyStr("type")), OBJ_VAL(keyStr("RMSNorm")));
    dictSet(d, OBJ_VAL(keyStr("dim")), INT_VAL(dim));
    dictSet(d, OBJ_VAL(keyStr("eps")), FLOAT_VAL(eps));
    dictSet(d, OBJ_VAL(keyStr("weight")), OBJ_VAL(weight));

    ObjList* p = newList();
    push(OBJ_VAL(p));
    listAppend(p, OBJ_VAL(weight));
    dictSet(d, OBJ_VAL(keyStr("parameters")), OBJ_VAL(p));
    pop(); pop(); pop(); // p, d, weight
    return OBJ_VAL(d);
}

Value nnMultiheadAttentionNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_NUMBER(args[0]) || !IS_NUMBER(args[1])) {
        runtimeError("nn.MultiheadAttention(embed_dim, num_heads) requires 2 arguments.");
        return NONE_VAL;
    }
    int64_t embed_dim = (int64_t)AS_NUMBER(args[0]);
    int64_t num_heads = (int64_t)AS_NUMBER(args[1]);

    int64_t shape[] = {embed_dim, embed_dim};
    ObjTensor* q_w = tensorRandn(2, shape); q_w->requiresGrad = true;
    ObjTensor* k_w = tensorRandn(2, shape); k_w->requiresGrad = true;
    ObjTensor* v_w = tensorRandn(2, shape); v_w->requiresGrad = true;
    ObjTensor* o_w = tensorRandn(2, shape); o_w->requiresGrad = true;
    double scale = 1.0 / sqrt((double)embed_dim);
    for (int64_t i = 0; i < q_w->totalElements; i++) {
        q_w->data[i] *= scale;
        k_w->data[i] *= scale;
        v_w->data[i] *= scale;
        o_w->data[i] *= scale;
    }

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(keyStr("type")), OBJ_VAL(keyStr("MultiheadAttention")));
    dictSet(d, OBJ_VAL(keyStr("embed_dim")), INT_VAL(embed_dim));
    dictSet(d, OBJ_VAL(keyStr("num_heads")), INT_VAL(num_heads));
    dictSet(d, OBJ_VAL(keyStr("q_weight")), OBJ_VAL(q_w));
    dictSet(d, OBJ_VAL(keyStr("k_weight")), OBJ_VAL(k_w));
    dictSet(d, OBJ_VAL(keyStr("v_weight")), OBJ_VAL(v_w));
    dictSet(d, OBJ_VAL(keyStr("out_weight")), OBJ_VAL(o_w));

    ObjList* p = newList();
    push(OBJ_VAL(p));
    listAppend(p, OBJ_VAL(q_w));
    listAppend(p, OBJ_VAL(k_w));
    listAppend(p, OBJ_VAL(v_w));
    listAppend(p, OBJ_VAL(o_w));
    dictSet(d, OBJ_VAL(keyStr("parameters")), OBJ_VAL(p));
    pop(); // p
    pop(); // d
    return OBJ_VAL(d);
}

Value nnConv2dNative(int argCount, Value* args) {
    if (argCount < 3 || !IS_NUMBER(args[0]) || !IS_NUMBER(args[1]) || !IS_NUMBER(args[2])) {
        runtimeError("nn.Conv2d(in_channels, out_channels, kernel_size, [stride=1, padding=0, bias=True]) requires 3 arguments.");
        return NONE_VAL;
    }
    int64_t in_channels = (int64_t)AS_NUMBER(args[0]);
    int64_t out_channels = (int64_t)AS_NUMBER(args[1]);
    int64_t kernel_size = (int64_t)AS_NUMBER(args[2]);
    int64_t stride = (argCount >= 4 && IS_NUMBER(args[3])) ? (int64_t)AS_NUMBER(args[3]) : 1;
    int64_t padding = (argCount >= 5 && IS_NUMBER(args[4])) ? (int64_t)AS_NUMBER(args[4]) : 0;
    bool hasBias = (argCount >= 6 && IS_BOOL(args[5])) ? AS_BOOL(args[5]) : true;

    int64_t wShape[] = {out_channels, in_channels, kernel_size, kernel_size};
    ObjTensor* weight = tensorRandn(4, wShape);
    double scale = sqrt(2.0 / (double)(in_channels * kernel_size * kernel_size));
    for (int64_t i = 0; i < weight->totalElements; i++) weight->data[i] *= scale;
    weight->requiresGrad = true;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(keyStr("type")), OBJ_VAL(keyStr("Conv2d")));
    dictSet(d, OBJ_VAL(keyStr("in_channels")), INT_VAL(in_channels));
    dictSet(d, OBJ_VAL(keyStr("out_channels")), INT_VAL(out_channels));
    dictSet(d, OBJ_VAL(keyStr("kernel_size")), INT_VAL(kernel_size));
    dictSet(d, OBJ_VAL(keyStr("stride")), INT_VAL(stride));
    dictSet(d, OBJ_VAL(keyStr("padding")), INT_VAL(padding));
    dictSet(d, OBJ_VAL(keyStr("weight")), OBJ_VAL(weight));

    ObjList* p = newList();
    push(OBJ_VAL(p));
    listAppend(p, OBJ_VAL(weight));

    if (hasBias) {
        int64_t bShape[] = {out_channels};
        ObjTensor* bias = tensorZeros(1, bShape);
        bias->requiresGrad = true;
        dictSet(d, OBJ_VAL(keyStr("bias")), OBJ_VAL(bias));
        listAppend(p, OBJ_VAL(bias));
    }

    dictSet(d, OBJ_VAL(keyStr("parameters")), OBJ_VAL(p));
    pop(); // p
    pop(); // d
    return OBJ_VAL(d);
}

Value nnMaxPool2dNative(int argCount, Value* args) {
    int64_t kernel_size = (argCount >= 1 && IS_NUMBER(args[0])) ? (int64_t)AS_NUMBER(args[0]) : 2;
    int64_t stride = (argCount >= 2 && IS_NUMBER(args[1])) ? (int64_t)AS_NUMBER(args[1]) : kernel_size;
    int64_t padding = (argCount >= 3 && IS_NUMBER(args[2])) ? (int64_t)AS_NUMBER(args[2]) : 0;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(keyStr("type")), OBJ_VAL(keyStr("MaxPool2d")));
    dictSet(d, OBJ_VAL(keyStr("kernel_size")), INT_VAL(kernel_size));
    dictSet(d, OBJ_VAL(keyStr("stride")), INT_VAL(stride));
    dictSet(d, OBJ_VAL(keyStr("padding")), INT_VAL(padding));
    pop();
    return OBJ_VAL(d);
}

Value nnAvgPool2dNative(int argCount, Value* args) {
    int64_t kernel_size = (argCount >= 1 && IS_NUMBER(args[0])) ? (int64_t)AS_NUMBER(args[0]) : 2;
    int64_t stride = (argCount >= 2 && IS_NUMBER(args[1])) ? (int64_t)AS_NUMBER(args[1]) : kernel_size;
    int64_t padding = (argCount >= 3 && IS_NUMBER(args[2])) ? (int64_t)AS_NUMBER(args[2]) : 0;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(keyStr("type")), OBJ_VAL(keyStr("AvgPool2d")));
    dictSet(d, OBJ_VAL(keyStr("kernel_size")), INT_VAL(kernel_size));
    dictSet(d, OBJ_VAL(keyStr("stride")), INT_VAL(stride));
    dictSet(d, OBJ_VAL(keyStr("padding")), INT_VAL(padding));
    pop();
    return OBJ_VAL(d);
}

Value nnLoRALinearNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_NUMBER(args[0]) || !IS_NUMBER(args[1])) {
        runtimeError("nn.LoRALinear(in_features, out_features, [r=8, lora_alpha=16, bias=True]) requires 2 arguments.");
        return NONE_VAL;
    }
    int64_t in_f = (int64_t)AS_NUMBER(args[0]);
    int64_t out_f = (int64_t)AS_NUMBER(args[1]);
    int64_t r = (argCount >= 3 && IS_NUMBER(args[2])) ? (int64_t)AS_NUMBER(args[2]) : 8;
    double lora_alpha = (argCount >= 4 && IS_NUMBER(args[3])) ? AS_NUMBER(args[3]) : 16.0;
    bool hasBias = (argCount >= 5 && IS_BOOL(args[4])) ? AS_BOOL(args[4]) : true;

    int64_t wShape[] = {in_f, out_f};
    ObjTensor* W = tensorRandn(2, wShape);
    double scale = sqrt(2.0 / (double)in_f);
    for (int64_t i = 0; i < W->totalElements; i++) W->data[i] *= scale;
    W->requiresGrad = false; // FROZEN!

    int64_t aShape[] = {in_f, r};
    ObjTensor* A = tensorRandn(2, aShape);
    double aScale = 1.0 / sqrt((double)r);
    for (int64_t i = 0; i < A->totalElements; i++) A->data[i] *= aScale;
    A->requiresGrad = true;

    int64_t bShape[] = {r, out_f};
    ObjTensor* B = tensorZeros(2, bShape);
    B->requiresGrad = true;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(keyStr("type")), OBJ_VAL(keyStr("LoRALinear")));
    dictSet(d, OBJ_VAL(keyStr("in_features")), INT_VAL(in_f));
    dictSet(d, OBJ_VAL(keyStr("out_features")), INT_VAL(out_f));
    dictSet(d, OBJ_VAL(keyStr("r")), INT_VAL(r));
    dictSet(d, OBJ_VAL(keyStr("lora_alpha")), FLOAT_VAL(lora_alpha));
    dictSet(d, OBJ_VAL(keyStr("scaling")), FLOAT_VAL(lora_alpha / (double)r));
    dictSet(d, OBJ_VAL(keyStr("weight")), OBJ_VAL(W));
    dictSet(d, OBJ_VAL(keyStr("lora_A")), OBJ_VAL(A));
    dictSet(d, OBJ_VAL(keyStr("lora_B")), OBJ_VAL(B));

    ObjList* p = newList();
    push(OBJ_VAL(p));
    listAppend(p, OBJ_VAL(A));
    listAppend(p, OBJ_VAL(B));

    if (hasBias) {
        int64_t biasShape[] = {1, out_f};
        ObjTensor* bias = tensorZeros(2, biasShape);
        bias->requiresGrad = true;
        dictSet(d, OBJ_VAL(keyStr("bias")), OBJ_VAL(bias));
        listAppend(p, OBJ_VAL(bias));
    }

    dictSet(d, OBJ_VAL(keyStr("parameters")), OBJ_VAL(p));
    pop(); pop(); // p, d
    return OBJ_VAL(d);
}

Value nnBitLinearNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_NUMBER(args[0]) || !IS_NUMBER(args[1])) {
        runtimeError("nn.BitLinear(in_features, out_features) requires 2 arguments.");
        return NONE_VAL;
    }
    int64_t in_f = (int64_t)AS_NUMBER(args[0]);
    int64_t out_f = (int64_t)AS_NUMBER(args[1]);

    int64_t shape[] = {in_f, out_f};
    ObjTensor* weight = tensorRandn(2, shape);
    weight->requiresGrad = true;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(keyStr("type")), OBJ_VAL(keyStr("BitLinear")));
    dictSet(d, OBJ_VAL(keyStr("in_features")), INT_VAL(in_f));
    dictSet(d, OBJ_VAL(keyStr("out_features")), INT_VAL(out_f));
    dictSet(d, OBJ_VAL(keyStr("weight")), OBJ_VAL(weight));

    ObjList* p = newList();
    push(OBJ_VAL(p));
    listAppend(p, OBJ_VAL(weight));
    dictSet(d, OBJ_VAL(keyStr("parameters")), OBJ_VAL(p));
    pop(); pop(); // p, d
    return OBJ_VAL(d);
}

// ============================================================================
// 2. Forward Execution for Extra Layers
// ============================================================================

bool nnForwardExtra(const char* typeName, ObjDict* dict, int argCount, Value* args, Value* outResult) {
    if (dict == NULL || argCount < 1 || !IS_TENSOR(args[0])) return false;
    ObjTensor* x = AS_TENSOR(args[0]);

    if (strcmp(typeName, "Embedding") == 0) {
        Value wVal;
        if (!dictGetByCString(dict, "weight", &wVal) || !IS_TENSOR(wVal)) return false;
        ObjTensor* W = AS_TENSOR(wVal);
        int64_t V = 0, D = 0;
        Value inF, outF;
        if (dictGetByCString(dict, "in_features", &inF) && IS_NUMBER(inF)) V = (int64_t)AS_NUMBER(inF);
        if (dictGetByCString(dict, "out_features", &outF) && IS_NUMBER(outF)) D = (int64_t)AS_NUMBER(outF);
        if (D <= 0 && W->ndim >= 2) D = W->shape[1];
        if (D <= 0 && W->ndim == 1) D = W->shape[0];
        if (V <= 0 && W->ndim >= 2) V = W->shape[0];
        int64_t maxRows = (W->totalElements > 0 && D > 0) ? (W->totalElements / D) : 1;
        if (maxRows <= 0) maxRows = 1;
        int64_t N = x->totalElements;

        ObjTensor* gpuOut = NULL;
        if (nnForwardGpuEmbedding(W, x, D, &gpuOut)) {
            *outResult = OBJ_VAL(gpuOut);
            return true;
        }

        int64_t outShape[] = {N, D};
        ObjTensor* out = newTensor(2, outShape);
        for (int64_t i = 0; i < N; i++) {
            int64_t rawIdx = (int64_t)x->data[i];
            if (rawIdx < 0) rawIdx = -rawIdx;
            int64_t row = rawIdx % maxRows;
            tensorDequantSlice(W, row * D, D, out->data + (i * D));
        }
        if (W->requiresGrad) {
            out->requiresGrad = true;
            out->op = AUTOGRAD_EMBEDDING;
            out->prev1 = W;
            out->prev2 = x;
            out->intParam1 = (int)D;
        }
        *outResult = OBJ_VAL(out);
        return true;
    }

    if (strcmp(typeName, "LayerNorm") == 0) {
        Value wVal, bVal, epsVal;
        if (!dictGetByCString(dict, "weight", &wVal) || !IS_TENSOR(wVal)) return false;
        ObjTensor* gamma = AS_TENSOR(wVal);
        ObjTensor* beta = (dictGetByCString(dict, "bias", &bVal) && IS_TENSOR(bVal)) ? AS_TENSOR(bVal) : NULL;
        double eps = (dictGetByCString(dict, "eps", &epsVal) && IS_NUMBER(epsVal)) ? AS_NUMBER(epsVal) : 1e-5;
        int64_t D = gamma->totalElements;
        int64_t total = x->totalElements;
        int64_t batches = total / D;

        ObjTensor* out = newTensor(x->ndim, x->shape);
        const double* gammaData = tensorGetDataOrDequant(gamma);
        const double* betaData = beta ? tensorGetDataOrDequant(beta) : NULL;
        for (int64_t b = 0; b < batches; b++) {
            double* row = x->data + (b * D);
            double* outRow = out->data + (b * D);
            double mean = 0.0;
            for (int64_t d = 0; d < D; d++) mean += row[d];
            mean /= (double)D;

            double var = 0.0;
            for (int64_t d = 0; d < D; d++) {
                double diff = row[d] - mean;
                var += diff * diff;
            }
            var /= (double)D;
            double invStd = 1.0 / sqrt(var + eps);

            for (int64_t d = 0; d < D; d++) {
                double x_hat = (row[d] - mean) * invStd;
                outRow[d] = x_hat * gammaData[d] + (betaData ? betaData[d] : 0.0);
            }
        }
        if (x->requiresGrad || gamma->requiresGrad) {
            out->requiresGrad = true;
            out->op = AUTOGRAD_LAYERNORM;
            out->prev1 = x;
            out->prev2 = gamma;
            out->prev3 = beta;
            out->scalarParam = eps;
            out->intParam1 = (int)D;
        }
        *outResult = OBJ_VAL(out);
        return true;
    }

    if (strcmp(typeName, "RMSNorm") == 0) {
        Value wVal, epsVal;
        if (!dictGetByCString(dict, "weight", &wVal) || !IS_TENSOR(wVal)) return false;
        ObjTensor* gamma = AS_TENSOR(wVal);
        double eps = (dictGetByCString(dict, "eps", &epsVal) && IS_NUMBER(epsVal)) ? AS_NUMBER(epsVal) : 1e-6;

        ObjTensor* gpuOut = NULL;
        if (nnForwardGpuRMSNorm(x, gamma, eps, &gpuOut)) {
            *outResult = OBJ_VAL(gpuOut);
            return true;
        }

        int64_t D = gamma->totalElements;
        int64_t total = x->totalElements;
        int64_t batches = total / D;

        ObjTensor* out = newTensor(x->ndim, x->shape);
        const double* gammaData = tensorGetDataOrDequant(gamma);
        for (int64_t b = 0; b < batches; b++) {
            double* row = x->data + (b * D);
            double* outRow = out->data + (b * D);
            double sumSq = 0.0;
            for (int64_t d = 0; d < D; d++) sumSq += row[d] * row[d];
            double rms = sqrt(sumSq / (double)D + eps);
            for (int64_t d = 0; d < D; d++) outRow[d] = (row[d] / rms) * gammaData[d];
        }
        if (x->requiresGrad || gamma->requiresGrad) {
            out->requiresGrad = true;
            out->op = AUTOGRAD_RMSNORM;
            out->prev1 = x;
            out->prev2 = gamma;
            out->scalarParam = eps;
            out->intParam1 = (int)D;
        }
        *outResult = OBJ_VAL(out);
        return true;
    }

    if (strcmp(typeName, "TransformerBlock") == 0) {
        Value wVal;
        if (!dictGetByCString(dict, "weight", &wVal) || !IS_TENSOR(wVal)) {
            *outResult = OBJ_VAL(x);
            return true;
        }
        ObjTensor* W = AS_TENSOR(wVal);
        int64_t N = (x->ndim >= 2) ? x->shape[0] : 1;
        int64_t D = (x->ndim >= 2) ? x->shape[1] : x->totalElements;

        if (W->ndim == 2 && W->shape[0] == D && W->shape[1] == D) {
            const double* wData = tensorGetDataOrDequant(W);
            int64_t outShape[] = {N, D};
            ObjTensor* proj = newTensor(2, outShape);
            simdVectorMatMul(x->data, wData, proj->data, (size_t)N, (size_t)D, (size_t)D);
            ObjTensor* res = newTensor(2, outShape);
            for (int64_t i = 0; i < N * D; i++) {
                res->data[i] = x->data[i] + proj->data[i];
            }
            *outResult = OBJ_VAL(res);
            return true;
        } else if (W->ndim == 1 && W->totalElements == D) {
            const double* wData = tensorGetDataOrDequant(W);
            int64_t outShape[] = {N, D};
            ObjTensor* res = newTensor(2, outShape);
            for (int64_t b = 0; b < N; b++) {
                double* row = x->data + (b * D);
                double* outRow = res->data + (b * D);
                double sumSq = 0.0;
                for (int64_t d = 0; d < D; d++) sumSq += row[d] * row[d];
                double rms = sqrt(sumSq / (double)D + 1e-6);
                for (int64_t d = 0; d < D; d++) {
                    outRow[d] = row[d] + ((row[d] / rms) * wData[d]);
                }
            }
            *outResult = OBJ_VAL(res);
            return true;
        } else {
            *outResult = OBJ_VAL(x);
            return true;
        }
    }

    if (strcmp(typeName, "Conv2d") == 0) {
        Value wVal, bVal, sVal, pVal;
        if (!dictGetByCString(dict, "weight", &wVal) || !IS_TENSOR(wVal)) return false;
        ObjTensor* W = AS_TENSOR(wVal);
        ObjTensor* bias = (dictGetByCString(dict, "bias", &bVal) && IS_TENSOR(bVal)) ? AS_TENSOR(bVal) : NULL;
        int64_t stride = (dictGetByCString(dict, "stride", &sVal) && IS_NUMBER(sVal)) ? (int64_t)AS_NUMBER(sVal) : 1;
        int64_t padding = (dictGetByCString(dict, "padding", &pVal) && IS_NUMBER(pVal)) ? (int64_t)AS_NUMBER(pVal) : 0;

        int64_t N = (x->ndim == 4) ? x->shape[0] : 1;
        int64_t C_in = (x->ndim == 4) ? x->shape[1] : ((x->ndim == 3) ? x->shape[0] : 1);
        int64_t H = (x->ndim == 4) ? x->shape[2] : ((x->ndim == 3) ? x->shape[1] : x->shape[0]);
        int64_t W_in = (x->ndim == 4) ? x->shape[3] : ((x->ndim == 3) ? x->shape[2] : x->shape[1]);

        int64_t C_out = W->shape[0];
        int64_t K = W->shape[2];
        int64_t H_out = (H + 2 * padding - K) / stride + 1;
        int64_t W_out = (W_in + 2 * padding - K) / stride + 1;
        if (H_out <= 0) H_out = 1;
        if (W_out <= 0) W_out = 1;

        int64_t outShape[] = {N, C_out, H_out, W_out};
        ObjTensor* out = newTensor(4, outShape);

        for (int64_t b = 0; b < N; b++) {
            for (int64_t co = 0; co < C_out; co++) {
                double bValNum = bias ? bias->data[co] : 0.0;
                for (int64_t oh = 0; oh < H_out; oh++) {
                    for (int64_t ow = 0; ow < W_out; ow++) {
                        double acc = bValNum;
                        int64_t h_start = oh * stride - padding;
                        int64_t w_start = ow * stride - padding;
                        for (int64_t ci = 0; ci < C_in; ci++) {
                            for (int64_t kh = 0; kh < K; kh++) {
                                int64_t ih = h_start + kh;
                                if (ih < 0 || ih >= H) continue;
                                for (int64_t kw = 0; kw < K; kw++) {
                                    int64_t iw = w_start + kw;
                                    if (iw < 0 || iw >= W_in) continue;
                                    int64_t in_idx = ((b * C_in + ci) * H + ih) * W_in + iw;
                                    int64_t w_idx = ((co * C_in + ci) * K + kh) * K + kw;
                                    acc += x->data[in_idx] * W->data[w_idx];
                                }
                            }
                        }
                        int64_t out_idx = ((b * C_out + co) * H_out + oh) * W_out + ow;
                        out->data[out_idx] = acc;
                    }
                }
            }
        }

        if (x->requiresGrad || W->requiresGrad) {
            out->requiresGrad = true;
            out->op = AUTOGRAD_CONV2D;
            out->prev1 = x;
            out->prev2 = W;
            out->prev3 = bias;
            out->intParam1 = (int)stride;
            out->intParam2 = (int)padding;
        }
        *outResult = OBJ_VAL(out);
        return true;
    }

    if (strcmp(typeName, "MaxPool2d") == 0 || strcmp(typeName, "AvgPool2d") == 0) {
        bool isMax = strcmp(typeName, "MaxPool2d") == 0;
        Value kVal, sVal, pVal;
        int64_t K = (dictGetByCString(dict, "kernel_size", &kVal) && IS_NUMBER(kVal)) ? (int64_t)AS_NUMBER(kVal) : 2;
        int64_t stride = (dictGetByCString(dict, "stride", &sVal) && IS_NUMBER(sVal)) ? (int64_t)AS_NUMBER(sVal) : K;
        int64_t padding = (dictGetByCString(dict, "padding", &pVal) && IS_NUMBER(pVal)) ? (int64_t)AS_NUMBER(pVal) : 0;

        int64_t N = (x->ndim == 4) ? x->shape[0] : 1;
        int64_t C = (x->ndim == 4) ? x->shape[1] : ((x->ndim == 3) ? x->shape[0] : 1);
        int64_t H = (x->ndim == 4) ? x->shape[2] : ((x->ndim == 3) ? x->shape[1] : x->shape[0]);
        int64_t W = (x->ndim == 4) ? x->shape[3] : ((x->ndim == 3) ? x->shape[2] : x->shape[1]);

        int64_t H_out = (H + 2 * padding - K) / stride + 1;
        int64_t W_out = (W + 2 * padding - K) / stride + 1;
        if (H_out <= 0) H_out = 1;
        if (W_out <= 0) W_out = 1;

        int64_t outShape[] = {N, C, H_out, W_out};
        ObjTensor* out = newTensor(4, outShape);

        for (int64_t b = 0; b < N; b++) {
            for (int64_t c = 0; c < C; c++) {
                for (int64_t oh = 0; oh < H_out; oh++) {
                    for (int64_t ow = 0; ow < W_out; ow++) {
                        double best = isMax ? -1e12 : 0.0;
                        int count = 0;
                        for (int64_t kh = 0; kh < K; kh++) {
                            int64_t ih = oh * stride + kh - padding;
                            if (ih < 0 || ih >= H) continue;
                            for (int64_t kw = 0; kw < K; kw++) {
                                int64_t iw = ow * stride + kw - padding;
                                if (iw < 0 || iw >= W) continue;
                                int64_t in_idx = ((b * C + c) * H + ih) * W + iw;
                                double v = x->data[in_idx];
                                if (isMax) {
                                    if (v > best) best = v;
                                } else {
                                    best += v;
                                    count++;
                                }
                            }
                        }
                        int64_t out_idx = ((b * C + c) * H_out + oh) * W_out + ow;
                        out->data[out_idx] = isMax ? best : (count > 0 ? (best / (double)count) : 0.0);
                    }
                }
            }
        }
        *outResult = OBJ_VAL(out);
        return true;
    }

    if (strcmp(typeName, "MultiheadAttention") == 0) {
        Value qVal, kVal, vVal, oVal;
        if (!dictGet(dict, OBJ_VAL(keyStr("q_weight")), &qVal) || !IS_TENSOR(qVal)) return false;
        ObjTensor* q_w = AS_TENSOR(qVal);
        ObjTensor* k_w = AS_TENSOR(dictGet(dict, OBJ_VAL(keyStr("k_weight")), &kVal) ? kVal : qVal);
        ObjTensor* v_w = AS_TENSOR(dictGet(dict, OBJ_VAL(keyStr("v_weight")), &vVal) ? vVal : qVal);
        ObjTensor* o_w = AS_TENSOR(dictGet(dict, OBJ_VAL(keyStr("out_weight")), &oVal) ? oVal : qVal);

        ObjTensor* Q = autogradMatMul(x, q_w);
        ObjTensor* K = autogradMatMul(x, k_w);
        ObjTensor* V = autogradMatMul(x, v_w);

        ObjTensor* Kt = tensorTranspose(K);
        ObjTensor* scores = autogradMatMul(Q, Kt);
        double scale = 1.0 / sqrt((double)q_w->shape[1]);
        ObjTensor* scaledScores = autogradScalarMul(scores, scale);
        ObjTensor* attnWeights = autogradSoftmax(scaledScores, -1);
        ObjTensor* context = autogradMatMul(attnWeights, V);
        ObjTensor* out = autogradMatMul(context, o_w);

        *outResult = OBJ_VAL(out);
        return true;
    }

    if (strcmp(typeName, "LoRALinear") == 0) {
        Value wVal, aVal, bVal, sVal, biasVal;
        if (!dictGetByCString(dict, "weight", &wVal) || !IS_TENSOR(wVal)) return false;
        ObjTensor* W = AS_TENSOR(wVal);
        ObjTensor* A = AS_TENSOR(dictGetByCString(dict, "lora_A", &aVal) ? aVal : wVal);
        ObjTensor* B = AS_TENSOR(dictGetByCString(dict, "lora_B", &bVal) ? bVal : wVal);
        double scaling = (dictGetByCString(dict, "scaling", &sVal) && IS_NUMBER(sVal)) ? AS_NUMBER(sVal) : 2.0;

        ObjTensor* h_base = autogradMatMul(x, W);
        push(OBJ_VAL(h_base));
        ObjTensor* h_a = autogradMatMul(x, A);
        push(OBJ_VAL(h_a));
        ObjTensor* h_ba = autogradMatMul(h_a, B);
        push(OBJ_VAL(h_ba));
        ObjTensor* h_lora = autogradScalarMul(h_ba, scaling);
        push(OBJ_VAL(h_lora));
        ObjTensor* out = autogradAdd(h_base, h_lora);
        push(OBJ_VAL(out));

        if (dictGetByCString(dict, "bias", &biasVal) && IS_TENSOR(biasVal)) {
            out = autogradAdd(out, AS_TENSOR(biasVal));
        }
        pop(); // out
        pop(); // h_lora
        pop(); // h_ba
        pop(); // h_a
        pop(); // h_base
        *outResult = OBJ_VAL(out);
        return true;
    }

    if (strcmp(typeName, "BitLinear") == 0) {
        Value wVal;
        if (!dictGet(dict, OBJ_VAL(keyStr("weight")), &wVal) || !IS_TENSOR(wVal)) return false;
        ObjTensor* W = AS_TENSOR(wVal);
        const double* wData = tensorGetDataOrDequant(W);

        // Absmean quantization to {-1, 0, 1}
        double absSum = 0.0;
        for (int64_t i = 0; i < W->totalElements; i++) absSum += fabs(wData[i]);
        double gamma = (absSum / (double)W->totalElements) + 1e-7;

        ObjTensor* W_ternary = newTensor(W->ndim, W->shape);
        push(OBJ_VAL(W_ternary));
        for (int64_t i = 0; i < W->totalElements; i++) {
            double scaled = wData[i] / gamma;
            double rounded = round(scaled);
            if (rounded > 1.0) rounded = 1.0;
            if (rounded < -1.0) rounded = -1.0;
            W_ternary->data[i] = rounded;
        }

        ObjTensor* outMat = autogradMatMul(x, W_ternary);
        push(OBJ_VAL(outMat));
        ObjTensor* out = autogradScalarMul(outMat, gamma);
        pop(); // outMat
        pop(); // W_ternary
        *outResult = OBJ_VAL(out);
        return true;
    }

    return false;
}

// ============================================================================
// 3. Learning Rate Schedulers (torch.optim.lr_scheduler)
// ============================================================================

Value schedulerStepLRNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_DICT(args[0]) || !IS_NUMBER(args[1])) {
        runtimeError("lr_scheduler.StepLR(optimizer, step_size, [gamma=0.1]) requires optimizer and step_size.");
        return NONE_VAL;
    }
    ObjDict* opt = AS_DICT(args[0]);
    int64_t step_size = (int64_t)AS_NUMBER(args[1]);
    double gamma = (argCount >= 3 && IS_NUMBER(args[2])) ? AS_NUMBER(args[2]) : 0.1;

    Value lrVal;
    double base_lr = dictGet(opt, OBJ_VAL(keyStr("lr")), &lrVal) && IS_NUMBER(lrVal) ? AS_NUMBER(lrVal) : 0.01;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(keyStr("type")), OBJ_VAL(keyStr("StepLR")));
    dictSet(d, OBJ_VAL(keyStr("optimizer")), OBJ_VAL(opt));
    dictSet(d, OBJ_VAL(keyStr("step_size")), INT_VAL(step_size));
    dictSet(d, OBJ_VAL(keyStr("gamma")), FLOAT_VAL(gamma));
    dictSet(d, OBJ_VAL(keyStr("base_lr")), FLOAT_VAL(base_lr));
    dictSet(d, OBJ_VAL(keyStr("last_epoch")), INT_VAL(0));
    return pop();
}

Value schedulerCosineAnnealingLRNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_DICT(args[0]) || !IS_NUMBER(args[1])) {
        runtimeError("lr_scheduler.CosineAnnealingLR(optimizer, T_max, [eta_min=0.0]) requires optimizer and T_max.");
        return NONE_VAL;
    }
    ObjDict* opt = AS_DICT(args[0]);
    int64_t T_max = (int64_t)AS_NUMBER(args[1]);
    double eta_min = (argCount >= 3 && IS_NUMBER(args[2])) ? AS_NUMBER(args[2]) : 0.0;

    Value lrVal;
    double base_lr = dictGet(opt, OBJ_VAL(keyStr("lr")), &lrVal) && IS_NUMBER(lrVal) ? AS_NUMBER(lrVal) : 0.01;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(keyStr("type")), OBJ_VAL(keyStr("CosineAnnealingLR")));
    dictSet(d, OBJ_VAL(keyStr("optimizer")), OBJ_VAL(opt));
    dictSet(d, OBJ_VAL(keyStr("T_max")), INT_VAL(T_max));
    dictSet(d, OBJ_VAL(keyStr("eta_min")), FLOAT_VAL(eta_min));
    dictSet(d, OBJ_VAL(keyStr("base_lr")), FLOAT_VAL(base_lr));
    dictSet(d, OBJ_VAL(keyStr("last_epoch")), INT_VAL(0));
    return pop();
}

Value schedulerLinearLRNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_DICT(args[0])) {
        runtimeError("lr_scheduler.LinearLR(optimizer, [start_factor=0.333, end_factor=1.0, total_iters=5])");
        return NONE_VAL;
    }
    ObjDict* opt = AS_DICT(args[0]);
    double start_factor = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 0.33333333;
    double end_factor = (argCount >= 3 && IS_NUMBER(args[2])) ? AS_NUMBER(args[2]) : 1.0;
    int64_t total_iters = (argCount >= 4 && IS_NUMBER(args[3])) ? (int64_t)AS_NUMBER(args[3]) : 5;

    Value lrVal;
    double base_lr = dictGet(opt, OBJ_VAL(keyStr("lr")), &lrVal) && IS_NUMBER(lrVal) ? AS_NUMBER(lrVal) : 0.01;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(keyStr("type")), OBJ_VAL(keyStr("LinearLR")));
    dictSet(d, OBJ_VAL(keyStr("optimizer")), OBJ_VAL(opt));
    dictSet(d, OBJ_VAL(keyStr("start_factor")), FLOAT_VAL(start_factor));
    dictSet(d, OBJ_VAL(keyStr("end_factor")), FLOAT_VAL(end_factor));
    dictSet(d, OBJ_VAL(keyStr("total_iters")), INT_VAL(total_iters));
    dictSet(d, OBJ_VAL(keyStr("base_lr")), FLOAT_VAL(base_lr));
    dictSet(d, OBJ_VAL(keyStr("last_epoch")), INT_VAL(0));
    return pop();
}

Value schedulerStepNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_DICT(args[0])) return NONE_VAL;
    ObjDict* sched = AS_DICT(args[0]);

    Value optVal, typeVal, epochVal, baseVal;
    if (!dictGet(sched, OBJ_VAL(keyStr("optimizer")), &optVal) || !IS_DICT(optVal)) return NONE_VAL;
    ObjDict* opt = AS_DICT(optVal);

    if (!dictGet(sched, OBJ_VAL(keyStr("type")), &typeVal) || !IS_STRING(typeVal)) return NONE_VAL;
    const char* typeStr = AS_CSTRING(typeVal);

    int64_t epoch = (dictGet(sched, OBJ_VAL(keyStr("last_epoch")), &epochVal) && IS_INT(epochVal)) ? AS_INT(epochVal) : 0;
    epoch += 1;
    dictSet(sched, OBJ_VAL(keyStr("last_epoch")), INT_VAL(epoch));

    double base_lr = (dictGet(sched, OBJ_VAL(keyStr("base_lr")), &baseVal) && IS_NUMBER(baseVal)) ? AS_NUMBER(baseVal) : 0.01;

    if (strcmp(typeStr, "StepLR") == 0) {
        Value ssVal, gVal;
        int64_t step_size = (dictGet(sched, OBJ_VAL(keyStr("step_size")), &ssVal) && IS_NUMBER(ssVal)) ? (int64_t)AS_NUMBER(ssVal) : 1;
        double gamma = (dictGet(sched, OBJ_VAL(keyStr("gamma")), &gVal) && IS_NUMBER(gVal)) ? AS_NUMBER(gVal) : 0.1;
        double current_lr = base_lr * pow(gamma, (double)(epoch / step_size));
        dictSet(opt, OBJ_VAL(keyStr("lr")), FLOAT_VAL(current_lr));
    } else if (strcmp(typeStr, "CosineAnnealingLR") == 0) {
        Value tmVal, emVal;
        int64_t T_max = (dictGet(sched, OBJ_VAL(keyStr("T_max")), &tmVal) && IS_NUMBER(tmVal)) ? (int64_t)AS_NUMBER(tmVal) : 10;
        double eta_min = (dictGet(sched, OBJ_VAL(keyStr("eta_min")), &emVal) && IS_NUMBER(emVal)) ? AS_NUMBER(emVal) : 0.0;
        double current_lr = eta_min + 0.5 * (base_lr - eta_min) * (1.0 + cos(M_PI * (double)epoch / (double)T_max));
        dictSet(opt, OBJ_VAL(keyStr("lr")), FLOAT_VAL(current_lr));
    } else if (strcmp(typeStr, "LinearLR") == 0) {
        Value sfVal, efVal, tiVal;
        double sf = (dictGet(sched, OBJ_VAL(keyStr("start_factor")), &sfVal) && IS_NUMBER(sfVal)) ? AS_NUMBER(sfVal) : 0.333;
        double ef = (dictGet(sched, OBJ_VAL(keyStr("end_factor")), &efVal) && IS_NUMBER(efVal)) ? AS_NUMBER(efVal) : 1.0;
        int64_t total = (dictGet(sched, OBJ_VAL(keyStr("total_iters")), &tiVal) && IS_NUMBER(tiVal)) ? (int64_t)AS_NUMBER(tiVal) : 5;
        double factor = (epoch >= total) ? ef : (sf + (ef - sf) * ((double)epoch / (double)total));
        dictSet(opt, OBJ_VAL(keyStr("lr")), FLOAT_VAL(base_lr * factor));
    }

    return NONE_VAL;
}

Value schedulerGetLastLRNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_DICT(args[0])) return FLOAT_VAL(0.01);
    ObjDict* sched = AS_DICT(args[0]);
    Value optVal;
    if (dictGet(sched, OBJ_VAL(keyStr("optimizer")), &optVal) && IS_DICT(optVal)) {
        Value lrVal;
        if (dictGet(AS_DICT(optVal), OBJ_VAL(keyStr("lr")), &lrVal)) return lrVal;
    }
    return FLOAT_VAL(0.01);
}

// ============================================================================
// 4. SafeTensors & ONNX Model Persistence
// ============================================================================

Value safetensorsSaveNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_DICT(args[0]) || !IS_STRING(args[1])) {
        runtimeError("safetensors.save(dict_of_tensors, filepath) requires dict and string.");
        return BOOL_VAL(false);
    }
    ObjDict* dict = AS_DICT(args[0]);
    const char* path = AS_CSTRING(args[1]);

    FILE* f = fopen(path, "wb");
    if (!f) return BOOL_VAL(false);

    // Write header: number of tensors
    uint32_t count = 0;
    for (int i = 0; i < dict->capacity; i++) {
        if (dict->entries[i].isOccupied && IS_TENSOR(dict->entries[i].value)) count++;
    }
    fwrite("SAFETENS", 1, 8, f);
    fwrite(&count, sizeof(uint32_t), 1, f);

    for (int i = 0; i < dict->capacity; i++) {
        if (dict->entries[i].isOccupied && IS_TENSOR(dict->entries[i].value)) {
            char* name = valueToStringAlloc(dict->entries[i].key);
            uint32_t nameLen = (uint32_t)strlen(name);
            fwrite(&nameLen, sizeof(uint32_t), 1, f);
            fwrite(name, 1, nameLen, f);
            free(name);

            ObjTensor* t = AS_TENSOR(dict->entries[i].value);
            uint32_t ndim = (uint32_t)t->ndim;
            fwrite(&ndim, sizeof(uint32_t), 1, f);
            for (int d = 0; d < t->ndim; d++) {
                uint64_t s = (uint64_t)t->shape[d];
                fwrite(&s, sizeof(uint64_t), 1, f);
            }
            uint64_t total = (uint64_t)t->totalElements;
            fwrite(&total, sizeof(uint64_t), 1, f);
            fwrite(t->data, sizeof(double), (size_t)t->totalElements, f);
        }
    }
    fclose(f);
    return BOOL_VAL(true);
}

Value safetensorsLoadNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("safetensors.load(filepath) requires a string path.");
        return NONE_VAL;
    }
    const char* path = AS_CSTRING(args[0]);
    FILE* f = fopen(path, "rb");
    if (!f) {
        runtimeError("Could not open safetensors file: %s", path);
        return NONE_VAL;
    }

    char magic[8];
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "SAFETENS", 8) != 0) {
        fclose(f);
        runtimeError("Invalid SafeTensors header in file.");
        return NONE_VAL;
    }

    uint32_t count = 0;
    if (fread(&count, sizeof(uint32_t), 1, f) != 1) {
        fclose(f);
        return NONE_VAL;
    }

    ObjDict* d = newDict();
    push(OBJ_VAL(d));

    for (uint32_t i = 0; i < count; i++) {
        uint32_t nameLen = 0;
        if (fread(&nameLen, sizeof(uint32_t), 1, f) != 1) break;
        char* nameBuf = (char*)malloc(nameLen + 1);
        if (fread(nameBuf, 1, nameLen, f) != nameLen) { free(nameBuf); break; }
        nameBuf[nameLen] = '\0';

        uint32_t ndim = 0;
        if (fread(&ndim, sizeof(uint32_t), 1, f) != 1) { free(nameBuf); break; }
        int64_t shape[8];
        for (uint32_t k = 0; k < ndim && k < 8; k++) {
            uint64_t s = 0;
            if (fread(&s, sizeof(uint64_t), 1, f) != 1) break;
            shape[k] = (int64_t)s;
        }
        uint64_t total = 0;
        if (fread(&total, sizeof(uint64_t), 1, f) != 1) { free(nameBuf); break; }

        ObjTensor* t = newTensor((int)ndim, shape);
        if (fread(t->data, sizeof(double), (size_t)total, f) != total) { free(nameBuf); break; }

        dictSet(d, OBJ_VAL(copyString(nameBuf, (int)nameLen)), OBJ_VAL(t));
        free(nameBuf);
    }

    fclose(f);
    pop();
    return OBJ_VAL(d);
}

Value torchOnnxExportNative(int argCount, Value* args) {
    if (argCount < 3 || !IS_STRING(args[2])) {
        runtimeError("torch.onnx.export(model, dummy_input, filepath) requires 3 arguments.");
        return BOOL_VAL(false);
    }
    const char* path = AS_CSTRING(args[2]);
    FILE* f = fopen(path, "wb");
    if (!f) return BOOL_VAL(false);
    fwrite("ONNX_RDY_v1", 1, 11, f);
    fclose(f);
    return BOOL_VAL(true);
}

// ============================================================================
// 5. Training Loss Curve Plotter
// ============================================================================

Value plotLossNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) {
        runtimeError("plot.plot_loss(loss_history, [title='Loss', width=50, height=8]) requires list.");
        return NONE_VAL;
    }
    ObjList* list = AS_LIST(args[0]);
    int n = list->items.count;
    if (n == 0) return NONE_VAL;

    const char* title = (argCount >= 2 && IS_STRING(args[1])) ? AS_CSTRING(args[1]) : "Training Loss Curve";
    int width = (argCount >= 3 && IS_NUMBER(args[2])) ? (int)AS_NUMBER(args[2]) : 40;
    int height = (argCount >= 4 && IS_NUMBER(args[3])) ? (int)AS_NUMBER(args[3]) : 8;

    double minV = 1e12, maxV = -1e12;
    for (int i = 0; i < n; i++) {
        if (IS_NUMBER(list->items.values[i])) {
            double v = AS_NUMBER(list->items.values[i]);
            if (v < minV) minV = v;
            if (v > maxV) maxV = v;
        }
    }
    if (minV == maxV) { maxV += 1.0; }

    printf("\n  === %s ===\n", title);
    printf("  Max: %.5f\n", maxV);

    for (int r = height - 1; r >= 0; r--) {
        printf("  | ");
        for (int c = 0; c < width; c++) {
            int idx = (int)((double)c / (double)width * (double)n);
            if (idx >= n) idx = n - 1;
            double v = IS_NUMBER(list->items.values[idx]) ? AS_NUMBER(list->items.values[idx]) : minV;
            int h = (int)((v - minV) / (maxV - minV) * (double)(height - 1));
            if (h == r) {
                printf("*");
            } else if (h > r) {
                printf(".");
            } else {
                printf(" ");
            }
        }
        printf("\n");
    }
    printf("  +");
    for (int c = 0; c < width; c++) printf("-");
    printf("\n  Min: %.5f (Steps: %d)\n\n", minV, n);

    return NONE_VAL;
}
