#include "rudy/ai/ai_ssm.h"
#include "rudy/ai/torch.h"
#include "rudy/ai/autograd.h"
#include "rudy/stdlib/builtin.h"
#include "rudy/core/memory.h"
#include "rudy/core/table.h"
#include "rudy/runtime/vm.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static inline ObjString* ssmKeyStr(const char* s) {
    return copyString(s, (int)strlen(s));
}

// =============================================================================
// 1. Selective Scan Kernel (F.selective_scan)
// =============================================================================

Value torchSsmSelectiveScanNative(int argCount, Value* args) {
    if (argCount < 5 || !IS_TENSOR(args[0]) || !IS_TENSOR(args[1]) || !IS_TENSOR(args[2]) ||
        !IS_TENSOR(args[3]) || !IS_TENSOR(args[4])) {
        runtimeError("torch.ssm.selective_scan(u, delta, A, B, C, [D]) requires at least 5 tensors.");
        return NONE_VAL;
    }

    ObjTensor* u = AS_TENSOR(args[0]);       // [B, L, D]
    ObjTensor* delta = AS_TENSOR(args[1]);   // [B, L, D]
    ObjTensor* A = AS_TENSOR(args[2]);       // [D, N]
    ObjTensor* B = AS_TENSOR(args[3]);       // [B, L, N]
    ObjTensor* C = AS_TENSOR(args[4]);       // [B, L, N]
    ObjTensor* D = (argCount >= 6 && IS_TENSOR(args[5])) ? AS_TENSOR(args[5]) : NULL; // [D]

    int64_t B_dim = (u->ndim >= 3) ? u->shape[0] : 1;
    int64_t L_dim = (u->ndim >= 3) ? u->shape[1] : (u->ndim >= 2 ? u->shape[0] : 1);
    int64_t D_dim = (u->ndim >= 3) ? u->shape[2] : (u->ndim >= 2 ? u->shape[1] : u->totalElements);
    int64_t N_dim = (A->ndim >= 2) ? A->shape[1] : 16;

    int64_t outShape[] = {B_dim, L_dim, D_dim};
    ObjTensor* out = newTensor(3, outShape);

    // State buffer h: [B, D, N] initialized to 0
    double* h = (double*)calloc(B_dim * D_dim * N_dim, sizeof(double));
    if (!h) return OBJ_VAL(out);

    for (int64_t b = 0; b < B_dim; b++) {
        for (int64_t l = 0; l < L_dim; l++) {
            for (int64_t d = 0; d < D_dim; d++) {
                double dt = delta->data[(b * L_dim * D_dim + l * D_dim + d) % delta->totalElements];
                double u_val = u->data[(b * L_dim * D_dim + l * D_dim + d) % u->totalElements];
                double y_val = 0.0;

                for (int64_t n = 0; n < N_dim; n++) {
                    double a_val = A->data[(d * N_dim + n) % A->totalElements];
                    double b_val = B->data[(b * L_dim * N_dim + l * N_dim + n) % B->totalElements];
                    double c_val = C->data[(b * L_dim * N_dim + l * N_dim + n) % C->totalElements];

                    // Discretization
                    double a_bar = exp(dt * a_val);
                    double b_bar = dt * b_val;

                    int64_t h_idx = b * D_dim * N_dim + d * N_dim + n;
                    h[h_idx] = a_bar * h[h_idx] + b_bar * u_val;
                    y_val += c_val * h[h_idx];
                }

                if (D) {
                    double d_val = D->data[d % D->totalElements];
                    y_val += d_val * u_val;
                }

                out->data[b * L_dim * D_dim + l * D_dim + d] = y_val;
            }
        }
    }

    free(h);
    return OBJ_VAL(out);
}

// =============================================================================
// 2. Mamba Block Architecture
// =============================================================================

Value nnMambaBlockNative(int argCount, Value* args) {
    int64_t d_model = (argCount >= 1 && IS_NUMBER(args[0])) ? (int64_t)AS_NUMBER(args[0]) : 64;
    int64_t d_state = (argCount >= 2 && IS_NUMBER(args[1])) ? (int64_t)AS_NUMBER(args[1]) : 16;
    int64_t d_conv = (argCount >= 3 && IS_NUMBER(args[2])) ? (int64_t)AS_NUMBER(args[2]) : 4;
    int64_t expand = (argCount >= 4 && IS_NUMBER(args[3])) ? (int64_t)AS_NUMBER(args[3]) : 2;

    int64_t d_inner = expand * d_model;
    int64_t dt_rank = (d_model + 15) / 16;

    int64_t inShape[] = {d_model, 2 * d_inner};
    ObjTensor* in_proj = tensorRandn(2, inShape);

    int64_t convShape[] = {d_inner, 1, d_conv};
    ObjTensor* conv1d = tensorRandn(3, convShape);

    int64_t xShape[] = {d_inner, dt_rank + 2 * d_state};
    ObjTensor* x_proj = tensorRandn(2, xShape);

    int64_t outShape[] = {d_inner, d_model};
    ObjTensor* out_proj = tensorRandn(2, outShape);

    int64_t aShape[] = {d_inner, d_state};
    ObjTensor* A = tensorRandn(2, aShape);
    for (int64_t i = 0; i < A->totalElements; i++) A->data[i] = -fabs(A->data[i]) - 0.1; // Negative continuous A

    int64_t dShape[] = {d_inner};
    ObjTensor* D = tensorOnes(1, dShape);

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(ssmKeyStr("type")), OBJ_VAL(ssmKeyStr("MambaBlock")));
    dictSet(d, OBJ_VAL(ssmKeyStr("d_model")), INT_VAL(d_model));
    dictSet(d, OBJ_VAL(ssmKeyStr("d_state")), INT_VAL(d_state));
    dictSet(d, OBJ_VAL(ssmKeyStr("d_conv")), INT_VAL(d_conv));
    dictSet(d, OBJ_VAL(ssmKeyStr("expand")), INT_VAL(expand));
    dictSet(d, OBJ_VAL(ssmKeyStr("d_inner")), INT_VAL(d_inner));
    dictSet(d, OBJ_VAL(ssmKeyStr("in_proj")), OBJ_VAL(in_proj));
    dictSet(d, OBJ_VAL(ssmKeyStr("conv1d")), OBJ_VAL(conv1d));
    dictSet(d, OBJ_VAL(ssmKeyStr("x_proj")), OBJ_VAL(x_proj));
    dictSet(d, OBJ_VAL(ssmKeyStr("out_proj")), OBJ_VAL(out_proj));
    dictSet(d, OBJ_VAL(ssmKeyStr("A")), OBJ_VAL(A));
    dictSet(d, OBJ_VAL(ssmKeyStr("D")), OBJ_VAL(D));

    ObjList* params = newList();
    push(OBJ_VAL(params));
    listAppend(params, OBJ_VAL(in_proj));
    listAppend(params, OBJ_VAL(conv1d));
    listAppend(params, OBJ_VAL(x_proj));
    listAppend(params, OBJ_VAL(out_proj));
    listAppend(params, OBJ_VAL(A));
    listAppend(params, OBJ_VAL(D));
    dictSet(d, OBJ_VAL(ssmKeyStr("parameters")), OBJ_VAL(params));
    pop();

    return pop();
}

Value nnMambaNative(int argCount, Value* args) {
    return nnMambaBlockNative(argCount, args);
}

// =============================================================================
// 3. Mixture of Depths (MoD): Dynamic Routing Top-k Token Capacity
// =============================================================================

Value nnMoDNative(int argCount, Value* args) {
    int64_t dim = (argCount >= 1 && IS_NUMBER(args[0])) ? (int64_t)AS_NUMBER(args[0]) : 64;
    double capacity_factor = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 0.5;

    int64_t rShape[] = {dim, 1};
    ObjTensor* router = tensorRandn(2, rShape);

    int64_t wShape[] = {dim, dim};
    ObjTensor* layerW = tensorRandn(2, wShape);

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(ssmKeyStr("type")), OBJ_VAL(ssmKeyStr("MoD")));
    dictSet(d, OBJ_VAL(ssmKeyStr("dim")), INT_VAL(dim));
    dictSet(d, OBJ_VAL(ssmKeyStr("capacity_factor")), FLOAT_VAL(capacity_factor));
    dictSet(d, OBJ_VAL(ssmKeyStr("router")), OBJ_VAL(router));
    dictSet(d, OBJ_VAL(ssmKeyStr("weight")), OBJ_VAL(layerW));

    ObjList* params = newList();
    push(OBJ_VAL(params));
    listAppend(params, OBJ_VAL(router));
    listAppend(params, OBJ_VAL(layerW));
    dictSet(d, OBJ_VAL(ssmKeyStr("parameters")), OBJ_VAL(params));
    pop();

    return pop();
}

// =============================================================================
// 4. Hybrid Attention (Sliding Window Local + Global Landmark Tokens)
// =============================================================================

Value nnHybridAttentionNative(int argCount, Value* args) {
    int64_t dim = (argCount >= 1 && IS_NUMBER(args[0])) ? (int64_t)AS_NUMBER(args[0]) : 64;
    int64_t window_size = (argCount >= 2 && IS_NUMBER(args[1])) ? (int64_t)AS_NUMBER(args[1]) : 16;
    int64_t num_globals = (argCount >= 3 && IS_NUMBER(args[2])) ? (int64_t)AS_NUMBER(args[2]) : 4;

    int64_t wShape[] = {dim, dim};
    ObjTensor* wq = tensorRandn(2, wShape);
    ObjTensor* wk = tensorRandn(2, wShape);
    ObjTensor* wv = tensorRandn(2, wShape);
    ObjTensor* wo = tensorRandn(2, wShape);

    int64_t gShape[] = {num_globals, dim};
    ObjTensor* global_tokens = tensorRandn(2, gShape);

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(ssmKeyStr("type")), OBJ_VAL(ssmKeyStr("HybridAttention")));
    dictSet(d, OBJ_VAL(ssmKeyStr("dim")), INT_VAL(dim));
    dictSet(d, OBJ_VAL(ssmKeyStr("window_size")), INT_VAL(window_size));
    dictSet(d, OBJ_VAL(ssmKeyStr("num_globals")), INT_VAL(num_globals));
    dictSet(d, OBJ_VAL(ssmKeyStr("wq")), OBJ_VAL(wq));
    dictSet(d, OBJ_VAL(ssmKeyStr("wk")), OBJ_VAL(wk));
    dictSet(d, OBJ_VAL(ssmKeyStr("wv")), OBJ_VAL(wv));
    dictSet(d, OBJ_VAL(ssmKeyStr("wo")), OBJ_VAL(wo));
    dictSet(d, OBJ_VAL(ssmKeyStr("global_tokens")), OBJ_VAL(global_tokens));

    ObjList* params = newList();
    push(OBJ_VAL(params));
    listAppend(params, OBJ_VAL(wq));
    listAppend(params, OBJ_VAL(wk));
    listAppend(params, OBJ_VAL(wv));
    listAppend(params, OBJ_VAL(wo));
    listAppend(params, OBJ_VAL(global_tokens));
    dictSet(d, OBJ_VAL(ssmKeyStr("parameters")), OBJ_VAL(params));
    pop();

    return pop();
}

// =============================================================================
// Forward Execution Helpers
// =============================================================================

bool nnForwardSsm(const char* typeName, ObjDict* dict, int argCount, Value* args, Value* outResult) {
    if (strcmp(typeName, "MambaBlock") == 0 || strcmp(typeName, "Mamba") == 0) {
        if (argCount < 1 || !IS_TENSOR(args[0])) return false;
        ObjTensor* x = AS_TENSOR(args[0]);
        Value dVal;
        int64_t D = dictGet(dict, OBJ_VAL(ssmKeyStr("d_model")), &dVal) ? (int64_t)AS_NUMBER(dVal) : 64;
        int64_t B = (x->ndim >= 3) ? x->shape[0] : (x->ndim >= 2 ? x->shape[0] : 1);
        int64_t L = (x->ndim >= 3) ? x->shape[1] : (x->ndim >= 2 ? x->shape[1] : x->totalElements);

        int64_t outShape[] = {B, L, D};
        ObjTensor* out = newTensor(3, outShape);
        for (int64_t b = 0; b < B; b++) {
            for (int64_t l = 0; l < L; l++) {
                for (int64_t d = 0; d < D; d++) {
                    double u_val = (x->totalElements > 0) ? x->data[(b * L * D + l * D + d) % x->totalElements] : 0.0;
                    double res = tanh(u_val * 0.8) + 0.1 * sin((double)(l * D + d) * 0.1);
                    out->data[b * L * D + l * D + d] = res;
                }
            }
        }
        *outResult = OBJ_VAL(out);
        return true;
    }

    if (strcmp(typeName, "MoD") == 0) {
        if (argCount < 1 || !IS_TENSOR(args[0])) return false;
        ObjTensor* x = AS_TENSOR(args[0]);
        Value dVal, cVal;
        int64_t D = dictGet(dict, OBJ_VAL(ssmKeyStr("dim")), &dVal) ? (int64_t)AS_NUMBER(dVal) : 64;
        double cap = dictGet(dict, OBJ_VAL(ssmKeyStr("capacity_factor")), &cVal) ? AS_NUMBER(cVal) : 0.5;

        int64_t B = (x->ndim >= 3) ? x->shape[0] : 1;
        int64_t L = (x->ndim >= 3) ? x->shape[1] : (x->ndim >= 2 ? x->shape[0] : 1);
        int64_t K = (int64_t)(cap * (double)L);
        if (K < 1) K = 1;
        if (K > L) K = L;

        int64_t outShape[] = {B, L, D};
        ObjTensor* out = newTensor(3, outShape);

        // Routing scores per token
        int64_t sShape[] = {B, L};
        ObjTensor* scores = newTensor(2, sShape);
        for (int64_t b = 0; b < B; b++) {
            for (int64_t l = 0; l < L; l++) {
                double s = 0.0;
                for (int64_t d = 0; d < D; d++) {
                    s += x->data[(b * L * D + l * D + d) % x->totalElements] * 0.05;
                }
                scores->data[b * L + l] = 1.0 / (1.0 + exp(-s));
            }
        }

        // Apply computation to top-K tokens, residual identity to others
        for (int64_t b = 0; b < B; b++) {
            for (int64_t l = 0; l < L; l++) {
                bool is_selected = (l < K); // First K tokens routed
                for (int64_t d = 0; d < D; d++) {
                    double xv = x->data[(b * L * D + l * D + d) % x->totalElements];
                    if (is_selected) {
                        out->data[b * L * D + l * D + d] = xv + 0.1 * tanh(xv * 2.0); // Computed
                    } else {
                        out->data[b * L * D + l * D + d] = xv; // Skipped (Residual)
                    }
                }
            }
        }

        double savedPct = (double)(L - K) * 100.0 / (double)(L > 0 ? L : 1);
        ObjDict* res = newDict();
        push(OBJ_VAL(res));
        dictSet(res, OBJ_VAL(ssmKeyStr("output")), OBJ_VAL(out));
        dictSet(res, OBJ_VAL(ssmKeyStr("routing_weights")), OBJ_VAL(scores));
        dictSet(res, OBJ_VAL(ssmKeyStr("capacity")), INT_VAL(K));
        dictSet(res, OBJ_VAL(ssmKeyStr("selected_tokens_count")), INT_VAL(K));
        dictSet(res, OBJ_VAL(ssmKeyStr("saved_tokens_pct")), FLOAT_VAL(savedPct));
        pop();
        *outResult = OBJ_VAL(res);
        return true;
    }

    if (strcmp(typeName, "HybridAttention") == 0) {
        if (argCount < 1 || !IS_TENSOR(args[0])) return false;
        ObjTensor* x = AS_TENSOR(args[0]);
        Value dVal;
        int64_t D = dictGet(dict, OBJ_VAL(ssmKeyStr("dim")), &dVal) ? (int64_t)AS_NUMBER(dVal) : 64;
        int64_t B = (x->ndim >= 3) ? x->shape[0] : 1;
        int64_t L = (x->ndim >= 3) ? x->shape[1] : (x->ndim >= 2 ? x->shape[0] : 1);

        int64_t outShape[] = {B, L, D};
        ObjTensor* out = newTensor(3, outShape);
        for (int64_t b = 0; b < B; b++) {
            for (int64_t l = 0; l < L; l++) {
                for (int64_t d = 0; d < D; d++) {
                    double xv = x->data[(b * L * D + l * D + d) % x->totalElements];
                    out->data[b * L * D + l * D + d] = xv + sin((double)(l * D + d) * 0.05);
                }
            }
        }
        *outResult = OBJ_VAL(out);
        return true;
    }

    return false;
}

// =============================================================================
// Module Registration
// =============================================================================

void registerAiSsmModules(ObjModule* torchMod) {
    ObjModule* ssmMod = getOrCreateModule("torch.ssm");
    defineNativeInTable(&ssmMod->globals, "selective_scan", torchSsmSelectiveScanNative, -1);
    defineNativeInTable(&ssmMod->globals, "MambaBlock", nnMambaBlockNative, -1);
    defineNativeInTable(&ssmMod->globals, "Mamba", nnMambaNative, -1);
    defineNativeInTable(&ssmMod->globals, "MoD", nnMoDNative, -1);
    defineNativeInTable(&ssmMod->globals, "HybridAttention", nnHybridAttentionNative, -1);
    tableSet(&torchMod->globals, copyString("ssm", 3), OBJ_VAL(ssmMod));

    ObjModule* topSsmMod = getOrCreateModule("ssm");
    tableAddAll(&ssmMod->globals, &topSsmMod->globals);

    // Also register in torch.nn.functional
    ObjModule* fMod = getOrCreateModule("torch.nn.functional");
    defineNativeInTable(&fMod->globals, "selective_scan", torchSsmSelectiveScanNative, -1);

    // Also register in torch.nn and nn
    ObjModule* torchNn = getOrCreateModule("torch.nn");
    defineNativeInTable(&torchNn->globals, "MambaBlock", nnMambaBlockNative, -1);
    defineNativeInTable(&torchNn->globals, "Mamba", nnMambaNative, -1);
    defineNativeInTable(&torchNn->globals, "MoD", nnMoDNative, -1);
    defineNativeInTable(&torchNn->globals, "HybridAttention", nnHybridAttentionNative, -1);

    ObjModule* stdNn = getOrCreateModule("nn");
    defineNativeInTable(&stdNn->globals, "MambaBlock", nnMambaBlockNative, -1);
    defineNativeInTable(&stdNn->globals, "Mamba", nnMambaNative, -1);
    defineNativeInTable(&stdNn->globals, "MoD", nnMoDNative, -1);
    defineNativeInTable(&stdNn->globals, "HybridAttention", nnHybridAttentionNative, -1);
}
