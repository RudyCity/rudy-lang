#include "rudy/ai/ai_dendritic_arch.h"
#include "rudy/ai/ai_dendritic_transformer.h"
#include "rudy/ai/ai_dendritic_lora.h"
#include "rudy/ai/ai_dendritic_plasticity.h"
#include "rudy/ai/ai_dendritic_asm.h"
#include "rudy/ai/ai_quant_stream.h"
#include "rudy/ai/autograd.h"
#include "rudy/ai/torch_ops.h"
#include "rudy/runtime/vm.h"
#include "rudy/core/memory.h"
#include "rudy/stdlib/builtin.h"
#include "rudy/runtime/simd_vector.h"
#include <math.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>

#if ((defined(__AVX2__) || defined(__AVX__)) || (defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))))
#include <immintrin.h>
#define DENDRITIC_HAS_AVX2 1
#endif

// ============================================================================
// Internal Broadcasting & Activation Helpers (Modulo-Free AVX2 SIMD)
// ============================================================================

static ObjTensor* autogradBroadcastMul(ObjTensor* a, ObjTensor* b) {
    if (a == NULL || b == NULL) return NULL;
    int64_t nA = a->totalElements;
    int64_t nB = b->totalElements;
    if (nA >= nB && nB > 0 && (nA % nB == 0)) {
        ObjTensor* out = newTensor(a->ndim, a->shape);
        const double* aData = tensorGetDataOrDequant(a);
        const double* bData = tensorGetDataOrDequant(b);
        int64_t chunks = nA / nB;
        for (int64_t c = 0; c < chunks; c++) {
            const double* aChunk = aData + c * nB;
            double* outChunk = out->data + c * nB;
            int64_t j = 0;
#if defined(DENDRITIC_HAS_AVX2)
            for (; j + 4 <= nB; j += 4) {
                __m256d va = _mm256_loadu_pd(aChunk + j);
                __m256d vb = _mm256_loadu_pd(bData + j);
                _mm256_storeu_pd(outChunk + j, _mm256_mul_pd(va, vb));
            }
#endif
            for (; j < nB; j++) {
                outChunk[j] = aChunk[j] * bData[j];
            }
        }
        if (a->requiresGrad || b->requiresGrad) {
            out->requiresGrad = true;
            out->op = AUTOGRAD_MUL;
            out->prev1 = a;
            out->prev2 = b;
        }
        return out;
    }
    return autogradMul(a, b);
}

static ObjTensor* autogradBroadcastAdd(ObjTensor* a, ObjTensor* b) {
    if (a == NULL || b == NULL) return NULL;
    int64_t nA = a->totalElements;
    int64_t nB = b->totalElements;
    if (nA >= nB && nB > 0 && (nA % nB == 0)) {
        ObjTensor* out = newTensor(a->ndim, a->shape);
        const double* aData = tensorGetDataOrDequant(a);
        const double* bData = tensorGetDataOrDequant(b);
        int64_t chunks = nA / nB;
        for (int64_t c = 0; c < chunks; c++) {
            const double* aChunk = aData + c * nB;
            double* outChunk = out->data + c * nB;
            int64_t j = 0;
#if defined(DENDRITIC_HAS_AVX2)
            for (; j + 4 <= nB; j += 4) {
                __m256d va = _mm256_loadu_pd(aChunk + j);
                __m256d vb = _mm256_loadu_pd(bData + j);
                _mm256_storeu_pd(outChunk + j, _mm256_add_pd(va, vb));
            }
#endif
            for (; j < nB; j++) {
                outChunk[j] = aChunk[j] + bData[j];
            }
        }
        if (a->requiresGrad || b->requiresGrad) {
            out->requiresGrad = true;
            out->op = AUTOGRAD_ADD;
            out->prev1 = a;
            out->prev2 = b;
        }
        return out;
    }
    return autogradAdd(a, b);
}

static ObjTensor* applyDendriticActivation(ObjTensor* z, const char* act) {
    if (strcmp(act, "relu") == 0) {
        return autogradReLU(z);
    } else if (strcmp(act, "tanh") == 0) {
        return autogradTanh(z);
    } else if (strcmp(act, "gelu") == 0) {
        return autogradGELU(z);
    } else { // default "silu"
        ObjTensor* sig = autogradSigmoid(z);
        push(OBJ_VAL(sig));
        ObjTensor* res = autogradMul(z, sig);
        pop();
        return res;
    }
}

// ============================================================================
// 1. nn.DendriticLinear Constructor
// ============================================================================

Value nnDendriticLinearNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_NUMBER(args[0]) || !IS_NUMBER(args[1])) {
        runtimeError("nn.DendriticLinear(in_features, out_features, [num_dendrites=8], [activation='silu'], [bias=True]) requires in_features and out_features.");
        return NONE_VAL;
    }
    int64_t in_features = (int64_t)AS_NUMBER(args[0]);
    int64_t out_features = (int64_t)AS_NUMBER(args[1]);
    int64_t num_dendrites = 8;
    const char* act = "silu";
    bool use_bias = true;

    for (int i = 2; i < argCount; i++) {
        if (IS_NUMBER(args[i])) {
            num_dendrites = (int64_t)AS_NUMBER(args[i]);
        } else if (IS_STRING(args[i])) {
            act = AS_CSTRING(args[i]);
        } else if (IS_BOOL(args[i])) {
            use_bias = AS_BOOL(args[i]);
        }
    }
    if (num_dendrites < 1) num_dendrites = 1;
    if (num_dendrites > 2048) num_dendrites = 2048;

    ObjList* params = newList();
    push(OBJ_VAL(params));

    ObjList* branch_weights = newList();
    push(OBJ_VAL(branch_weights));

    ObjList* branch_biases = use_bias ? newList() : NULL;
    if (branch_biases) push(OBJ_VAL(branch_biases));

    ObjList* soma_weights = newList();
    push(OBJ_VAL(soma_weights));

    double scale = sqrt(2.0 / (double)(in_features > 0 ? in_features : 1));
    int64_t w_shape[] = {in_features, out_features};
    int64_t b_shape[] = {1, out_features};

    for (int64_t k = 0; k < num_dendrites; k++) {
        // Dendritic branch synaptic weights W_k
        ObjTensor* w_k = tensorRandn(2, w_shape);
        push(OBJ_VAL(w_k));
        w_k->requiresGrad = true;
        for (int64_t i = 0; i < w_k->totalElements; i++) {
            w_k->data[i] *= scale;
        }
        listAppend(branch_weights, OBJ_VAL(w_k));
        listAppend(params, OBJ_VAL(w_k));
        pop(); // w_k

        // Dendritic branch bias b_k
        if (use_bias) {
            ObjTensor* b_k = tensorZeros(2, b_shape);
            push(OBJ_VAL(b_k));
            b_k->requiresGrad = true;
            listAppend(branch_biases, OBJ_VAL(b_k));
            listAppend(params, OBJ_VAL(b_k));
            pop(); // b_k
        }

        // Soma branch modulation weight alpha_k
        ObjTensor* alpha_k = tensorOnes(2, b_shape);
        push(OBJ_VAL(alpha_k));
        alpha_k->requiresGrad = true;
        double init_gain = 1.0 / (double)num_dendrites;
        for (int64_t i = 0; i < alpha_k->totalElements; i++) {
            alpha_k->data[i] = init_gain;
        }
        listAppend(soma_weights, OBJ_VAL(alpha_k));
        listAppend(params, OBJ_VAL(alpha_k));
        pop(); // alpha_k
    }

    ObjTensor* soma_bias = NULL;
    if (use_bias) {
        soma_bias = tensorZeros(2, b_shape);
        push(OBJ_VAL(soma_bias));
        soma_bias->requiresGrad = true;
        listAppend(params, OBJ_VAL(soma_bias));
    }

    ObjDict* d = newDict();
    push(OBJ_VAL(d));

    dictSetByCString(d, "type", OBJ_VAL(copyString("DendriticLinear", 15)));
    dictSetByCString(d, "in_features", INT_VAL(in_features));
    dictSetByCString(d, "out_features", INT_VAL(out_features));
    dictSetByCString(d, "num_dendrites", INT_VAL(num_dendrites));
    dictSetByCString(d, "activation", OBJ_VAL(copyString(act, (int)strlen(act))));
    dictSetByCString(d, "branch_weights", OBJ_VAL(branch_weights));
    if (branch_biases != NULL) {
        dictSetByCString(d, "branch_biases", OBJ_VAL(branch_biases));
    }
    dictSetByCString(d, "soma_weights", OBJ_VAL(soma_weights));
    if (soma_bias != NULL) {
        dictSetByCString(d, "soma_bias", OBJ_VAL(soma_bias));
    }
    dictSetByCString(d, "parameters", OBJ_VAL(params));

    pop(); // d
    if (soma_bias != NULL) pop(); // soma_bias
    pop(); // soma_weights
    if (branch_biases) pop(); // branch_biases
    pop(); // branch_weights
    pop(); // params

    return OBJ_VAL(d);
}

// ============================================================================
// 2. nn.MicroNeuronLayer Constructor
// ============================================================================

Value nnMicroNeuronLayerNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_NUMBER(args[0]) || !IS_NUMBER(args[1])) {
        runtimeError("nn.MicroNeuronLayer(in_features, out_features, [micro_dim=16], [bias=True]) requires in_features and out_features.");
        return NONE_VAL;
    }
    int64_t in_features = (int64_t)AS_NUMBER(args[0]);
    int64_t out_features = (int64_t)AS_NUMBER(args[1]);
    int64_t micro_dim = 16;
    bool use_bias = true;

    if (argCount >= 3) {
        if (IS_NUMBER(args[2])) micro_dim = (int64_t)AS_NUMBER(args[2]);
        else if (IS_BOOL(args[2])) use_bias = AS_BOOL(args[2]);
    }
    if (argCount >= 4 && IS_BOOL(args[3])) {
        use_bias = AS_BOOL(args[3]);
    }
    if (micro_dim < 2) micro_dim = 2;

    ObjList* params = newList();
    push(OBJ_VAL(params));

    double scale_in = sqrt(2.0 / (double)(in_features > 0 ? in_features : 1));
    double scale_micro = sqrt(2.0 / (double)(micro_dim > 0 ? micro_dim : 1));

    // W_micro: [in_features, micro_dim]
    int64_t w_micro_shape[] = {in_features, micro_dim};
    ObjTensor* w_micro = tensorRandn(2, w_micro_shape);
    push(OBJ_VAL(w_micro));
    w_micro->requiresGrad = true;
    for (int64_t i = 0; i < w_micro->totalElements; i++) w_micro->data[i] *= scale_in;
    listAppend(params, OBJ_VAL(w_micro));

    // W_gate: [in_features, micro_dim] (dendritic spine / NMDA lateral gating)
    ObjTensor* w_gate = tensorRandn(2, w_micro_shape);
    push(OBJ_VAL(w_gate));
    w_gate->requiresGrad = true;
    for (int64_t i = 0; i < w_gate->totalElements; i++) w_gate->data[i] *= scale_in;
    listAppend(params, OBJ_VAL(w_gate));

    // W_soma: [micro_dim, out_features]
    int64_t w_soma_shape[] = {micro_dim, out_features};
    ObjTensor* w_soma = tensorRandn(2, w_soma_shape);
    push(OBJ_VAL(w_soma));
    w_soma->requiresGrad = true;
    for (int64_t i = 0; i < w_soma->totalElements; i++) w_soma->data[i] *= scale_micro;
    listAppend(params, OBJ_VAL(w_soma));

    ObjTensor* b_micro = NULL;
    ObjTensor* b_soma = NULL;
    if (use_bias) {
        int64_t b_micro_shape[] = {1, micro_dim};
        b_micro = tensorZeros(2, b_micro_shape);
        push(OBJ_VAL(b_micro));
        b_micro->requiresGrad = true;
        listAppend(params, OBJ_VAL(b_micro));

        int64_t b_soma_shape[] = {1, out_features};
        b_soma = tensorZeros(2, b_soma_shape);
        push(OBJ_VAL(b_soma));
        b_soma->requiresGrad = true;
        listAppend(params, OBJ_VAL(b_soma));
    }

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "type", OBJ_VAL(copyString("MicroNeuronLayer", 16)));
    dictSetByCString(d, "in_features", INT_VAL(in_features));
    dictSetByCString(d, "out_features", INT_VAL(out_features));
    dictSetByCString(d, "micro_dim", INT_VAL(micro_dim));
    dictSetByCString(d, "w_micro", OBJ_VAL(w_micro));
    dictSetByCString(d, "w_gate", OBJ_VAL(w_gate));
    dictSetByCString(d, "w_soma", OBJ_VAL(w_soma));
    if (b_micro) dictSetByCString(d, "b_micro", OBJ_VAL(b_micro));
    if (b_soma) dictSetByCString(d, "b_soma", OBJ_VAL(b_soma));
    dictSetByCString(d, "parameters", OBJ_VAL(params));

    pop(); // d
    if (b_soma) pop(); // b_soma
    if (b_micro) pop(); // b_micro
    pop(); // w_soma
    pop(); // w_gate
    pop(); // w_micro
    pop(); // params

    return OBJ_VAL(d);
}

// ============================================================================
// 3. Dynamic Forward Evaluation Dispatch Hook
// ============================================================================

bool nnForwardDendriticArch(const char* typeName, ObjDict* dict, int argCount, Value* args, Value* outResult) {
    if (dict == NULL || argCount < 1 || !IS_TENSOR(args[0])) {
        return false;
    }
    ObjTensor* x = AS_TENSOR(args[0]);

    if (strcmp(typeName, "DendriticLinear") == 0) {
        Value bwVal, swVal, actVal;
        if (!dictGetByCString(dict, "branch_weights", &bwVal) || !IS_LIST(bwVal) ||
            !dictGetByCString(dict, "soma_weights", &swVal) || !IS_LIST(swVal)) {
            return false;
        }
        ObjList* bw = AS_LIST(bwVal);
        ObjList* sw = AS_LIST(swVal);
        const char* act = (dictGetByCString(dict, "activation", &actVal) && IS_STRING(actVal)) ? AS_CSTRING(actVal) : "silu";

        Value bbVal;
        ObjList* bb = (dictGetByCString(dict, "branch_biases", &bbVal) && IS_LIST(bbVal)) ? AS_LIST(bbVal) : NULL;

        Value sbVal;
        ObjTensor* soma_bias = (dictGetByCString(dict, "soma_bias", &sbVal) && IS_TENSOR(sbVal)) ? AS_TENSOR(sbVal) : NULL;

        int num_branches = bw->items.count;
        if (num_branches == 0) {
            *outResult = OBJ_VAL(x);
            return true;
        }

        bool reshape1d = false;
        if (x->ndim == 1) {
            int64_t s2[] = {1, x->shape[0]};
            x = tensorReshape(x, 2, s2);
            push(OBJ_VAL(x));
            reshape1d = true;
        }

        ObjTensor* soma_acc = NULL;

        for (int k = 0; k < num_branches; k++) {
            if (!IS_TENSOR(bw->items.values[k]) || !IS_TENSOR(sw->items.values[k])) continue;
            ObjTensor* w_k = AS_TENSOR(bw->items.values[k]);
            ObjTensor* alpha_k = AS_TENSOR(sw->items.values[k]);

            // Z_k = x * W_k
            ObjTensor* z_k = autogradMatMul(x, w_k);
            if (!z_k) continue;
            push(OBJ_VAL(z_k));

            // Branch bias b_k
            if (bb && k < bb->items.count && IS_TENSOR(bb->items.values[k])) {
                ObjTensor* b_k = AS_TENSOR(bb->items.values[k]);
                ObjTensor* z_b = autogradBroadcastAdd(z_k, b_k);
                pop(); // z_k
                z_k = z_b;
                push(OBJ_VAL(z_k));
            }

            // Local non-linear dendritic activation: D_k = phi(Z_k)
            ObjTensor* d_k = applyDendriticActivation(z_k, act);
            push(OBJ_VAL(d_k));

            // Soma modulation: S_k = D_k * alpha_k
            ObjTensor* s_k = autogradBroadcastMul(d_k, alpha_k);
            push(OBJ_VAL(s_k));

            // Accumulate branch into soma
            if (soma_acc == NULL) {
                soma_acc = s_k;
                pop(); // s_k
                pop(); // d_k
                pop(); // z_k
                push(OBJ_VAL(soma_acc));
            } else {
                ObjTensor* next_acc = autogradAdd(soma_acc, s_k);
                pop(); // s_k
                pop(); // d_k
                pop(); // z_k
                pop(); // soma_acc
                soma_acc = next_acc;
                push(OBJ_VAL(soma_acc));
            }
        }

        if (soma_acc == NULL) {
            if (reshape1d) pop();
            return false;
        }

        // Soma bias
        if (soma_bias != NULL) {
            ObjTensor* biased = autogradBroadcastAdd(soma_acc, soma_bias);
            pop(); // soma_acc
            soma_acc = biased;
            push(OBJ_VAL(soma_acc));
        }

        if (reshape1d) {
            int64_t s1[] = {soma_acc->shape[1]};
            ObjTensor* out1d = tensorReshape(soma_acc, 1, s1);
            pop(); // soma_acc
            pop(); // x reshaped
            *outResult = OBJ_VAL(out1d);
            return true;
        }

        pop(); // soma_acc
        *outResult = OBJ_VAL(soma_acc);
        return true;
    }

    if (strcmp(typeName, "MicroNeuronLayer") == 0) {
        Value wmVal, wgVal, wsVal;
        if (!dictGetByCString(dict, "w_micro", &wmVal) || !IS_TENSOR(wmVal) ||
            !dictGetByCString(dict, "w_gate", &wgVal) || !IS_TENSOR(wgVal) ||
            !dictGetByCString(dict, "w_soma", &wsVal) || !IS_TENSOR(wsVal)) {
            return false;
        }
        ObjTensor* w_micro = AS_TENSOR(wmVal);
        ObjTensor* w_gate = AS_TENSOR(wgVal);
        ObjTensor* w_soma = AS_TENSOR(wsVal);

        Value bmVal, bsVal;
        ObjTensor* b_micro = (dictGetByCString(dict, "b_micro", &bmVal) && IS_TENSOR(bmVal)) ? AS_TENSOR(bmVal) : NULL;
        ObjTensor* b_soma = (dictGetByCString(dict, "b_soma", &bsVal) && IS_TENSOR(bsVal)) ? AS_TENSOR(bsVal) : NULL;

        bool reshape1d = false;
        if (x->ndim == 1) {
            int64_t s2[] = {1, x->shape[0]};
            x = tensorReshape(x, 2, s2);
            push(OBJ_VAL(x));
            reshape1d = true;
        }

        // 1. Micro-expansion: H_micro = silu(x * w_micro + b_micro)
        ObjTensor* z_micro = autogradMatMul(x, w_micro);
        if (!z_micro) { if (reshape1d) pop(); return false; }
        push(OBJ_VAL(z_micro));
        if (b_micro) {
            ObjTensor* zm_b = autogradBroadcastAdd(z_micro, b_micro);
            pop();
            z_micro = zm_b;
            push(OBJ_VAL(z_micro));
        }
        ObjTensor* h_micro = applyDendriticActivation(z_micro, "silu");
        push(OBJ_VAL(h_micro));

        // 2. Dendritic spine gating: G = sigmoid(x * w_gate)
        ObjTensor* z_gate = autogradMatMul(x, w_gate);
        if (!z_gate) { pop(); pop(); if (reshape1d) pop(); return false; }
        push(OBJ_VAL(z_gate));
        ObjTensor* gate = autogradSigmoid(z_gate);
        push(OBJ_VAL(gate));

        // Lateral gated micro representation: H = H_micro * G
        ObjTensor* h = autogradMul(h_micro, gate);
        push(OBJ_VAL(h));

        // 3. Soma integration: Y = H * w_soma + b_soma
        ObjTensor* y = autogradMatMul(h, w_soma);
        push(OBJ_VAL(y));
        if (b_soma) {
            ObjTensor* y_b = autogradBroadcastAdd(y, b_soma);
            pop();
            y = y_b;
            push(OBJ_VAL(y));
        }

        pop(); // y
        pop(); // h
        pop(); // gate
        pop(); // z_gate
        pop(); // h_micro
        pop(); // z_micro

        if (reshape1d) {
            int64_t s1[] = {y->shape[1]};
            ObjTensor* out1d = tensorReshape(y, 1, s1);
            pop(); // x reshaped
            *outResult = OBJ_VAL(out1d);
            return true;
        }

        *outResult = OBJ_VAL(y);
        return true;
    }

    return false;
}

// ============================================================================
// 4. Module Registration Hook
// ============================================================================

void registerDendriticArchModule(ObjModule* torchMod, ObjModule* nnMod) {
    defineNativeInTable(&nnMod->globals, "DendriticLinear", nnDendriticLinearNative, -1);
    defineNativeInTable(&nnMod->globals, "MicroNeuronLayer", nnMicroNeuronLayerNative, -1);

    registerDendriticTransformerModule(torchMod, nnMod);
    registerDendriticLoRAModule(torchMod, nnMod);
    registerDendriticPlasticityModule(torchMod);
    registerDendriticAsmModule(torchMod);
}