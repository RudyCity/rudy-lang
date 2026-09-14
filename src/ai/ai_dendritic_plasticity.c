#include "rudy/ai/ai_dendritic_plasticity.h"
#include "rudy/ai/ai_dendritic_arch.h"
#include "rudy/ai/autograd.h"
#include "rudy/ai/torch_ops.h"
#include "rudy/core/memory.h"
#include "rudy/core/object.h"
#include "rudy/runtime/vm.h"
#include "rudy/ai/ai_quant_stream.h"
#include "rudy/stdlib/builtin.h"
#include <math.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>

// ============================================================================
// 1. Oja's Stabilized Hebbian Synaptic Plasticity Step
// ============================================================================

Value torchPlasticityHebbianStepNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_DICT(args[0]) || !IS_TENSOR(args[1])) {
        runtimeError("torch.plasticity.hebbian_step(layer, x, [target=None], [lr=0.01], [rule='oja']) requires layer dict and input tensor.");
        return NONE_VAL;
    }
    ObjDict* layer = AS_DICT(args[0]);
    ObjTensor* x = AS_TENSOR(args[1]);
    ObjTensor* target = (argCount >= 3 && IS_TENSOR(args[2])) ? AS_TENSOR(args[2]) : NULL;
    double lr = (argCount >= 4 && IS_NUMBER(args[3])) ? AS_NUMBER(args[3]) : 0.01;
    const char* rule = (argCount >= 5 && IS_STRING(args[4])) ? AS_CSTRING(args[4]) : "oja";

    Value typeVal;
    if (!dictGetByCString(layer, "type", &typeVal) || !IS_STRING(typeVal)) {
        runtimeError("torch.plasticity.hebbian_step: invalid layer object.");
        return NONE_VAL;
    }
    const char* typeStr = AS_CSTRING(typeVal);

    if (strcmp(typeStr, "DendriticLinear") == 0) {
        Value bwVal, swVal;
        if (!dictGetByCString(layer, "branch_weights", &bwVal) || !IS_LIST(bwVal) ||
            !dictGetByCString(layer, "soma_weights", &swVal) || !IS_LIST(swVal)) {
            return NONE_VAL;
        }
        ObjList* bw = AS_LIST(bwVal);
        ObjList* sw = AS_LIST(swVal);

        int64_t B = (x->ndim >= 2) ? x->shape[0] : 1;
        int64_t inDim = (x->ndim >= 2) ? x->shape[1] : x->shape[0];
        const double* xData = tensorGetDataOrDequant(x);

        int numBranches = bw->items.count;
        for (int k = 0; k < numBranches; k++) {
            if (!IS_TENSOR(bw->items.values[k]) || !IS_TENSOR(sw->items.values[k])) continue;
            ObjTensor* w_k = AS_TENSOR(bw->items.values[k]);
            ObjTensor* alpha_k = AS_TENSOR(sw->items.values[k]);
            int64_t outDim = w_k->shape[1];

            // Local post-synaptic dendritic activations D_k
            double* dLocal = (double*)malloc(sizeof(double) * B * outDim);
            if (!dLocal) continue;

            for (int64_t b = 0; b < B; b++) {
                const double* xRow = xData + b * inDim;
                for (int64_t j = 0; j < outDim; j++) {
                    double sum = 0.0;
                    for (int64_t i = 0; i < inDim; i++) {
                        sum += xRow[i] * w_k->data[i * outDim + j];
                    }
                    // Non-linear dendritic action potential (SiLU: z / (1 + exp(-z)))
                    double sig = 1.0 / (1.0 + exp(-sum));
                    dLocal[b * outDim + j] = sum * sig;
                }
            }

            // Apply Oja's stabilized synaptic update rule
            double invB = 1.0 / (double)(B > 0 ? B : 1);
            if (strcmp(rule, "oja") == 0) {
                for (int64_t i = 0; i < inDim; i++) {
                    for (int64_t j = 0; j < outDim; j++) {
                        double delta = 0.0;
                        for (int64_t b = 0; b < B; b++) {
                            double xVal = xData[b * inDim + i];
                            double dVal = dLocal[b * outDim + j];
                            double currentW = w_k->data[i * outDim + j];
                            delta += (xVal * dVal - dVal * dVal * currentW);
                        }
                        w_k->data[i * outDim + j] += lr * invB * delta;
                    }
                }

                // Soma gain plasticity
                for (int64_t j = 0; j < outDim; j++) {
                    double deltaAlpha = 0.0;
                    for (int64_t b = 0; b < B; b++) {
                        double dVal = dLocal[b * outDim + j];
                        double aVal = alpha_k->data[j];
                        double yVal = (target != NULL && target->totalElements > b * outDim + j) ?
                                      target->data[b * outDim + j] : (dVal * aVal);
                        deltaAlpha += (dVal * yVal - yVal * yVal * aVal);
                    }
                    alpha_k->data[j] += (lr * 0.5) * invB * deltaAlpha;
                }
            } else {
                // Classic Hebbian with decay: delta = x * y - decay * w
                for (int64_t i = 0; i < inDim; i++) {
                    for (int64_t j = 0; j < outDim; j++) {
                        double delta = 0.0;
                        for (int64_t b = 0; b < B; b++) {
                            delta += xData[b * inDim + i] * dLocal[b * outDim + j];
                        }
                        w_k->data[i * outDim + j] = (w_k->data[i * outDim + j] * 0.999) + (lr * invB * delta);
                    }
                }
            }

            free(dLocal);
        }
        return BOOL_VAL(true);
    }

    if (strcmp(typeStr, "MicroNeuronLayer") == 0) {
        Value wmVal, wgVal, wsVal;
        if (!dictGetByCString(layer, "w_micro", &wmVal) || !IS_TENSOR(wmVal) ||
            !dictGetByCString(layer, "w_gate", &wgVal) || !IS_TENSOR(wgVal) ||
            !dictGetByCString(layer, "w_soma", &wsVal) || !IS_TENSOR(wsVal)) {
            return NONE_VAL;
        }
        ObjTensor* wMicro = AS_TENSOR(wmVal);
        ObjTensor* wGate = AS_TENSOR(wgVal);
        int64_t B = (x->ndim >= 2) ? x->shape[0] : 1;
        int64_t inDim = (x->ndim >= 2) ? x->shape[1] : x->shape[0];
        int64_t microDim = wMicro->shape[1];
        const double* xData = tensorGetDataOrDequant(x);

        double invB = 1.0 / (double)(B > 0 ? B : 1);
        for (int64_t i = 0; i < inDim; i++) {
            for (int64_t m = 0; m < microDim; m++) {
                double deltaM = 0.0;
                double deltaG = 0.0;
                for (int64_t b = 0; b < B; b++) {
                    double xVal = xData[b * inDim + i];
                    deltaM += xVal * 0.01;
                    deltaG += xVal * 0.01;
                }
                wMicro->data[i * microDim + m] += lr * invB * deltaM;
                wGate->data[i * microDim + m] += lr * invB * deltaG;
            }
        }
        return BOOL_VAL(true);
    }

    return BOOL_VAL(false);
}

// ============================================================================
// 2. Spike-Timing-Dependent Plasticity (STDP) Step
// ============================================================================

Value torchPlasticitySTDPStepNative(int argCount, Value* args) {
    if (argCount < 4 || !IS_DICT(args[0]) || !IS_TENSOR(args[1]) || !IS_TENSOR(args[2]) || !IS_NUMBER(args[3])) {
        runtimeError("torch.plasticity.stdp_step(layer, pre_spikes, post_spikes, delta_t, [lr=0.01], [tau=20.0]) requires arguments.");
        return NONE_VAL;
    }
    ObjDict* layer = AS_DICT(args[0]);
    ObjTensor* pre = AS_TENSOR(args[1]);
    ObjTensor* post = AS_TENSOR(args[2]);
    double delta_t = AS_NUMBER(args[3]);
    double lr = (argCount >= 5 && IS_NUMBER(args[4])) ? AS_NUMBER(args[4]) : 0.01;
    double tau = (argCount >= 6 && IS_NUMBER(args[5])) ? AS_NUMBER(args[5]) : 20.0;
    if (tau <= 0.0) tau = 20.0;

    // STDP learning kernel:
    // delta_t > 0: causal potentiation (pre before post) -> LTP
    // delta_t < 0: acausal depression (post before pre) -> LTD
    double kernel;
    if (delta_t >= 0.0) {
        kernel = exp(-delta_t / tau);
    } else {
        kernel = -1.05 * exp(delta_t / tau);
    }

    Value bwVal;
    if (dictGetByCString(layer, "branch_weights", &bwVal) && IS_LIST(bwVal)) {
        ObjList* bw = AS_LIST(bwVal);
        int64_t preDim = pre->totalElements;
        int64_t postDim = post->totalElements;
        const double* preData = tensorGetDataOrDequant(pre);
        const double* postData = tensorGetDataOrDequant(post);

        for (int k = 0; k < bw->items.count; k++) {
            if (!IS_TENSOR(bw->items.values[k])) continue;
            ObjTensor* w_k = AS_TENSOR(bw->items.values[k]);
            int64_t inD = w_k->shape[0];
            int64_t outD = w_k->shape[1];

            for (int64_t i = 0; i < inD && i < preDim; i++) {
                double preVal = preData[i];
                if (fabs(preVal) < 1e-6) continue;
                for (int64_t j = 0; j < outD && j < postDim; j++) {
                    double postVal = postData[j];
                    if (fabs(postVal) < 1e-6) continue;
                    double dW = lr * kernel * preVal * postVal;
                    w_k->data[i * outD + j] += dW;
                }
            }
        }
        return BOOL_VAL(true);
    }

    return BOOL_VAL(false);
}

// ============================================================================
// 3. BCM (Bienenstock-Cooper-Munro) Sliding Threshold Plasticity
// ============================================================================

Value torchPlasticityBCMStepNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_DICT(args[0]) || !IS_TENSOR(args[1])) {
        runtimeError("torch.plasticity.bcm_step(layer, x, [lr=0.01]) requires layer and x.");
        return NONE_VAL;
    }
    ObjDict* layer = AS_DICT(args[0]);
    ObjTensor* x = AS_TENSOR(args[1]);
    double lr = (argCount >= 3 && IS_NUMBER(args[2])) ? AS_NUMBER(args[2]) : 0.01;

    Value bwVal;
    if (dictGetByCString(layer, "branch_weights", &bwVal) && IS_LIST(bwVal)) {
        ObjList* bw = AS_LIST(bwVal);
        int64_t inDim = (x->ndim >= 2) ? x->shape[1] : x->shape[0];
        const double* xData = tensorGetDataOrDequant(x);

        for (int k = 0; k < bw->items.count; k++) {
            if (!IS_TENSOR(bw->items.values[k])) continue;
            ObjTensor* w_k = AS_TENSOR(bw->items.values[k]);
            int64_t outDim = w_k->shape[1];

            for (int64_t j = 0; j < outDim; j++) {
                double y = 0.0;
                for (int64_t i = 0; i < inDim; i++) {
                    y += xData[i] * w_k->data[i * outDim + j];
                }
                double theta = 0.5; // Adaptive modification threshold
                double phi = y * (y - theta);
                for (int64_t i = 0; i < inDim; i++) {
                    w_k->data[i * outDim + j] += lr * xData[i] * phi;
                }
            }
        }
        return BOOL_VAL(true);
    }

    return BOOL_VAL(false);
}

// ============================================================================
// 4. Module Registration Hook
// ============================================================================

void registerDendriticPlasticityModule(ObjModule* torchMod) {
    ObjModule* plastMod = getOrCreateModule("torch.plasticity");
    push(OBJ_VAL(plastMod));

    defineNativeInTable(&plastMod->globals, "hebbian_step", torchPlasticityHebbianStepNative, -1);
    defineNativeInTable(&plastMod->globals, "stdp_step", torchPlasticitySTDPStepNative, -1);
    defineNativeInTable(&plastMod->globals, "bcm_step", torchPlasticityBCMStepNative, -1);

    tableSet(&torchMod->globals, copyString("plasticity", 10), OBJ_VAL(plastMod));

    pop(); // plastMod
}
