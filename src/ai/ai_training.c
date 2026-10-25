#include "rudy/ai/ai_training.h"
#include "rudy/ai/autograd.h"
#include "rudy/core/memory.h"
#include "rudy/core/table.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"
#include "rudy/ai/nn.h"
#include "rudy/ai/nn_extra.h"
#include "rudy/ai/ai_device.h"
#include "rudy/ai/ai_quant_stream.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define kStr copyCString

// ============================================================================
// 1. Model Lifecycle & Recursive Parameter Management
// ============================================================================

Value modelSetTraining(ObjDict* model, bool isTraining) {
    if (model == NULL) return NONE_VAL;
    dictSet(model, OBJ_VAL(kStr("training")), BOOL_VAL(isTraining));

    Value layersVal;
    if (dictGetByCString(model, "layers", &layersVal) && IS_LIST(layersVal)) {
        ObjList* layers = AS_LIST(layersVal);
        for (int i = 0; i < layers->items.count; i++) {
            if (IS_DICT(layers->items.values[i])) {
                modelSetTraining(AS_DICT(layers->items.values[i]), isTraining);
            }
        }
    }
    return OBJ_VAL(model);
}

Value modelToDevice(ObjDict* model, Value deviceVal) {
    if (model == NULL) return NONE_VAL;

    bool targetGpu = false;
    const char* devStr = "cpu";

    if (IS_STRING(deviceVal)) {
        devStr = AS_CSTRING(deviceVal);
        if (strstr(devStr, "cuda") || strstr(devStr, "gpu")) targetGpu = true;
    } else if (IS_DICT(deviceVal)) {
        Value dtVal;
        if (dictGetByCString(AS_DICT(deviceVal), "device_type", &dtVal) && IS_STRING(dtVal)) {
            devStr = AS_CSTRING(dtVal);
            if (strstr(devStr, "cuda") || strstr(devStr, "gpu")) targetGpu = true;
        }
    }

    dictSetByCString(model, "device", OBJ_VAL(kStr(targetGpu ? "cuda:0" : "cpu")));

    Value layersVal;
    if (dictGetByCString(model, "layers", &layersVal) && IS_LIST(layersVal)) {
        ObjList* layers = AS_LIST(layersVal);
        for (int i = 0; i < layers->items.count; i++) {
            if (IS_DICT(layers->items.values[i])) {
                modelToDevice(AS_DICT(layers->items.values[i]), deviceVal);
            }
        }
    }

    Value paramsVal;
    if (dictGetByCString(model, "parameters", &paramsVal) && IS_LIST(paramsVal)) {
        ObjList* params = AS_LIST(paramsVal);
        for (int i = 0; i < params->items.count; i++) {
            if (IS_TENSOR(params->items.values[i])) {
                ObjTensor* t = AS_TENSOR(params->items.values[i]);
                if (targetGpu) {
                    tensorToGpu(t);
                } else {
                    tensorToCpu(t);
                }
            }
        }
    }

    return OBJ_VAL(model);
}

ObjList* modelCollectParameters(ObjDict* model) {
    if (model == NULL) return newList();
    Value wVal, bVal;
    bool hasWeight = dictGetByCString(model, "weight", &wVal) && IS_TENSOR(wVal);
    bool hasBias = dictGetByCString(model, "bias", &bVal) && IS_TENSOR(bVal);
    if (hasWeight || hasBias) {
        ObjList* list = newList();
        push(OBJ_VAL(list));
        if (hasWeight) listAppend(list, wVal);
        if (hasBias) listAppend(list, bVal);
        dictSetByCString(model, "parameters", OBJ_VAL(list));
        pop();
        return list;
    }
    Value pVal;
    if (dictGetByCString(model, "parameters", &pVal) && IS_LIST(pVal)) {
        return AS_LIST(pVal);
    }
    return newList();
}

void modelZeroGrad(ObjDict* model) {
    if (model == NULL) return;
    ObjList* params = modelCollectParameters(model);
    for (int i = 0; i < params->items.count; i++) {
        if (IS_TENSOR(params->items.values[i])) {
            autogradZeroGrad(AS_TENSOR(params->items.values[i]));
        }
    }
}

Value modelStateDict(ObjDict* model) {
    if (model == NULL) return NONE_VAL;
    ObjDict* sd = newDict();
    push(OBJ_VAL(sd));

    Value layersVal;
    if (dictGetByCString(model, "layers", &layersVal) && IS_LIST(layersVal)) {
        ObjList* layers = AS_LIST(layersVal);
        for (int i = 0; i < layers->items.count; i++) {
            if (IS_DICT(layers->items.values[i])) {
                ObjDict* layer = AS_DICT(layers->items.values[i]);
                Value wVal, bVal;
                char keyName[64];
                if (dictGetByCString(layer, "weight", &wVal) && IS_TENSOR(wVal)) {
                    snprintf(keyName, sizeof(keyName), "%d.weight", i);
                    {   /* KI-27 (T31): key-first rooting, variable key */
                        ObjString* kn = kStr(keyName);
                        push(OBJ_VAL(kn));
                        Value tv = OBJ_VAL(tensorClone(AS_TENSOR(wVal)));
                        push(tv);
                        dictSet(sd, OBJ_VAL(kn), tv);
                        pop();
                        pop();
                    }
                }
                if (dictGetByCString(layer, "bias", &bVal) && IS_TENSOR(bVal)) {
                    snprintf(keyName, sizeof(keyName), "%d.bias", i);
                    {   /* KI-27 (T31): key-first rooting, variable key */
                        ObjString* kn = kStr(keyName);
                        push(OBJ_VAL(kn));
                        Value tv = OBJ_VAL(tensorClone(AS_TENSOR(bVal)));
                        push(tv);
                        dictSet(sd, OBJ_VAL(kn), tv);
                        pop();
                        pop();
                    }
                }
            }
        }
    } else {
        Value wVal, bVal;
        if (dictGetByCString(model, "weight", &wVal) && IS_TENSOR(wVal)) {
            dictSetByCString(sd, "weight", OBJ_VAL(tensorClone(AS_TENSOR(wVal))));
        }
        if (dictGetByCString(model, "bias", &bVal) && IS_TENSOR(bVal)) {
            dictSetByCString(sd, "bias", OBJ_VAL(tensorClone(AS_TENSOR(bVal))));
        }
    }

    pop();
    return OBJ_VAL(sd);
}

Value modelLoadStateDict(ObjDict* model, ObjDict* stateDict) {
    if (model == NULL || stateDict == NULL) return NONE_VAL;

    Value layersVal;
    if (dictGetByCString(model, "layers", &layersVal) && IS_LIST(layersVal)) {
        ObjList* layers = AS_LIST(layersVal);
        for (int i = 0; i < layers->items.count; i++) {
            if (IS_DICT(layers->items.values[i])) {
                ObjDict* layer = AS_DICT(layers->items.values[i]);
                char keyName[64];
                Value srcVal;

                snprintf(keyName, sizeof(keyName), "%d.weight", i);
                if (dictGetByCString(stateDict, keyName, &srcVal) && IS_TENSOR(srcVal)) {
                    Value dstVal;
                    if (dictGetByCString(layer, "weight", &dstVal) && IS_TENSOR(dstVal)) {
                        ObjTensor* src = AS_TENSOR(srcVal);
                        ObjTensor* dst = AS_TENSOR(dstVal);
                        int64_t n = src->totalElements < dst->totalElements ? src->totalElements : dst->totalElements;
                        for (int64_t k = 0; k < n; k++) dst->data[k] = src->data[k];
                    }
                }

                snprintf(keyName, sizeof(keyName), "%d.bias", i);
                if (dictGetByCString(stateDict, keyName, &srcVal) && IS_TENSOR(srcVal)) {
                    Value dstVal;
                    if (dictGetByCString(layer, "bias", &dstVal) && IS_TENSOR(dstVal)) {
                        ObjTensor* src = AS_TENSOR(srcVal);
                        ObjTensor* dst = AS_TENSOR(dstVal);
                        int64_t n = src->totalElements < dst->totalElements ? src->totalElements : dst->totalElements;
                        for (int64_t k = 0; k < n; k++) dst->data[k] = src->data[k];
                    }
                }
            }
        }
    } else {
        Value srcVal, dstVal;
        if (dictGetByCString(stateDict, "weight", &srcVal) && IS_TENSOR(srcVal) &&
            dictGetByCString(model, "weight", &dstVal) && IS_TENSOR(dstVal)) {
            ObjTensor* src = AS_TENSOR(srcVal);
            ObjTensor* dst = AS_TENSOR(dstVal);
            int64_t n = src->totalElements < dst->totalElements ? src->totalElements : dst->totalElements;
            for (int64_t k = 0; k < n; k++) dst->data[k] = src->data[k];
        }
        if (dictGetByCString(stateDict, "bias", &srcVal) && IS_TENSOR(srcVal) &&
            dictGetByCString(model, "bias", &dstVal) && IS_TENSOR(dstVal)) {
            ObjTensor* src = AS_TENSOR(srcVal);
            ObjTensor* dst = AS_TENSOR(dstVal);
            int64_t n = src->totalElements < dst->totalElements ? src->totalElements : dst->totalElements;
            for (int64_t k = 0; k < n; k++) dst->data[k] = src->data[k];
        }
    }

    return OBJ_VAL(model);
}

// ============================================================================
// 2. Additional Neural Network Layers & Losses
// ============================================================================

Value nnBatchNorm1dNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_NUMBER(args[0])) {
        runtimeError("nn.BatchNorm1d(num_features, [eps=1e-5, momentum=0.1]) requires num_features.");
        return NONE_VAL;
    }
    int64_t numFeatures = (int64_t)AS_NUMBER(args[0]);
    double eps = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 1e-5;
    double momentum = (argCount >= 3 && IS_NUMBER(args[2])) ? AS_NUMBER(args[2]) : 0.1;

    int64_t shape[] = {numFeatures};
    /* KI-27 (T31): root each fresh tensor across the later allocations
     * (stress-GC evidence: model suite crashed here in T30). */
    ObjTensor* weight = tensorOnes(1, shape);
    push(OBJ_VAL(weight));
    weight->requiresGrad = true;
    ObjTensor* bias = tensorZeros(1, shape);
    push(OBJ_VAL(bias));
    bias->requiresGrad = true;

    ObjTensor* runningMean = tensorZeros(1, shape);
    push(OBJ_VAL(runningMean));
    ObjTensor* runningVar = tensorOnes(1, shape);
    push(OBJ_VAL(runningVar));

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "type", OBJ_VAL(kStr("BatchNorm1d")));
    dictSet(d, OBJ_VAL(kStr("num_features")), INT_VAL(numFeatures));
    dictSet(d, OBJ_VAL(kStr("eps")), FLOAT_VAL(eps));
    dictSet(d, OBJ_VAL(kStr("momentum")), FLOAT_VAL(momentum));
    dictSet(d, OBJ_VAL(kStr("training")), BOOL_VAL(true));
    dictSet(d, OBJ_VAL(kStr("weight")), OBJ_VAL(weight));
    dictSet(d, OBJ_VAL(kStr("bias")), OBJ_VAL(bias));
    dictSet(d, OBJ_VAL(kStr("running_mean")), OBJ_VAL(runningMean));
    dictSet(d, OBJ_VAL(kStr("running_var")), OBJ_VAL(runningVar));

    ObjList* p = newList();
    push(OBJ_VAL(p));
    listAppend(p, OBJ_VAL(weight));
    listAppend(p, OBJ_VAL(bias));
    dictSet(d, OBJ_VAL(kStr("parameters")), OBJ_VAL(p));
    pop(); // p
    pop(); // d
    pop(); /* KI-27 (T31): runningVar */
    pop(); /* KI-27 (T31): runningMean */
    pop(); /* KI-27 (T31): bias */
    pop(); /* KI-27 (T31): weight */
    return OBJ_VAL(d);
}

Value nnIdentityNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "type", OBJ_VAL(kStr("Identity")));
    dictSetByCString(d, "parameters", OBJ_VAL(newList()));
    pop();
    return OBJ_VAL(d);
}

Value nnSmoothL1LossNative(int argCount, Value* args) {
    if (argCount < 2) {
        double beta = (argCount >= 1 && IS_NUMBER(args[0])) ? AS_NUMBER(args[0]) : 1.0;
        ObjDict* d = newDict();
        push(OBJ_VAL(d));
        dictSetByCString(d, "type", OBJ_VAL(kStr("SmoothL1Loss")));
        dictSet(d, OBJ_VAL(kStr("beta")), FLOAT_VAL(beta));
        return pop();
    }
    if (!IS_TENSOR(args[0]) || !IS_TENSOR(args[1])) {
        runtimeError("nn.smooth_l1_loss(pred, target, [beta=1.0]) requires 2 tensors.");
        return NONE_VAL;
    }
    double beta = (argCount >= 3 && IS_NUMBER(args[2])) ? AS_NUMBER(args[2]) : 1.0;
    return OBJ_VAL(autogradSmoothL1Loss(AS_TENSOR(args[0]), AS_TENSOR(args[1]), beta));
}

Value nnKLDivLossNative(int argCount, Value* args) {
    if (argCount < 2) {
        const char* red = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "mean";
        ObjDict* d = newDict();
        push(OBJ_VAL(d));
        dictSetByCString(d, "type", OBJ_VAL(kStr("KLDivLoss")));
        dictSetByCString(d, "reduction", OBJ_VAL(copyCString(red)));
        return pop();
    }
    if (!IS_TENSOR(args[0]) || !IS_TENSOR(args[1])) {
        runtimeError("nn.kl_div(pred, target, [reduction='mean']) requires 2 tensors.");
        return NONE_VAL;
    }
    const char* red = (argCount >= 3 && IS_STRING(args[2])) ? AS_CSTRING(args[2]) : "mean";
    return OBJ_VAL(autogradKLDivLoss(AS_TENSOR(args[0]), AS_TENSOR(args[1]), red));
}

bool nnForwardTrainingLayers(const char* typeName, ObjDict* dict, int argCount, Value* args, Value* outResult) {
    if (strcmp(typeName, "Identity") == 0) {
        *outResult = argCount > 0 ? args[0] : NONE_VAL;
        return true;
    }

    if (strcmp(typeName, "Dropout") == 0) {
        if (argCount < 1 || !IS_TENSOR(args[0])) {
            *outResult = argCount > 0 ? args[0] : NONE_VAL;
            return true;
        }
        ObjTensor* inT = AS_TENSOR(args[0]);
        Value trVal;
        bool isTraining = true;
        if (dictGetByCString(dict, "training", &trVal) && IS_BOOL(trVal)) {
            isTraining = AS_BOOL(trVal);
        }
        if (!isTraining) {
            *outResult = OBJ_VAL(inT);
            return true;
        }

        Value pVal;
        double p = (dictGetByCString(dict, "p", &pVal) && IS_NUMBER(pVal)) ? AS_NUMBER(pVal) : 0.5;
        if (p <= 0.0) {
            *outResult = OBJ_VAL(inT);
            return true;
        }
        if (p >= 1.0) p = 0.999;

        double scale = 1.0 / (1.0 - p);
        ObjTensor* out = newTensor(inT->ndim, inT->shape);
        push(OBJ_VAL(out)); /* KI-27 (T31): Dropout out */
        for (int64_t i = 0; i < inT->totalElements; i++) {
            double r = (double)rand() / (double)RAND_MAX;
            out->data[i] = (r >= p) ? (inT->data[i] * scale) : 0.0;
        }
        if (inT->requiresGrad) {
            out->requiresGrad = true;
            out->op = AUTOGRAD_RELU;
            out->prev1 = inT;
        }
        if (inT->onGpu) tensorToGpu(out);
        *outResult = OBJ_VAL(out);
        pop(); /* KI-27 (T31): Dropout out */
        return true;
    }

    if (strcmp(typeName, "BatchNorm1d") == 0) {
        if (argCount < 1 || !IS_TENSOR(args[0])) {
            *outResult = argCount > 0 ? args[0] : NONE_VAL;
            return true;
        }
        ObjTensor* x = AS_TENSOR(args[0]);
        if (x->ndim != 2) {
            *outResult = OBJ_VAL(x);
            return true;
        }
        int64_t B = x->shape[0];
        int64_t D = x->shape[1];

        Value wVal, bVal, rmVal, rvVal, trVal, epsVal, momVal;
        dictGetByCString(dict, "weight", &wVal);
        dictGetByCString(dict, "bias", &bVal);
        dictGetByCString(dict, "running_mean", &rmVal);
        dictGetByCString(dict, "running_var", &rvVal);
        bool isTrain = (!dictGetByCString(dict, "training", &trVal) || !IS_BOOL(trVal) || AS_BOOL(trVal));
        double eps = (dictGetByCString(dict, "eps", &epsVal) && IS_NUMBER(epsVal)) ? AS_NUMBER(epsVal) : 1e-5;
        double momentum = (dictGetByCString(dict, "momentum", &momVal) && IS_NUMBER(momVal)) ? AS_NUMBER(momVal) : 0.1;

        ObjTensor* gamma = IS_TENSOR(wVal) ? AS_TENSOR(wVal) : NULL;
        ObjTensor* beta = IS_TENSOR(bVal) ? AS_TENSOR(bVal) : NULL;
        ObjTensor* rMean = IS_TENSOR(rmVal) ? AS_TENSOR(rmVal) : NULL;
        ObjTensor* rVar = IS_TENSOR(rvVal) ? AS_TENSOR(rvVal) : NULL;

        const double* gammaData = gamma ? tensorGetDataOrDequant(gamma) : NULL;
        const double* betaData = beta ? tensorGetDataOrDequant(beta) : NULL;
        const double* rMeanData = rMean ? tensorGetDataOrDequant(rMean) : NULL;
        const double* rVarData = rVar ? tensorGetDataOrDequant(rVar) : NULL;

        ObjTensor* out = newTensor(2, x->shape);
        push(OBJ_VAL(out)); /* KI-27 (T31): BatchNorm1d fwd out */

        for (int64_t c = 0; c < D; c++) {
            double mean = 0.0, var = 1.0;
            if (isTrain && B > 0) {
                double sum = 0.0;
                for (int64_t b = 0; b < B; b++) sum += x->data[b * D + c];
                mean = sum / (double)B;
                double varSum = 0.0;
                for (int64_t b = 0; b < B; b++) {
                    double diff = x->data[b * D + c] - mean;
                    varSum += diff * diff;
                }
                var = varSum / (double)B;

                if (rMean && rMean->data && rVar && rVar->data) {
                    rMean->data[c] = (1.0 - momentum) * rMean->data[c] + momentum * mean;
                    rVar->data[c]  = (1.0 - momentum) * rVar->data[c]  + momentum * var;
                }
            } else if (rMeanData && rVarData) {
                mean = rMeanData[c];
                var = rVarData[c];
            }

            double invStd = 1.0 / sqrt(var + eps);
            double g = (gammaData && c < gamma->totalElements) ? gammaData[c] : 1.0;
            double b_val = (betaData && c < beta->totalElements) ? betaData[c] : 0.0;

            for (int64_t b = 0; b < B; b++) {
                double x_hat = (x->data[b * D + c] - mean) * invStd;
                out->data[b * D + c] = g * x_hat + b_val;
            }
        }

        if (x->requiresGrad) {
            out->requiresGrad = true;
            out->op = AUTOGRAD_ADD;
            out->prev1 = x;
        }
        if (x->onGpu) tensorToGpu(out);
        *outResult = OBJ_VAL(out);
        pop(); /* KI-27 (T31): BatchNorm1d fwd out */
        return true;
    }

    if (strcmp(typeName, "SmoothL1Loss") == 0 && argCount >= 2) {
        *outResult = nnSmoothL1LossNative(argCount, args);
        return true;
    }

    if (strcmp(typeName, "KLDivLoss") == 0 && argCount >= 2) {
        *outResult = nnKLDivLossNative(argCount, args);
        return true;
    }

    return false;
}

// ============================================================================
// 3. Gradient Clipping (torch.nn.utils.clip_grad_norm_)
// ============================================================================

Value torchClipGradNormNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_NUMBER(args[1])) {
        runtimeError("clip_grad_norm_(parameters, max_norm, [norm_type=2.0]) requires parameters and max_norm.");
        return FLOAT_VAL(0.0);
    }
    double maxNorm = AS_NUMBER(args[1]);
    if (maxNorm <= 0.0) return FLOAT_VAL(0.0);

    ObjList* paramList = NULL;
    if (IS_LIST(args[0])) {
        paramList = AS_LIST(args[0]);
    } else if (IS_DICT(args[0])) {
        paramList = modelCollectParameters(AS_DICT(args[0]));
    } else {
        runtimeError("clip_grad_norm_ expects a list of parameters or model dictionary.");
        return FLOAT_VAL(0.0);
    }

    double totalNormSq = 0.0;
    for (int i = 0; i < paramList->items.count; i++) {
        if (IS_TENSOR(paramList->items.values[i])) {
            ObjTensor* p = AS_TENSOR(paramList->items.values[i]);
            if (p->grad != NULL) {
                for (int64_t k = 0; k < p->totalElements; k++) {
                    double g = p->grad->data[k];
                    totalNormSq += g * g;
                }
            }
        }
    }

    double totalNorm = sqrt(totalNormSq);
    if (totalNorm > maxNorm) {
        double clipCoef = maxNorm / (totalNorm + 1e-6);
        for (int i = 0; i < paramList->items.count; i++) {
            if (IS_TENSOR(paramList->items.values[i])) {
                ObjTensor* p = AS_TENSOR(paramList->items.values[i]);
                if (p->grad != NULL) {
                    for (int64_t k = 0; k < p->totalElements; k++) {
                        p->grad->data[k] *= clipCoef;
                    }
                }
            }
        }
    }

    return FLOAT_VAL(totalNorm);
}

Value torchClipGradValueNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_NUMBER(args[1])) {
        runtimeError("clip_grad_value_(parameters, clip_value) requires parameter list and clip_value.");
        return NONE_VAL;
    }
    double clipVal = fabs(AS_NUMBER(args[1]));
    ObjList* paramList = NULL;
    if (IS_LIST(args[0])) {
        paramList = AS_LIST(args[0]);
    } else if (IS_DICT(args[0])) {
        paramList = modelCollectParameters(AS_DICT(args[0]));
    } else {
        runtimeError("clip_grad_value_ expects a list of parameters or model dictionary.");
        return NONE_VAL;
    }

    for (int i = 0; i < paramList->items.count; i++) {
        if (IS_TENSOR(paramList->items.values[i])) {
            ObjTensor* p = AS_TENSOR(paramList->items.values[i]);
            if (p->grad != NULL) {
                for (int64_t k = 0; k < p->totalElements; k++) {
                    if (p->grad->data[k] > clipVal) p->grad->data[k] = clipVal;
                    else if (p->grad->data[k] < -clipVal) p->grad->data[k] = -clipVal;
                }
            }
        }
    }
    return NONE_VAL;
}

// ============================================================================
// 4. Modern Optimizers: Lion (Google Brain), Adagrad & Adafactor
// ============================================================================

Value optimLionNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) {
        runtimeError("optim.Lion(params, [lr=1e-4, beta1=0.9, beta2=0.99, weight_decay=0.0]) requires params list.");
        return NONE_VAL;
    }
    ObjList* params = AS_LIST(args[0]);
    double lr = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 1e-4;
    double b1 = (argCount >= 3 && IS_NUMBER(args[2])) ? AS_NUMBER(args[2]) : 0.9;
    double b2 = (argCount >= 4 && IS_NUMBER(args[3])) ? AS_NUMBER(args[3]) : 0.99;
    double wd = (argCount >= 5 && IS_NUMBER(args[4])) ? AS_NUMBER(args[4]) : 0.0;

    ObjList* mList = newList();
    push(OBJ_VAL(mList));
    for (int i = 0; i < params->items.count; i++) {
        if (IS_TENSOR(params->items.values[i])) {
            ObjTensor* p = AS_TENSOR(params->items.values[i]);
            listAppend(mList, OBJ_VAL(tensorZeros(p->ndim, p->shape)));
        }
    }

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "type", OBJ_VAL(kStr("Lion")));
    dictSet(d, OBJ_VAL(kStr("parameters")), OBJ_VAL(params));
    dictSet(d, OBJ_VAL(kStr("lr")), FLOAT_VAL(lr));
    dictSet(d, OBJ_VAL(kStr("beta1")), FLOAT_VAL(b1));
    dictSet(d, OBJ_VAL(kStr("beta2")), FLOAT_VAL(b2));
    dictSet(d, OBJ_VAL(kStr("weight_decay")), FLOAT_VAL(wd));
    dictSet(d, OBJ_VAL(kStr("m")), OBJ_VAL(mList));

    pop(); // d
    pop(); // mList
    return OBJ_VAL(d);
}

Value optimAdagradNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) {
        runtimeError("optim.Adagrad(params, [lr=0.01, lr_decay=0.0, weight_decay=0.0, eps=1e-10]) requires params list.");
        return NONE_VAL;
    }
    ObjList* params = AS_LIST(args[0]);
    double lr = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 0.01;
    double wd = (argCount >= 3 && IS_NUMBER(args[2])) ? AS_NUMBER(args[2]) : 0.0;
    double eps = (argCount >= 4 && IS_NUMBER(args[3])) ? AS_NUMBER(args[3]) : 1e-10;

    ObjList* accList = newList();
    push(OBJ_VAL(accList));
    for (int i = 0; i < params->items.count; i++) {
        if (IS_TENSOR(params->items.values[i])) {
            ObjTensor* p = AS_TENSOR(params->items.values[i]);
            listAppend(accList, OBJ_VAL(tensorZeros(p->ndim, p->shape)));
        }
    }

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "type", OBJ_VAL(kStr("Adagrad")));
    dictSet(d, OBJ_VAL(kStr("parameters")), OBJ_VAL(params));
    dictSet(d, OBJ_VAL(kStr("lr")), FLOAT_VAL(lr));
    dictSet(d, OBJ_VAL(kStr("weight_decay")), FLOAT_VAL(wd));
    dictSet(d, OBJ_VAL(kStr("eps")), FLOAT_VAL(eps));
    dictSet(d, OBJ_VAL(kStr("acc")), OBJ_VAL(accList));

    pop(); // d
    pop(); // accList
    return OBJ_VAL(d);
}

Value optimAdafactorNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) {
        runtimeError("optim.Adafactor(params, [lr=1e-3, eps1=1e-30, eps2=1e-3, clip_threshold=1.0, decay_rate=-0.8, weight_decay=0.0]) requires params list.");
        return NONE_VAL;
    }
    ObjList* params = AS_LIST(args[0]);
    double lr = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 1e-3;
    double eps1 = (argCount >= 3 && IS_NUMBER(args[2])) ? AS_NUMBER(args[2]) : 1e-30;
    double eps2 = (argCount >= 4 && IS_NUMBER(args[3])) ? AS_NUMBER(args[3]) : 1e-3;
    double clip_th = (argCount >= 5 && IS_NUMBER(args[4])) ? AS_NUMBER(args[4]) : 1.0;
    double decay_rate = (argCount >= 6 && IS_NUMBER(args[5])) ? AS_NUMBER(args[5]) : -0.8;
    double wd = (argCount >= 7 && IS_NUMBER(args[6])) ? AS_NUMBER(args[6]) : 0.0;

    ObjList* expAvgSqList = newList();
    push(OBJ_VAL(expAvgSqList));
    for (int i = 0; i < params->items.count; i++) {
        if (IS_TENSOR(params->items.values[i])) {
            ObjTensor* p = AS_TENSOR(params->items.values[i]);
            listAppend(expAvgSqList, OBJ_VAL(tensorZeros(p->ndim, p->shape)));
        }
    }

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "type", OBJ_VAL(kStr("Adafactor")));
    dictSet(d, OBJ_VAL(kStr("parameters")), OBJ_VAL(params));
    dictSet(d, OBJ_VAL(kStr("lr")), FLOAT_VAL(lr));
    dictSet(d, OBJ_VAL(kStr("eps1")), FLOAT_VAL(eps1));
    dictSet(d, OBJ_VAL(kStr("eps2")), FLOAT_VAL(eps2));
    dictSet(d, OBJ_VAL(kStr("clip_threshold")), FLOAT_VAL(clip_th));
    dictSet(d, OBJ_VAL(kStr("decay_rate")), FLOAT_VAL(decay_rate));
    dictSet(d, OBJ_VAL(kStr("weight_decay")), FLOAT_VAL(wd));
    dictSet(d, OBJ_VAL(kStr("step_count")), INT_VAL(0));
    dictSet(d, OBJ_VAL(kStr("exp_avg_sq")), OBJ_VAL(expAvgSqList));

    pop(); // d
    pop(); // expAvgSqList
    return OBJ_VAL(d);
}

bool optimStepTraining(ObjDict* opt, const char* typeStr) {
    Value paramsVal, lrVal;
    if (!dictGetByCString(opt, "parameters", &paramsVal) || !IS_LIST(paramsVal)) return false;
    ObjList* params = AS_LIST(paramsVal);
    double lr = dictGetByCString(opt, "lr", &lrVal) && IS_NUMBER(lrVal) ? AS_NUMBER(lrVal) : 0.001;

    if (strcmp(typeStr, "Lion") == 0) {
        Value b1Val, b2Val, wdVal, mVal;
        double b1 = dictGetByCString(opt, "beta1", &b1Val) && IS_NUMBER(b1Val) ? AS_NUMBER(b1Val) : 0.9;
        double b2 = dictGetByCString(opt, "beta2", &b2Val) && IS_NUMBER(b2Val) ? AS_NUMBER(b2Val) : 0.99;
        double wd = dictGetByCString(opt, "weight_decay", &wdVal) && IS_NUMBER(wdVal) ? AS_NUMBER(wdVal) : 0.0;

        if (dictGetByCString(opt, "m", &mVal) && IS_LIST(mVal)) {
            ObjList* mList = AS_LIST(mVal);
            for (int i = 0; i < params->items.count && i < mList->items.count; i++) {
                if (IS_TENSOR(params->items.values[i]) && IS_TENSOR(mList->items.values[i])) {
                    ObjTensor* p = AS_TENSOR(params->items.values[i]);
                    ObjTensor* m = AS_TENSOR(mList->items.values[i]);
                    if (p->grad != NULL) {
                        for (int64_t k = 0; k < p->totalElements; k++) {
                            double g = p->grad->data[k];
                            double c = b1 * m->data[k] + (1.0 - b1) * g;
                            double s = (c > 0.0) ? 1.0 : ((c < 0.0) ? -1.0 : 0.0);
                            p->data[k] -= lr * (s + wd * p->data[k]);
                            m->data[k] = b2 * m->data[k] + (1.0 - b2) * g;
                        }
                    }
                }
            }
        }
        return true;
    }

    if (strcmp(typeStr, "Adagrad") == 0) {
        Value wdVal, epsVal, accVal;
        double wd = dictGetByCString(opt, "weight_decay", &wdVal) && IS_NUMBER(wdVal) ? AS_NUMBER(wdVal) : 0.0;
        double eps = dictGetByCString(opt, "eps", &epsVal) && IS_NUMBER(epsVal) ? AS_NUMBER(epsVal) : 1e-10;

        if (dictGetByCString(opt, "acc", &accVal) && IS_LIST(accVal)) {
            ObjList* accList = AS_LIST(accVal);
            for (int i = 0; i < params->items.count && i < accList->items.count; i++) {
                if (IS_TENSOR(params->items.values[i]) && IS_TENSOR(accList->items.values[i])) {
                    ObjTensor* p = AS_TENSOR(params->items.values[i]);
                    ObjTensor* acc = AS_TENSOR(accList->items.values[i]);
                    if (p->grad != NULL) {
                        for (int64_t k = 0; k < p->totalElements; k++) {
                            double g = p->grad->data[k];
                            acc->data[k] += g * g;
                            p->data[k] -= lr * (g + wd * p->data[k]) / (sqrt(acc->data[k]) + eps);
                        }
                    }
                }
            }
        }
        return true;
    }

    if (strcmp(typeStr, "Adafactor") == 0) {
        Value wdVal, eps1Val, eps2Val, stepVal, expVal;
        double wd = dictGetByCString(opt, "weight_decay", &wdVal) && IS_NUMBER(wdVal) ? AS_NUMBER(wdVal) : 0.0;
        double eps1 = dictGetByCString(opt, "eps1", &eps1Val) && IS_NUMBER(eps1Val) ? AS_NUMBER(eps1Val) : 1e-30;
        double eps2 = dictGetByCString(opt, "eps2", &eps2Val) && IS_NUMBER(eps2Val) ? AS_NUMBER(eps2Val) : 1e-3;
        int64_t step_count = dictGetByCString(opt, "step_count", &stepVal) && IS_NUMBER(stepVal) ? (int64_t)AS_NUMBER(stepVal) + 1 : 1;
        dictSet(opt, OBJ_VAL(kStr("step_count")), INT_VAL(step_count));

        double beta2 = 1.0 - pow((double)step_count, -0.8);
        if (beta2 < 0.0) beta2 = 0.0;
        if (beta2 > 0.999) beta2 = 0.999;

        if (dictGetByCString(opt, "exp_avg_sq", &expVal) && IS_LIST(expVal)) {
            ObjList* expList = AS_LIST(expVal);
            for (int i = 0; i < params->items.count && i < expList->items.count; i++) {
                if (IS_TENSOR(params->items.values[i]) && IS_TENSOR(expList->items.values[i])) {
                    ObjTensor* p = AS_TENSOR(params->items.values[i]);
                    ObjTensor* v = AS_TENSOR(expList->items.values[i]);
                    if (p->grad != NULL) {
                        for (int64_t k = 0; k < p->totalElements; k++) {
                            double g = p->grad->data[k];
                            v->data[k] = beta2 * v->data[k] + (1.0 - beta2) * (g * g + eps1);
                            double u = g / (sqrt(v->data[k]) + eps2);
                            p->data[k] -= lr * (u + wd * p->data[k]);
                        }
                    }
                }
            }
        }
        return true;
    }

    return false;
}

// ============================================================================
// 5. Advanced Learning Rate Schedulers
// ============================================================================

Value schedulerWarmupCosineLRNative(int argCount, Value* args) {
    if (argCount < 3 || !IS_DICT(args[0]) || !IS_NUMBER(args[1]) || !IS_NUMBER(args[2])) {
        runtimeError("lr_scheduler.WarmupCosineLR(optimizer, warmup_steps, total_steps, [eta_min=0.0]) requires 3 arguments.");
        return NONE_VAL;
    }
    ObjDict* opt = AS_DICT(args[0]);
    int64_t warmup = (int64_t)AS_NUMBER(args[1]);
    int64_t total = (int64_t)AS_NUMBER(args[2]);
    double etaMin = (argCount >= 4 && IS_NUMBER(args[3])) ? AS_NUMBER(args[3]) : 0.0;

    Value lrVal;
    double baseLr = dictGetByCString(opt, "lr", &lrVal) && IS_NUMBER(lrVal) ? AS_NUMBER(lrVal) : 0.001;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "type", OBJ_VAL(kStr("WarmupCosineLR")));
    dictSet(d, OBJ_VAL(kStr("optimizer")), OBJ_VAL(opt));
    dictSet(d, OBJ_VAL(kStr("warmup_steps")), INT_VAL(warmup));
    dictSet(d, OBJ_VAL(kStr("total_steps")), INT_VAL(total));
    dictSet(d, OBJ_VAL(kStr("eta_min")), FLOAT_VAL(etaMin));
    dictSet(d, OBJ_VAL(kStr("base_lr")), FLOAT_VAL(baseLr));
    dictSet(d, OBJ_VAL(kStr("step_count")), INT_VAL(0));
    dictSet(d, OBJ_VAL(kStr("last_lr")), FLOAT_VAL(baseLr));
    pop();
    return OBJ_VAL(d);
}

Value schedulerExponentialLRNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_DICT(args[0]) || !IS_NUMBER(args[1])) {
        runtimeError("lr_scheduler.ExponentialLR(optimizer, gamma) requires 2 arguments.");
        return NONE_VAL;
    }
    ObjDict* opt = AS_DICT(args[0]);
    double gamma = AS_NUMBER(args[1]);

    Value lrVal;
    double baseLr = dictGetByCString(opt, "lr", &lrVal) && IS_NUMBER(lrVal) ? AS_NUMBER(lrVal) : 0.001;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "type", OBJ_VAL(kStr("ExponentialLR")));
    dictSet(d, OBJ_VAL(kStr("optimizer")), OBJ_VAL(opt));
    dictSet(d, OBJ_VAL(kStr("gamma")), FLOAT_VAL(gamma));
    dictSet(d, OBJ_VAL(kStr("base_lr")), FLOAT_VAL(baseLr));
    dictSet(d, OBJ_VAL(kStr("step_count")), INT_VAL(0));
    dictSet(d, OBJ_VAL(kStr("last_lr")), FLOAT_VAL(baseLr));
    pop();
    return OBJ_VAL(d);
}

Value schedulerReduceLROnPlateauNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_DICT(args[0])) {
        runtimeError("lr_scheduler.ReduceLROnPlateau(optimizer, [factor=0.1, patience=3, min_lr=1e-6]) requires optimizer.");
        return NONE_VAL;
    }
    ObjDict* opt = AS_DICT(args[0]);
    double factor = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 0.1;
    int64_t patience = (argCount >= 3 && IS_NUMBER(args[2])) ? (int64_t)AS_NUMBER(args[2]) : 3;
    double minLr = (argCount >= 4 && IS_NUMBER(args[3])) ? AS_NUMBER(args[3]) : 1e-6;

    Value lrVal;
    double baseLr = dictGetByCString(opt, "lr", &lrVal) && IS_NUMBER(lrVal) ? AS_NUMBER(lrVal) : 0.001;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "type", OBJ_VAL(kStr("ReduceLROnPlateau")));
    dictSet(d, OBJ_VAL(kStr("optimizer")), OBJ_VAL(opt));
    dictSet(d, OBJ_VAL(kStr("factor")), FLOAT_VAL(factor));
    dictSet(d, OBJ_VAL(kStr("patience")), INT_VAL(patience));
    dictSet(d, OBJ_VAL(kStr("min_lr")), FLOAT_VAL(minLr));
    dictSet(d, OBJ_VAL(kStr("best_metric")), FLOAT_VAL(1e18));
    dictSet(d, OBJ_VAL(kStr("bad_epochs")), INT_VAL(0));
    dictSet(d, OBJ_VAL(kStr("step_count")), INT_VAL(0));
    dictSet(d, OBJ_VAL(kStr("last_lr")), FLOAT_VAL(baseLr));
    pop();
    return OBJ_VAL(d);
}

bool schedulerStepTraining(ObjDict* sched, const char* typeStr, int argCount, Value* args) {
    Value optVal;
    if (!dictGetByCString(sched, "optimizer", &optVal) || !IS_DICT(optVal)) return false;
    ObjDict* opt = AS_DICT(optVal);

    Value scVal;
    int64_t stepCount = (dictGetByCString(sched, "step_count", &scVal) && IS_INT(scVal)) ? AS_INT(scVal) : 0;
    stepCount += 1;
    dictSetByCString(sched, "step_count", INT_VAL(stepCount));

    Value baseLrVal;
    double baseLr = (dictGetByCString(sched, "base_lr", &baseLrVal) && IS_NUMBER(baseLrVal)) ? AS_NUMBER(baseLrVal) : 0.001;
    double newLr = baseLr;

    if (strcmp(typeStr, "WarmupCosineLR") == 0) {
        Value wmVal, totVal, etaVal;
        int64_t warmup = (dictGetByCString(sched, "warmup_steps", &wmVal) && IS_NUMBER(wmVal)) ? (int64_t)AS_NUMBER(wmVal) : 10;
        int64_t total = (dictGetByCString(sched, "total_steps", &totVal) && IS_NUMBER(totVal)) ? (int64_t)AS_NUMBER(totVal) : 100;
        double etaMin = (dictGetByCString(sched, "eta_min", &etaVal) && IS_NUMBER(etaVal)) ? AS_NUMBER(etaVal) : 0.0;

        if (stepCount <= warmup && warmup > 0) {
            newLr = etaMin + (baseLr - etaMin) * ((double)stepCount / (double)warmup);
        } else if (stepCount <= total && total > warmup) {
            double prog = (double)(stepCount - warmup) / (double)(total - warmup);
            newLr = etaMin + 0.5 * (baseLr - etaMin) * (1.0 + cos(M_PI * prog));
        } else {
            newLr = etaMin;
        }
    } else if (strcmp(typeStr, "ExponentialLR") == 0) {
        Value gVal;
        double gamma = (dictGetByCString(sched, "gamma", &gVal) && IS_NUMBER(gVal)) ? AS_NUMBER(gVal) : 0.95;
        newLr = baseLr * pow(gamma, (double)stepCount);
    } else if (strcmp(typeStr, "ReduceLROnPlateau") == 0) {
        double metric = (argCount >= 1 && IS_NUMBER(args[0])) ? AS_NUMBER(args[0]) : 0.0;
        Value bmVal, beVal, fVal, pVal, mVal;
        double bestMetric = (dictGetByCString(sched, "best_metric", &bmVal) && IS_NUMBER(bmVal)) ? AS_NUMBER(bmVal) : 1e18;
        int64_t badEpochs = (dictGetByCString(sched, "bad_epochs", &beVal) && IS_INT(beVal)) ? AS_INT(beVal) : 0;
        double factor = (dictGetByCString(sched, "factor", &fVal) && IS_NUMBER(fVal)) ? AS_NUMBER(fVal) : 0.1;
        int64_t patience = (dictGetByCString(sched, "patience", &pVal) && IS_NUMBER(pVal)) ? (int64_t)AS_NUMBER(pVal) : 3;
        double minLr = (dictGetByCString(sched, "min_lr", &mVal) && IS_NUMBER(mVal)) ? AS_NUMBER(mVal) : 1e-6;

        Value curLrVal;
        double curLr = (dictGetByCString(opt, "lr", &curLrVal) && IS_NUMBER(curLrVal)) ? AS_NUMBER(curLrVal) : baseLr;

        if (metric < bestMetric - 1e-5) {
            bestMetric = metric;
            badEpochs = 0;
            newLr = curLr;
        } else {
            badEpochs += 1;
            if (badEpochs >= patience) {
                newLr = curLr * factor;
                if (newLr < minLr) newLr = minLr;
                badEpochs = 0;
            } else {
                newLr = curLr;
            }
        }
        dictSetByCString(sched, "best_metric", FLOAT_VAL(bestMetric));
        dictSetByCString(sched, "bad_epochs", INT_VAL(badEpochs));
    }

    dictSetByCString(opt, "lr", FLOAT_VAL(newLr));
    dictSetByCString(sched, "last_lr", FLOAT_VAL(newLr));
    return true;
}
