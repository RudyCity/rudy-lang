#include "rudy/ai/nn.h"
#include "rudy/ai/nn_extra.h"
#include "rudy/ai/torch_ops.h"
#include "rudy/runtime/simd_vector.h"
#include "rudy/ai/ai_advanced_arch.h"
#include "rudy/ai/ai_frontier_arch.h"
#include "rudy/ai/ai_deepseek_arch.h"
#include "rudy/ai/ai_dendritic_arch.h"
#include "rudy/ai/ai_dendritic_transformer.h"
#include "rudy/ai/ai_dendritic_lora.h"
#include "rudy/ai/ai_multimodal.h"
#include "rudy/ai/ai_ssm.h"
#include "rudy/ai/ai_distributed.h"
#include "rudy/ai/ai_quant_stream.h"
#include "rudy/ai/ai_training.h"
#include "rudy/ai/autograd.h"
#include "rudy/ai/cuda_autograd.h"
#include "rudy/core/memory.h"
#include "rudy/runtime/vm.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define keyStr copyCString

Value nnLinearNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_NUMBER(args[0]) || !IS_NUMBER(args[1])) {
        runtimeError("nn.Linear(in_features, out_features) requires 2 numbers.");
        return NONE_VAL;
    }
    int64_t inF = (int64_t)AS_NUMBER(args[0]);
    int64_t outF = (int64_t)AS_NUMBER(args[1]);
    bool useBias = (argCount >= 3 && IS_BOOL(args[2])) ? AS_BOOL(args[2]) : true;

    int64_t wShape[] = {inF, outF};
    ObjTensor* weights = tensorRandn(2, wShape);
    push(OBJ_VAL(weights));
    weights->requiresGrad = true;
    double scale = sqrt(2.0 / (double)(inF > 0 ? inF : 1));
    for (int64_t i = 0; i < weights->totalElements; i++) {
        weights->data[i] *= scale;
    }

    ObjTensor* bias = NULL;
    if (useBias) {
        int64_t bShape[] = {1, outF};
        bias = tensorZeros(2, bShape);
        push(OBJ_VAL(bias));
        bias->requiresGrad = true;
    }

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(keyStr("type")), OBJ_VAL(keyStr("Linear")));
    dictSet(d, OBJ_VAL(keyStr("in_features")), INT_VAL(inF));
    dictSet(d, OBJ_VAL(keyStr("out_features")), INT_VAL(outF));
    dictSet(d, OBJ_VAL(keyStr("weight")), OBJ_VAL(weights));
    if (bias != NULL) {
        dictSet(d, OBJ_VAL(keyStr("bias")), OBJ_VAL(bias));
    }

    ObjList* params = newList();
    push(OBJ_VAL(params));
    listAppend(params, OBJ_VAL(weights));
    if (bias != NULL) listAppend(params, OBJ_VAL(bias));
    dictSet(d, OBJ_VAL(keyStr("parameters")), OBJ_VAL(params));
    pop(); // params

    pop(); // d
    if (useBias) pop(); // bias
    pop(); // weights

    return OBJ_VAL(d);
}

Value nnSequentialNative(int argCount, Value* args) {
    if (argCount < 1) {
        runtimeError("nn.Sequential requires at least one layer.");
        return NONE_VAL;
    }
    ObjList* layers = NULL;
    if (argCount == 1 && IS_LIST(args[0])) {
        layers = AS_LIST(args[0]);
    } else {
        layers = newList();
        push(OBJ_VAL(layers));
        for (int i = 0; i < argCount; i++) {
            listAppend(layers, args[i]);
        }
        pop();
    }

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(keyStr("type")), OBJ_VAL(keyStr("Sequential")));
    dictSet(d, OBJ_VAL(keyStr("layers")), OBJ_VAL(layers));

    ObjList* allParams = newList();
    push(OBJ_VAL(allParams));
    for (int i = 0; i < layers->items.count; i++) {
        if (IS_DICT(layers->items.values[i])) {
            ObjDict* layer = AS_DICT(layers->items.values[i]);
            Value pVal;
            if (dictGet(layer, OBJ_VAL(keyStr("parameters")), &pVal) && IS_LIST(pVal)) {
                ObjList* pList = AS_LIST(pVal);
                for (int j = 0; j < pList->items.count; j++) {
                    listAppend(allParams, pList->items.values[j]);
                }
            }
        }
    }
    dictSet(d, OBJ_VAL(keyStr("parameters")), OBJ_VAL(allParams));
    pop();

    return pop();
}

Value nnReLUNative(int argCount, Value* args) {
    if (argCount < 1) {
        ObjDict* d = newDict();
        push(OBJ_VAL(d));
        dictSet(d, OBJ_VAL(keyStr("type")), OBJ_VAL(keyStr("ReLU")));
        return pop();
    }
    if (IS_TENSOR(args[0])) {
        return OBJ_VAL(autogradReLU(AS_TENSOR(args[0])));
    }
    double v = AS_NUMBER(args[0]);
    return FLOAT_VAL(v > 0.0 ? v : 0.0);
}

Value nnSigmoidNative(int argCount, Value* args) {
    if (argCount < 1) {
        ObjDict* d = newDict();
        push(OBJ_VAL(d));
        dictSet(d, OBJ_VAL(keyStr("type")), OBJ_VAL(keyStr("Sigmoid")));
        return pop();
    }
    if (IS_TENSOR(args[0])) {
        return OBJ_VAL(autogradSigmoid(AS_TENSOR(args[0])));
    }
    double v = AS_NUMBER(args[0]);
    return FLOAT_VAL(1.0 / (1.0 + exp(-v)));
}

Value nnTanhNative(int argCount, Value* args) {
    if (argCount < 1) {
        ObjDict* d = newDict();
        push(OBJ_VAL(d));
        dictSet(d, OBJ_VAL(keyStr("type")), OBJ_VAL(keyStr("Tanh")));
        return pop();
    }
    if (IS_TENSOR(args[0])) {
        return OBJ_VAL(autogradTanh(AS_TENSOR(args[0])));
    }
    double v = AS_NUMBER(args[0]);
    return FLOAT_VAL(tanh(v));
}

Value nnSoftmaxNative(int argCount, Value* args) {
    if (argCount < 1) {
        ObjDict* d = newDict();
        push(OBJ_VAL(d));
        dictSet(d, OBJ_VAL(keyStr("type")), OBJ_VAL(keyStr("Softmax")));
        return pop();
    }
    if (IS_TENSOR(args[0])) {
        int dim = (argCount >= 2 && IS_INT(args[1])) ? (int)AS_INT(args[1]) : -1;
        return OBJ_VAL(autogradSoftmax(AS_TENSOR(args[0]), dim));
    }
    return args[0];
}

Value nnGELUNative(int argCount, Value* args) {
    if (argCount < 1) {
        ObjDict* d = newDict();
        push(OBJ_VAL(d));
        dictSet(d, OBJ_VAL(keyStr("type")), OBJ_VAL(keyStr("GELU")));
        return pop();
    }
    if (IS_TENSOR(args[0])) {
        return OBJ_VAL(autogradGELU(AS_TENSOR(args[0])));
    }
    double x = AS_NUMBER(args[0]);
    return FLOAT_VAL(0.5 * x * (1.0 + tanh(0.7978845608 * (x + 0.044715 * x * x * x))));
}

Value nnSiLUNative(int argCount, Value* args) {
    if (argCount < 1) {
        ObjDict* d = newDict();
        push(OBJ_VAL(d));
        dictSet(d, OBJ_VAL(keyStr("type")), OBJ_VAL(keyStr("SiLU")));
        return pop();
    }
    if (IS_TENSOR(args[0])) {
        ObjTensor* t = AS_TENSOR(args[0]);
        ObjTensor* sig = autogradSigmoid(t);
        push(OBJ_VAL(sig));
        ObjTensor* res = autogradMul(t, sig);
        pop();
        return OBJ_VAL(res);
    }
    double v = AS_NUMBER(args[0]);
    return FLOAT_VAL(v / (1.0 + exp(-v)));
}

Value nnLeReLUNative(int argCount, Value* args) {
    double slope = 0.01;
    if (argCount >= 1 && IS_NUMBER(args[0])) slope = AS_NUMBER(args[0]);
    if (argCount == 0 || (argCount == 1 && IS_NUMBER(args[0]))) {
        ObjDict* d = newDict();
        push(OBJ_VAL(d));
        dictSet(d, OBJ_VAL(keyStr("type")), OBJ_VAL(keyStr("LeakyReLU")));
        dictSet(d, OBJ_VAL(keyStr("slope")), FLOAT_VAL(slope));
        return pop();
    }
    if (IS_TENSOR(args[0])) {
        if (argCount >= 2 && IS_NUMBER(args[1])) slope = AS_NUMBER(args[1]);
        return OBJ_VAL(autogradLeakyReLU(AS_TENSOR(args[0]), slope));
    }
    double x = AS_NUMBER(args[0]);
    return FLOAT_VAL(x > 0.0 ? x : x * slope);
}

Value nnDropoutNative(int argCount, Value* args) {
    double p = 0.5;
    if (argCount >= 1 && IS_NUMBER(args[0])) p = AS_NUMBER(args[0]);
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(keyStr("type")), OBJ_VAL(keyStr("Dropout")));
    dictSet(d, OBJ_VAL(keyStr("p")), FLOAT_VAL(p));
    return pop();
}

Value nnFlattenNative(int argCount, Value* args) {
    if (argCount == 0 || (argCount >= 1 && IS_NUMBER(args[0]))) {
        int startDim = (argCount >= 1 && IS_NUMBER(args[0])) ? (int)AS_NUMBER(args[0]) : 1;
        ObjDict* d = newDict();
        push(OBJ_VAL(d));
        dictSet(d, OBJ_VAL(keyStr("type")), OBJ_VAL(keyStr("Flatten")));
        dictSet(d, OBJ_VAL(keyStr("start_dim")), INT_VAL(startDim));
        return pop();
    }
    if (IS_TENSOR(args[0])) {
        int startDim = (argCount >= 2 && IS_NUMBER(args[1])) ? (int)AS_NUMBER(args[1]) : 1;
        return OBJ_VAL(tensorFlatten(AS_TENSOR(args[0]), startDim));
    }
    return args[0];
}

Value nnMSELossNative(int argCount, Value* args) {
    if (argCount < 2) {
        ObjDict* d = newDict();
        push(OBJ_VAL(d));
        dictSet(d, OBJ_VAL(keyStr("type")), OBJ_VAL(keyStr("MSELoss")));
        return pop();
    }
    if (!IS_TENSOR(args[0]) || !IS_TENSOR(args[1])) {
        runtimeError("nn.mse_loss(pred, target) requires 2 tensors.");
        return NONE_VAL;
    }
    return OBJ_VAL(autogradMSELoss(AS_TENSOR(args[0]), AS_TENSOR(args[1])));
}

Value nnCrossEntropyLossNative(int argCount, Value* args) {
    if (argCount < 2) {
        ObjDict* d = newDict();
        push(OBJ_VAL(d));
        dictSet(d, OBJ_VAL(keyStr("type")), OBJ_VAL(keyStr("CrossEntropyLoss")));
        return pop();
    }
    if (!IS_TENSOR(args[0]) || !IS_TENSOR(args[1])) {
        runtimeError("nn.cross_entropy(pred, target) requires 2 tensors.");
        return NONE_VAL;
    }
    return OBJ_VAL(autogradCrossEntropyLoss(AS_TENSOR(args[0]), AS_TENSOR(args[1])));
}

Value nnBCELossNative(int argCount, Value* args) {
    if (argCount < 2) {
        ObjDict* d = newDict();
        push(OBJ_VAL(d));
        dictSet(d, OBJ_VAL(keyStr("type")), OBJ_VAL(keyStr("BCELoss")));
        return pop();
    }
    if (!IS_TENSOR(args[0]) || !IS_TENSOR(args[1])) {
        runtimeError("nn.bce_loss(pred, target) requires 2 tensors.");
        return NONE_VAL;
    }
    return OBJ_VAL(autogradBCELoss(AS_TENSOR(args[0]), AS_TENSOR(args[1])));
}

Value nnBCEWithLogitsLossNative(int argCount, Value* args) {
    if (argCount < 2) {
        ObjDict* d = newDict();
        push(OBJ_VAL(d));
        dictSet(d, OBJ_VAL(keyStr("type")), OBJ_VAL(keyStr("BCEWithLogitsLoss")));
        return pop();
    }
    if (!IS_TENSOR(args[0]) || !IS_TENSOR(args[1])) {
        runtimeError("nn.bce_with_logits_loss(pred, target) requires 2 tensors.");
        return NONE_VAL;
    }
    ObjTensor* logits = AS_TENSOR(args[0]);
    ObjTensor* target = AS_TENSOR(args[1]);
    ObjTensor* probs = autogradSigmoid(logits);
    push(OBJ_VAL(probs));
    ObjTensor* loss = autogradBCELoss(probs, target);
    pop();
    return OBJ_VAL(loss);
}

Value nnL1LossNative(int argCount, Value* args) {
    if (argCount < 2) {
        ObjDict* d = newDict();
        push(OBJ_VAL(d));
        dictSet(d, OBJ_VAL(keyStr("type")), OBJ_VAL(keyStr("L1Loss")));
        return pop();
    }
    if (!IS_TENSOR(args[0]) || !IS_TENSOR(args[1])) {
        runtimeError("nn.l1_loss(pred, target) requires 2 tensors.");
        return NONE_VAL;
    }
    return OBJ_VAL(autogradL1Loss(AS_TENSOR(args[0]), AS_TENSOR(args[1])));
}

Value nnCosineEmbeddingLossNative(int argCount, Value* args) {
    if (argCount < 3) {
        double margin = (argCount >= 1 && IS_NUMBER(args[0])) ? AS_NUMBER(args[0]) : 0.0;
        ObjDict* d = newDict();
        push(OBJ_VAL(d));
        dictSet(d, OBJ_VAL(keyStr("type")), OBJ_VAL(keyStr("CosineEmbeddingLoss")));
        dictSet(d, OBJ_VAL(keyStr("margin")), FLOAT_VAL(margin));
        return pop();
    }
    if (!IS_TENSOR(args[0]) || !IS_TENSOR(args[1]) || !IS_TENSOR(args[2])) {
        runtimeError("nn.cosine_embedding_loss(x1, x2, target, [margin=0.0]) requires 3 tensors.");
        return NONE_VAL;
    }
    double margin = (argCount >= 4 && IS_NUMBER(args[3])) ? AS_NUMBER(args[3]) : 0.0;
    return OBJ_VAL(autogradCosineEmbeddingLoss(AS_TENSOR(args[0]), AS_TENSOR(args[1]), AS_TENSOR(args[2]), margin));
}

Value nnTripletMarginLossNative(int argCount, Value* args) {
    if (argCount < 3) {
        double margin = (argCount >= 1 && IS_NUMBER(args[0])) ? AS_NUMBER(args[0]) : 1.0;
        ObjDict* d = newDict();
        push(OBJ_VAL(d));
        dictSet(d, OBJ_VAL(keyStr("type")), OBJ_VAL(keyStr("TripletMarginLoss")));
        dictSet(d, OBJ_VAL(keyStr("margin")), FLOAT_VAL(margin));
        return pop();
    }
    if (!IS_TENSOR(args[0]) || !IS_TENSOR(args[1]) || !IS_TENSOR(args[2])) {
        runtimeError("nn.triplet_margin_loss(anchor, positive, negative, [margin=1.0]) requires 3 tensors.");
        return NONE_VAL;
    }
    double margin = (argCount >= 4 && IS_NUMBER(args[3])) ? AS_NUMBER(args[3]) : 1.0;
    return OBJ_VAL(autogradTripletMarginLoss(AS_TENSOR(args[0]), AS_TENSOR(args[1]), AS_TENSOR(args[2]), margin));
}

Value nnNLLLossNative(int argCount, Value* args) {
    if (argCount < 2) {
        ObjDict* d = newDict();
        push(OBJ_VAL(d));
        dictSet(d, OBJ_VAL(keyStr("type")), OBJ_VAL(keyStr("NLLLoss")));
        return pop();
    }
    if (!IS_TENSOR(args[0]) || !IS_TENSOR(args[1])) {
        runtimeError("nn.nll_loss(log_probs, target) requires 2 tensors.");
        return NONE_VAL;
    }
    return OBJ_VAL(autogradNLLLoss(AS_TENSOR(args[0]), AS_TENSOR(args[1])));
}

Value nnModuleNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(keyStr("type")), OBJ_VAL(keyStr("Module")));
    dictSet(d, OBJ_VAL(keyStr("parameters")), OBJ_VAL(newList()));
    return pop();
}

Value optimSGDNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) {
        runtimeError("optim.SGD(params, lr) requires a list of parameters.");
        return NONE_VAL;
    }
    ObjList* params = AS_LIST(args[0]);
    double lr = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 0.01;
    double momentum = (argCount >= 3 && IS_NUMBER(args[2])) ? AS_NUMBER(args[2]) : 0.0;
    double weight_decay = (argCount >= 4 && IS_NUMBER(args[3])) ? AS_NUMBER(args[3]) : 0.0;

    ObjList* vList = newList();
    push(OBJ_VAL(vList));
    for (int i = 0; i < params->items.count; i++) {
        if (IS_TENSOR(params->items.values[i])) {
            ObjTensor* p = AS_TENSOR(params->items.values[i]);
            ObjTensor* v = (p->onGpu && cudaAutogradIsAvailable()) ? tensorZerosGpu(p->ndim, p->shape) : tensorZeros(p->ndim, p->shape);
            listAppend(vList, OBJ_VAL(v));
        }
    }

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(keyStr("type")), OBJ_VAL(keyStr("SGD")));
    dictSet(d, OBJ_VAL(keyStr("parameters")), OBJ_VAL(params));
    dictSet(d, OBJ_VAL(keyStr("lr")), FLOAT_VAL(lr));
    dictSet(d, OBJ_VAL(keyStr("momentum")), FLOAT_VAL(momentum));
    dictSet(d, OBJ_VAL(keyStr("weight_decay")), FLOAT_VAL(weight_decay));
    dictSet(d, OBJ_VAL(keyStr("v")), OBJ_VAL(vList));
    pop();
    pop();
    return OBJ_VAL(d);
}

Value optimAdamNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) {
        runtimeError("optim.Adam(params, lr) requires a list of parameters.");
        return NONE_VAL;
    }
    ObjList* params = AS_LIST(args[0]);
    double lr = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 0.001;
    double b1 = (argCount >= 3 && IS_NUMBER(args[2])) ? AS_NUMBER(args[2]) : 0.9;
    double b2 = (argCount >= 4 && IS_NUMBER(args[3])) ? AS_NUMBER(args[3]) : 0.999;
    double eps = (argCount >= 5 && IS_NUMBER(args[4])) ? AS_NUMBER(args[4]) : 1e-8;
    double weight_decay = (argCount >= 6 && IS_NUMBER(args[5])) ? AS_NUMBER(args[5]) : 0.0;

    ObjList* mList = newList();
    push(OBJ_VAL(mList));
    ObjList* vList = newList();
    push(OBJ_VAL(vList));

    for (int i = 0; i < params->items.count; i++) {
        if (IS_TENSOR(params->items.values[i])) {
            ObjTensor* p = AS_TENSOR(params->items.values[i]);
            ObjTensor* m = (p->onGpu && cudaAutogradIsAvailable()) ? tensorZerosGpu(p->ndim, p->shape) : tensorZeros(p->ndim, p->shape);
            ObjTensor* v = (p->onGpu && cudaAutogradIsAvailable()) ? tensorZerosGpu(p->ndim, p->shape) : tensorZeros(p->ndim, p->shape);
            listAppend(mList, OBJ_VAL(m));
            listAppend(vList, OBJ_VAL(v));
        }
    }

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(keyStr("type")), OBJ_VAL(keyStr("Adam")));
    dictSet(d, OBJ_VAL(keyStr("parameters")), OBJ_VAL(params));
    dictSet(d, OBJ_VAL(keyStr("lr")), FLOAT_VAL(lr));
    dictSet(d, OBJ_VAL(keyStr("beta1")), FLOAT_VAL(b1));
    dictSet(d, OBJ_VAL(keyStr("beta2")), FLOAT_VAL(b2));
    dictSet(d, OBJ_VAL(keyStr("eps")), FLOAT_VAL(eps));
    dictSet(d, OBJ_VAL(keyStr("weight_decay")), FLOAT_VAL(weight_decay));
    dictSet(d, OBJ_VAL(keyStr("step_count")), INT_VAL(0));
    dictSet(d, OBJ_VAL(keyStr("m")), OBJ_VAL(mList));
    dictSet(d, OBJ_VAL(keyStr("v")), OBJ_VAL(vList));

    pop();
    pop();
    pop();
    return OBJ_VAL(d);
}

Value optimAdamWNative(int argCount, Value* args) {
    Value res = optimAdamNative(argCount, args);
    if (IS_DICT(res)) {
        ObjDict* d = AS_DICT(res);
        dictSet(d, OBJ_VAL(keyStr("type")), OBJ_VAL(keyStr("AdamW")));
        if (argCount < 6) {
            dictSet(d, OBJ_VAL(keyStr("weight_decay")), FLOAT_VAL(0.01));
        }
    }
    return res;
}

Value optimRMSpropNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) {
        runtimeError("optim.RMSprop(params, lr) requires a list of parameters.");
        return NONE_VAL;
    }
    ObjList* params = AS_LIST(args[0]);
    double lr = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 0.01;
    double alpha = (argCount >= 3 && IS_NUMBER(args[2])) ? AS_NUMBER(args[2]) : 0.99;
    double eps = (argCount >= 4 && IS_NUMBER(args[3])) ? AS_NUMBER(args[3]) : 1e-8;

    ObjList* vList = newList();
    push(OBJ_VAL(vList));

    for (int i = 0; i < params->items.count; i++) {
        if (IS_TENSOR(params->items.values[i])) {
            ObjTensor* p = AS_TENSOR(params->items.values[i]);
            listAppend(vList, OBJ_VAL(tensorZeros(p->ndim, p->shape)));
        }
    }

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(keyStr("type")), OBJ_VAL(keyStr("RMSprop")));
    dictSet(d, OBJ_VAL(keyStr("parameters")), OBJ_VAL(params));
    dictSet(d, OBJ_VAL(keyStr("lr")), FLOAT_VAL(lr));
    dictSet(d, OBJ_VAL(keyStr("alpha")), FLOAT_VAL(alpha));
    dictSet(d, OBJ_VAL(keyStr("eps")), FLOAT_VAL(eps));
    dictSet(d, OBJ_VAL(keyStr("v")), OBJ_VAL(vList));

    pop();
    pop();
    return OBJ_VAL(d);
}

Value optimStepNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_DICT(args[0])) {
        runtimeError("optimizer.step() requires an optimizer dictionary.");
        return NONE_VAL;
    }
    ObjDict* opt = AS_DICT(args[0]);
    Value typeVal;
    if (!dictGetByCString(opt, "type", &typeVal) || !IS_STRING(typeVal)) {
        return NONE_VAL;
    }
    const char* typeStr = AS_CSTRING(typeVal);

    Value paramsVal;
    if (!dictGetByCString(opt, "parameters", &paramsVal) || !IS_LIST(paramsVal)) {
        return NONE_VAL;
    }
    ObjList* params = AS_LIST(paramsVal);

    Value lrVal;
    double lr = dictGetByCString(opt, "lr", &lrVal) && IS_NUMBER(lrVal) ? AS_NUMBER(lrVal) : 0.001;

    if (strcmp(typeStr, "SGD") == 0) {
        Value momVal, wdVal, vVal;
        double momentum = dictGetByCString(opt, "momentum", &momVal) && IS_NUMBER(momVal) ? AS_NUMBER(momVal) : 0.0;
        double weight_decay = dictGetByCString(opt, "weight_decay", &wdVal) && IS_NUMBER(wdVal) ? AS_NUMBER(wdVal) : 0.0;
        ObjList* vList = (dictGetByCString(opt, "v", &vVal) && IS_LIST(vVal)) ? AS_LIST(vVal) : NULL;
        for (int i = 0; i < params->items.count; i++) {
            if (IS_TENSOR(params->items.values[i])) {
                ObjTensor* p = AS_TENSOR(params->items.values[i]);
                if (p->grad != NULL) {
                    ObjTensor* v = (vList && i < vList->items.count && IS_TENSOR(vList->items.values[i])) ? AS_TENSOR(vList->items.values[i]) : NULL;
                    cudaAutogradResidentPin2(p, v); /* P2-2c residency pin */
                    if ((p->onGpu || (p->grad && p->grad->onGpu)) && cudaAutogradIsAvailable()) {
                        cudaSGDStep(p, p->grad, v, lr, momentum, weight_decay, (v != NULL));
                        continue;
                    }
                    for (int64_t k = 0; k < p->totalElements; k++) {
                        double g = p->grad->data[k];
                        if (isfinite(g)) {
                            if (weight_decay != 0.0) g += weight_decay * p->data[k];
                            if (momentum > 0.0 && v != NULL) {
                                v->data[k] = momentum * v->data[k] + g;
                                g = v->data[k];
                            }
                            if (g > 1000.0) g = 1000.0;
                            else if (g < -1000.0) g = -1000.0;
                            p->data[k] -= lr * g;
                        }
                    }
                }
            }
        }
    } else if (strcmp(typeStr, "Adam") == 0 || strcmp(typeStr, "AdamW") == 0) {
        bool isAdamW = strcmp(typeStr, "AdamW") == 0;
        Value b1Val, b2Val, epsVal, wdVal, stepVal, mVal, vVal;
        double b1 = dictGetByCString(opt, "beta1", &b1Val) && IS_NUMBER(b1Val) ? AS_NUMBER(b1Val) : 0.9;
        double b2 = dictGetByCString(opt, "beta2", &b2Val) && IS_NUMBER(b2Val) ? AS_NUMBER(b2Val) : 0.999;
        double eps = dictGetByCString(opt, "eps", &epsVal) && IS_NUMBER(epsVal) ? AS_NUMBER(epsVal) : 1e-8;
        double weight_decay = dictGetByCString(opt, "weight_decay", &wdVal) && IS_NUMBER(wdVal) ? AS_NUMBER(wdVal) : 0.0;
        int64_t stepCount = dictGetByCString(opt, "step_count", &stepVal) && IS_INT(stepVal) ? AS_INT(stepVal) : 0;
        stepCount += 1;
        dictSetByCString(opt, "step_count", INT_VAL(stepCount));

        if (dictGetByCString(opt, "m", &mVal) && IS_LIST(mVal) &&
            dictGetByCString(opt, "v", &vVal) && IS_LIST(vVal)) {
            ObjList* mList = AS_LIST(mVal);
            ObjList* vList = AS_LIST(vVal);

            double corr1 = 1.0 - pow(b1, (double)stepCount);
            double corr2 = 1.0 - pow(b2, (double)stepCount);
            if (corr1 < 1e-12) corr1 = 1e-12;
            if (corr2 < 1e-12) corr2 = 1e-12;

            for (int i = 0; i < params->items.count; i++) {
                if (IS_TENSOR(params->items.values[i]) && i < mList->items.count && i < vList->items.count) {
                    ObjTensor* p = AS_TENSOR(params->items.values[i]);
                    ObjTensor* m = AS_TENSOR(mList->items.values[i]);
                    ObjTensor* v = AS_TENSOR(vList->items.values[i]);

                    if (p->grad != NULL) {
                        cudaAutogradResidentPin3(p, m, v); /* P2-2c residency pin */
                        if (p->onGpu && cudaAutogradIsAvailable()) {
                            if (cudaAdamWStep(p, p->grad, m, v, lr, b1, b2, eps, isAdamW ? weight_decay : 0.0, stepCount)) {
                                continue;
                            }
                        }
                        for (int64_t k = 0; k < p->totalElements; k++) {
                            double g = p->grad->data[k];
                            if (!isfinite(g)) g = 0.0;
                            if (g > 1000.0) g = 1000.0;
                            else if (g < -1000.0) g = -1000.0;

                            if (isAdamW && weight_decay > 0.0) {
                                p->data[k] -= lr * weight_decay * p->data[k];
                            }
                            m->data[k] = b1 * m->data[k] + (1.0 - b1) * g;
                            v->data[k] = b2 * v->data[k] + (1.0 - b2) * g * g;
                            double m_hat = m->data[k] / corr1;
                            double v_hat = v->data[k] / corr2;
                            if (!isfinite(m_hat)) m_hat = 0.0;
                            if (!isfinite(v_hat) || v_hat < 0.0) v_hat = 0.0;
                            double denom = sqrt(v_hat) + eps;
                            double update = lr * m_hat / denom;
                            if (isfinite(update)) {
                                p->data[k] -= update;
                            }
                        }
                    }
                }
            }
        }
    } else if (strcmp(typeStr, "RMSprop") == 0) {
        Value aVal, epsVal, vVal;
        double alpha = dictGetByCString(opt, "alpha", &aVal) && IS_NUMBER(aVal) ? AS_NUMBER(aVal) : 0.99;
        double eps = dictGetByCString(opt, "eps", &epsVal) && IS_NUMBER(epsVal) ? AS_NUMBER(epsVal) : 1e-8;
        if (dictGetByCString(opt, "v", &vVal) && IS_LIST(vVal)) {
            ObjList* vList = AS_LIST(vVal);
            for (int i = 0; i < params->items.count; i++) {
                if (IS_TENSOR(params->items.values[i]) && i < vList->items.count) {
                    ObjTensor* p = AS_TENSOR(params->items.values[i]);
                    ObjTensor* v = AS_TENSOR(vList->items.values[i]);
                    if (p->grad != NULL) {
                        for (int64_t k = 0; k < p->totalElements; k++) {
                            double g = p->grad->data[k];
                            if (!isfinite(g)) g = 0.0;
                            if (g > 1000.0) g = 1000.0;
                            else if (g < -1000.0) g = -1000.0;
                            v->data[k] = alpha * v->data[k] + (1.0 - alpha) * g * g;
                            if (!isfinite(v->data[k]) || v->data[k] < 0.0) v->data[k] = 0.0;
                            double update = lr * g / (sqrt(v->data[k]) + eps);
                            if (isfinite(update)) {
                                p->data[k] -= update;
                            }
                        }
                    }
                }
            }
        }
    }

    if (strcmp(typeStr, "Muon") == 0) {
        optimStepMuon(opt);
        return NONE_VAL;
    }

    return NONE_VAL;
}

Value optimZeroGradNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_DICT(args[0])) {
        runtimeError("optimizer.zero_grad() requires an optimizer dictionary.");
        return NONE_VAL;
    }
    ObjDict* opt = AS_DICT(args[0]);
    Value paramsVal;
    if (dictGetByCString(opt, "parameters", &paramsVal) && IS_LIST(paramsVal)) {
        ObjList* params = AS_LIST(paramsVal);
        for (int i = 0; i < params->items.count; i++) {
            if (IS_TENSOR(params->items.values[i])) {
                autogradZeroGrad(AS_TENSOR(params->items.values[i]));
            }
        }
    }
    return NONE_VAL;
}

Value nnForwardDict(ObjDict* dict, int argCount, Value* args) {
    if (dict == NULL || argCount < 1) return NONE_VAL;
    Value typeVal;
    if (!dictGetByCString(dict, "type", &typeVal) || !IS_STRING(typeVal)) {
        return NONE_VAL;
    }
    const char* typeName = AS_CSTRING(typeVal);
    if (strcmp(typeName, "Linear") == 0) {
        if (IS_NONE(args[0])) return NONE_VAL;
        if (!IS_TENSOR(args[0])) {
            runtimeError("Linear layer expects a Tensor input.");
            return NONE_VAL;
        }
        ObjTensor* x = AS_TENSOR(args[0]);
        Value wVal, bVal;
        if (!dictGetByCString(dict, "weight", &wVal) || !IS_TENSOR(wVal)) {
            runtimeError("Linear layer missing weights.");
            return NONE_VAL;
        }
        ObjTensor* w = AS_TENSOR(wVal);
        ObjTensor* b = NULL;
        bool hasBias = (dictGetByCString(dict, "bias", &bVal) && IS_TENSOR(bVal));
        if (hasBias) b = AS_TENSOR(bVal);

        // GPU CUDA GEMM + Bias execution when tensors reside on CUDA
        cudaAutogradResidentPin3(x, w, b); /* P2-2c residency pin */
        if ((x->onGpu || w->onGpu || (hasBias && b != NULL && b->onGpu)) && cudaAutogradIsAvailable() &&
            x->ndim == 2 && w->ndim == 2 && x->shape[1] == w->shape[0]) {
            int64_t M = x->shape[0];
            int64_t N = w->shape[1];
            int64_t outShape[] = {M, N};
            ObjTensor* gpuOut = newTensor(2, outShape);
            push(OBJ_VAL(gpuOut));
            if (cudaLinearForward(x, w, b, gpuOut)) {
                if (x->requiresGrad || w->requiresGrad || (hasBias && b && b->requiresGrad)) {
                    gpuOut->requiresGrad = true;
                    gpuOut->op = AUTOGRAD_MATMUL;
                    gpuOut->prev1 = x;
                    gpuOut->prev2 = w;
                    gpuOut->prev3 = b;
                    gpuOut->onGpu = true;
                }
                return pop();
            }
            pop();
        }

        // Fused AVX2 SIMD GEMM + Bias fast path for inference mode (zero intermediate tensor allocation)
        if (!x->requiresGrad && !w->requiresGrad && (!hasBias || !b->requiresGrad) &&
            x->ndim == 2 && w->ndim == 2 && x->shape[1] == w->shape[0]) {
            int64_t M = x->shape[0];
            int64_t K = x->shape[1];
            int64_t N = w->shape[1];
            int64_t outShape[] = {M, N};
            ObjTensor* fusedOut = newTensor(2, outShape);
            const double* wData = tensorGetDataOrDequant(w);
            simdVectorMatMul(x->data, wData, fusedOut->data, (size_t)M, (size_t)K, (size_t)N);
            if (hasBias && b != NULL && b->totalElements == N) {
                const double* bData = tensorGetDataOrDequant(b);
                for (int64_t i = 0; i < M; i++) {
                    double* outRow = &fusedOut->data[i * N];
                    for (int64_t j = 0; j < N; j++) {
                        outRow[j] += bData[j];
                    }
                }
            }
            return OBJ_VAL(fusedOut);
        }

        // 1D projection / scale vector
        if (w->ndim == 1 && w->totalElements > 0 && x->totalElements > 0) {
            ObjTensor* linOut = newTensor(x->ndim, x->shape);
            const double* wData = tensorGetDataOrDequant(w);
            int64_t wCount = w->totalElements;
            for (int64_t i = 0; i < x->totalElements; i++) {
                linOut->data[i] = x->data[i] * wData[i % wCount];
            }
            if (hasBias && b != NULL && b->totalElements > 0) {
                const double* bData = tensorGetDataOrDequant(b);
                int64_t bCount = b->totalElements;
                for (int64_t i = 0; i < x->totalElements; i++) {
                    linOut->data[i] += bData[i % bCount];
                }
            }
            return OBJ_VAL(linOut);
        }

        ObjTensor* out = autogradMatMul(x, w);
        if (out == NULL) return NONE_VAL;
        push(OBJ_VAL(out));
        if (hasBias) {
            if (out->ndim == 2 && b->ndim == 2 && b->shape[0] == 1 && out->shape[1] == b->shape[1]) {
                ObjTensor* biased = newTensor(out->ndim, out->shape);
                int64_t rows = out->shape[0];
                int64_t cols = out->shape[1];
                const double* bData = tensorGetDataOrDequant(b);
                for (int64_t r = 0; r < rows; r++) {
                    for (int64_t c = 0; c < cols; c++) {
                        biased->data[r * cols + c] = out->data[r * cols + c] + bData[c];
                    }
                }
                if (out->requiresGrad || b->requiresGrad) {
                    biased->requiresGrad = true;
                    biased->op = AUTOGRAD_ADD;
                    biased->prev1 = out;
                    biased->prev2 = b;
                }
                pop();
                return OBJ_VAL(biased);
            } else {
                ObjTensor* res = autogradAdd(out, b);
                pop();
                return OBJ_VAL(res);
            }
        }
        pop();
        return OBJ_VAL(out);
    }
    if (strcmp(typeName, "Sequential") == 0) {
        Value layersVal;
        if (!dictGetByCString(dict, "layers", &layersVal) || !IS_LIST(layersVal)) {
            return args[0];
        }
        ObjList* layers = AS_LIST(layersVal);
        Value cur = args[0];
        push(cur);
        for (int i = 0; i < layers->items.count; i++) {
            Value layerVal = layers->items.values[i];
            if (IS_DICT(layerVal)) {
                if (IS_NONE(cur)) break;
                cur = nnForwardDict(AS_DICT(layerVal), 1, &cur);
                vm.stackTop[-1] = cur;
            }
        }
        return pop();
    }
    if (strcmp(typeName, "ReLU") == 0) {
        return IS_TENSOR(args[0]) ? OBJ_VAL(autogradReLU(AS_TENSOR(args[0]))) : args[0];
    }
    if (strcmp(typeName, "Sigmoid") == 0) {
        return IS_TENSOR(args[0]) ? OBJ_VAL(autogradSigmoid(AS_TENSOR(args[0]))) : args[0];
    }
    if (strcmp(typeName, "Tanh") == 0) {
        return IS_TENSOR(args[0]) ? OBJ_VAL(autogradTanh(AS_TENSOR(args[0]))) : args[0];
    }
    if (strcmp(typeName, "GELU") == 0) {
        return IS_TENSOR(args[0]) ? OBJ_VAL(autogradGELU(AS_TENSOR(args[0]))) : args[0];
    }
    if (strcmp(typeName, "SiLU") == 0) {
        if (!IS_TENSOR(args[0])) return args[0];
        ObjTensor* t = AS_TENSOR(args[0]);
        if (t->onGpu && cudaAutogradIsAvailable()) {
            ObjTensor* out = newTensor(t->ndim, t->shape);
            push(OBJ_VAL(out));
            cudaActivationForward(t, out, 2);
            if (t->requiresGrad) {
                out->requiresGrad = true;
                out->op = AUTOGRAD_MUL;
                out->prev1 = t;
                out->onGpu = true;
            }
            return pop();
        }
        ObjTensor* sig = autogradSigmoid(t);
        push(OBJ_VAL(sig));
        ObjTensor* res = autogradMul(t, sig);
        pop();
        return OBJ_VAL(res);
    }
    if (strcmp(typeName, "Identity") == 0) {
        return args[0];
    }
    if (strcmp(typeName, "Softmax") == 0) {
        return IS_TENSOR(args[0]) ? OBJ_VAL(autogradSoftmax(AS_TENSOR(args[0]), -1)) : args[0];
    }
    if (strcmp(typeName, "LeakyReLU") == 0) {
        return IS_TENSOR(args[0]) ? OBJ_VAL(autogradLeakyReLU(AS_TENSOR(args[0]), 0.01)) : args[0];
    }
    if (strcmp(typeName, "Mish") == 0) {
        return nnMishNative(argCount, args);
    }
    if (strcmp(typeName, "Softplus") == 0) {
        return nnSoftplusNative(argCount, args);
    }
    if (strcmp(typeName, "ELU") == 0) {
        return nnELUNative(argCount, args);
    }
    if (strcmp(typeName, "SELU") == 0) {
        return nnSELUNative(argCount, args);
    }
    if (strcmp(typeName, "Hardswish") == 0) {
        return nnHardswishNative(argCount, args);
    }
    if (strcmp(typeName, "Hardsigmoid") == 0) {
        return nnHardsigmoidNative(argCount, args);
    }
    if (strcmp(typeName, "HuberLoss") == 0 && argCount >= 2) {
        return nnHuberLossNative(argCount, args);
    }
    Value trainingLayerRes;
    if (nnForwardTrainingLayers(typeName, dict, argCount, args, &trainingLayerRes)) {
        return trainingLayerRes;
    }
    if (strcmp(typeName, "Flatten") == 0) {
        if (!IS_TENSOR(args[0])) return args[0];
        Value sdVal;
        int startDim = (dictGetByCString(dict, "start_dim", &sdVal) && IS_NUMBER(sdVal)) ? (int)AS_NUMBER(sdVal) : 1;
        return OBJ_VAL(tensorFlatten(AS_TENSOR(args[0]), startDim));
    }
    if (strcmp(typeName, "MSELoss") == 0 && argCount >= 2 && IS_TENSOR(args[0]) && IS_TENSOR(args[1])) {
        return OBJ_VAL(autogradMSELoss(AS_TENSOR(args[0]), AS_TENSOR(args[1])));
    }
    if ((strcmp(typeName, "CrossEntropyLoss") == 0 || strcmp(typeName, "BCELoss") == 0) && argCount >= 2 && IS_TENSOR(args[0]) && IS_TENSOR(args[1])) {
        return OBJ_VAL(autogradCrossEntropyLoss(AS_TENSOR(args[0]), AS_TENSOR(args[1])));
    }
    if (strcmp(typeName, "BCEWithLogitsLoss") == 0 && argCount >= 2 && IS_TENSOR(args[0]) && IS_TENSOR(args[1])) {
        ObjTensor* logits = AS_TENSOR(args[0]);
        ObjTensor* target = AS_TENSOR(args[1]);
        ObjTensor* probs = autogradSigmoid(logits);
        push(OBJ_VAL(probs));
        ObjTensor* loss = autogradBCELoss(probs, target);
        pop();
        return OBJ_VAL(loss);
    }
    if (strcmp(typeName, "L1Loss") == 0 && argCount >= 2 && IS_TENSOR(args[0]) && IS_TENSOR(args[1])) {
        return OBJ_VAL(autogradL1Loss(AS_TENSOR(args[0]), AS_TENSOR(args[1])));
    }
    if (strcmp(typeName, "SmoothL1Loss") == 0 && argCount >= 2 && IS_TENSOR(args[0]) && IS_TENSOR(args[1])) {
        Value betaVal;
        double beta = (dictGetByCString(dict, "beta", &betaVal) && IS_NUMBER(betaVal)) ? AS_NUMBER(betaVal) : 1.0;
        return OBJ_VAL(autogradSmoothL1Loss(AS_TENSOR(args[0]), AS_TENSOR(args[1]), beta));
    }
    if (strcmp(typeName, "KLDivLoss") == 0 && argCount >= 2 && IS_TENSOR(args[0]) && IS_TENSOR(args[1])) {
        Value redVal;
        const char* red = (dictGetByCString(dict, "reduction", &redVal) && IS_STRING(redVal)) ? AS_CSTRING(redVal) : "mean";
        return OBJ_VAL(autogradKLDivLoss(AS_TENSOR(args[0]), AS_TENSOR(args[1]), red));
    }
    if (strcmp(typeName, "CosineEmbeddingLoss") == 0 && argCount >= 3 && IS_TENSOR(args[0]) && IS_TENSOR(args[1]) && IS_TENSOR(args[2])) {
        Value mVal;
        double margin = (dictGetByCString(dict, "margin", &mVal) && IS_NUMBER(mVal)) ? AS_NUMBER(mVal) : 0.0;
        return OBJ_VAL(autogradCosineEmbeddingLoss(AS_TENSOR(args[0]), AS_TENSOR(args[1]), AS_TENSOR(args[2]), margin));
    }
    if (strcmp(typeName, "TripletMarginLoss") == 0 && argCount >= 3 && IS_TENSOR(args[0]) && IS_TENSOR(args[1]) && IS_TENSOR(args[2])) {
        Value mVal;
        double margin = (dictGetByCString(dict, "margin", &mVal) && IS_NUMBER(mVal)) ? AS_NUMBER(mVal) : 1.0;
        return OBJ_VAL(autogradTripletMarginLoss(AS_TENSOR(args[0]), AS_TENSOR(args[1]), AS_TENSOR(args[2]), margin));
    }
    if (strcmp(typeName, "NLLLoss") == 0 && argCount >= 2 && IS_TENSOR(args[0]) && IS_TENSOR(args[1])) {
        return OBJ_VAL(autogradNLLLoss(AS_TENSOR(args[0]), AS_TENSOR(args[1])));
    }

    Value extraResult;
    if (nnForwardExtra(typeName, dict, argCount, args, &extraResult)) {
        return extraResult;
    }

    Value advResult;
    if (nnForwardAdvancedArch(typeName, dict, argCount, args, &advResult)) {
        return advResult;
    }

    Value frontierResult;
    if (nnForwardFrontierArch(typeName, dict, argCount, args, &frontierResult)) {
        return frontierResult;
    }

    Value deepseekResult;
    if (nnForwardDeepSeekArch(typeName, dict, argCount, args, &deepseekResult)) {
        return deepseekResult;
    }

    Value dendriticResult;
    if (nnForwardDendriticArch(typeName, dict, argCount, args, &dendriticResult)) {
        return dendriticResult;
    }

    Value dendriticTransResult;
    if (nnForwardDendriticTransformer(typeName, dict, argCount, args, &dendriticTransResult)) {
        return dendriticTransResult;
    }

    Value dendriticLoRAResult;
    if (nnForwardDendriticLoRA(typeName, dict, argCount, args, &dendriticLoRAResult)) {
        return dendriticLoRAResult;
    }

    Value multiResult;
    if (nnForwardMultimodal(typeName, dict, argCount, args, &multiResult)) {
        return multiResult;
    }

    Value ssmResult;
    if (nnForwardSsm(typeName, dict, argCount, args, &ssmResult)) {
        return ssmResult;
    }

    Value distResult;
    if (nnForwardDistributed(typeName, dict, argCount, args, &distResult)) {
        return distResult;
    }

    return args[0];
}