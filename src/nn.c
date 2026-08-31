#include "rudy/nn.h"
#include "rudy/autograd.h"
#include "rudy/memory.h"
#include "rudy/vm.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static inline ObjString* keyStr(const char* s) {
    return copyString(s, (int)strlen(s));
}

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
    weights->requiresGrad = true;
    double scale = sqrt(2.0 / (double)(inF > 0 ? inF : 1));
    for (int64_t i = 0; i < weights->totalElements; i++) {
        weights->data[i] *= scale;
    }

    ObjTensor* bias = NULL;
    if (useBias) {
        int64_t bShape[] = {1, outF};
        bias = tensorZeros(2, bShape);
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
    pop();

    return pop();
}

Value nnSequentialNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) {
        runtimeError("nn.Sequential(layers_list) requires a list of layers.");
        return NONE_VAL;
    }
    ObjList* layers = AS_LIST(args[0]);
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

Value nnMSELossNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_TENSOR(args[0]) || !IS_TENSOR(args[1])) {
        runtimeError("nn.mse_loss(pred, target) requires 2 tensors.");
        return NONE_VAL;
    }
    return OBJ_VAL(autogradMSELoss(AS_TENSOR(args[0]), AS_TENSOR(args[1])));
}

Value nnCrossEntropyLossNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_TENSOR(args[0]) || !IS_TENSOR(args[1])) {
        runtimeError("nn.cross_entropy(pred, target) requires 2 tensors.");
        return NONE_VAL;
    }
    return OBJ_VAL(autogradCrossEntropyLoss(AS_TENSOR(args[0]), AS_TENSOR(args[1])));
}

Value optimSGDNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) {
        runtimeError("optim.SGD(params, lr) requires a list of parameters.");
        return NONE_VAL;
    }
    ObjList* params = AS_LIST(args[0]);
    double lr = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 0.01;
    double momentum = (argCount >= 3 && IS_NUMBER(args[2])) ? AS_NUMBER(args[2]) : 0.0;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(keyStr("type")), OBJ_VAL(keyStr("SGD")));
    dictSet(d, OBJ_VAL(keyStr("parameters")), OBJ_VAL(params));
    dictSet(d, OBJ_VAL(keyStr("lr")), FLOAT_VAL(lr));
    dictSet(d, OBJ_VAL(keyStr("momentum")), FLOAT_VAL(momentum));
    return pop();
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

    ObjList* mList = newList();
    push(OBJ_VAL(mList));
    ObjList* vList = newList();
    push(OBJ_VAL(vList));

    for (int i = 0; i < params->items.count; i++) {
        if (IS_TENSOR(params->items.values[i])) {
            ObjTensor* p = AS_TENSOR(params->items.values[i]);
            listAppend(mList, OBJ_VAL(tensorZeros(p->ndim, p->shape)));
            listAppend(vList, OBJ_VAL(tensorZeros(p->ndim, p->shape)));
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
    dictSet(d, OBJ_VAL(keyStr("step_count")), INT_VAL(0));
    dictSet(d, OBJ_VAL(keyStr("m")), OBJ_VAL(mList));
    dictSet(d, OBJ_VAL(keyStr("v")), OBJ_VAL(vList));

    pop();
    pop();
    pop();
    return OBJ_VAL(d);
}