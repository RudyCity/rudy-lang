#include "rudy/ai/torch.h"
#include "rudy/ai/torch_ops.h"
#include "rudy/ai/torch_tensor_ops.h"
#include "rudy/runtime/simd_vector.h"
#include "rudy/ai/ai_device.h"
#include "rudy/ai/ai_training.h"
#include "rudy/ai/ai_model_format.h"
#include "rudy/ai/ai_model_asm.h"
#include "rudy/ai/ai_advanced_arch.h"
#include "rudy/ai/ai_frontier_arch.h"
#include "rudy/ai/ai_deepseek_arch.h"
#include "rudy/ai/ai_dendritic_arch.h"
#include "rudy/ai/ai_generation.h"
#include "rudy/ai/ai_serving.h"
#include "rudy/ai/ai_gguf_converter.h"
#include "rudy/ai/ai_rmdl_to_gguf.h"
#include "rudy/ai/ai_retrain_distill.h"
#include "rudy/ai/ai_rmdl_lora.h"
#include "rudy/ai/autograd.h"
#include "rudy/ai/nn.h"
#include "rudy/ai/nn_extra.h"
#include "rudy/ai/ai_multimodal.h"
#include "rudy/ai/ai_ssm.h"
#include "rudy/ai/ai_distributed.h"
#include "rudy/ai/ai_safety.h"
#include "rudy/ai/cuda_autograd.h"
#include "rudy/runtime/gpu.h"
#include "rudy/core/memory.h"
#include "rudy/runtime/vm.h"
#include "rudy/stdlib/builtin.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static inline ObjString* tKeyStr(const char* s) {
    return copyString(s, (int)strlen(s));
}

static bool extractShape(int argCount, Value* args, int* outNdim, int64_t* outShape) {
    if (argCount == 0) {
        *outNdim = 1;
        outShape[0] = 0;
        return true;
    }
    if (argCount == 1 && IS_LIST(args[0])) {
        ObjList* list = AS_LIST(args[0]);
        *outNdim = list->items.count;
        for (int i = 0; i < list->items.count; i++) {
            outShape[i] = (int64_t)AS_NUMBER(list->items.values[i]);
        }
        return true;
    }
    *outNdim = argCount < 8 ? argCount : 8;
    for (int i = 0; i < *outNdim; i++) {
        if (!IS_NUMBER(args[i])) return false;
        outShape[i] = (int64_t)AS_NUMBER(args[i]);
    }
    return true;
}

Value torchTensorNative(int argCount, Value* args) {
    if (argCount < 1) {
        int64_t shape[] = {0};
        return OBJ_VAL(newTensor(1, shape));
    }
    ObjTensor* tensor = NULL;
    if (IS_LIST(args[0])) {
        tensor = tensorFromList(AS_LIST(args[0]));
    } else if (IS_NUMBER(args[0])) {
        int64_t shape[] = {1};
        tensor = newTensor(1, shape);
        tensor->data[0] = AS_NUMBER(args[0]);
    } else if (IS_TENSOR(args[0])) {
        tensor = tensorClone(AS_TENSOR(args[0]));
    } else {
        runtimeError("torch.tensor() requires a list, number, or tensor.");
        return NONE_VAL;
    }

    if (argCount >= 2 && IS_BOOL(args[1])) {
        tensor->requiresGrad = AS_BOOL(args[1]);
    }
    return OBJ_VAL(tensor);
}

Value torchZerosNative(int argCount, Value* args) {
    int ndim = 0;
    int64_t shape[8];
    if (!extractShape(argCount, args, &ndim, shape)) {
        runtimeError("torch.zeros() invalid shape arguments.");
        return NONE_VAL;
    }
    return OBJ_VAL(tensorZeros(ndim, shape));
}

Value torchOnesNative(int argCount, Value* args) {
    int ndim = 0;
    int64_t shape[8];
    if (!extractShape(argCount, args, &ndim, shape)) {
        runtimeError("torch.ones() invalid shape arguments.");
        return NONE_VAL;
    }
    return OBJ_VAL(tensorOnes(ndim, shape));
}

Value torchRandnNative(int argCount, Value* args) {
    int ndim = 0;
    int64_t shape[8];
    if (!extractShape(argCount, args, &ndim, shape)) {
        runtimeError("torch.randn() invalid shape arguments.");
        return NONE_VAL;
    }
    return OBJ_VAL(tensorRandn(ndim, shape));
}

Value torchRandNative(int argCount, Value* args) {
    int ndim = 0;
    int64_t shape[8];
    if (!extractShape(argCount, args, &ndim, shape)) {
        runtimeError("torch.rand() invalid shape arguments.");
        return NONE_VAL;
    }
    return OBJ_VAL(tensorRand(ndim, shape));
}

Value torchRandintNative(int argCount, Value* args) {
    if (argCount < 3 || !IS_NUMBER(args[0]) || !IS_NUMBER(args[1])) {
        runtimeError("torch.randint(low, high, size) requires at least 3 arguments.");
        return NONE_VAL;
    }
    int64_t low = (int64_t)AS_NUMBER(args[0]);
    int64_t high = (int64_t)AS_NUMBER(args[1]);
    int64_t range = high - low;
    if (range <= 0) range = 1;

    int ndim = 0;
    int64_t shape[8];
    if (!extractShape(argCount - 2, args + 2, &ndim, shape)) {
        runtimeError("torch.randint() invalid shape arguments.");
        return NONE_VAL;
    }

    ObjTensor* t = newTensor(ndim, shape);
    for (int64_t i = 0; i < t->totalElements; i++) {
        t->data[i] = (double)(low + (rand() % range));
    }
    return OBJ_VAL(t);
}

Value torchArangeNative(int argCount, Value* args) {
    if (argCount < 1) {
        runtimeError("torch.arange(end) or torch.arange(start, end, step) requires arguments.");
        return NONE_VAL;
    }
    double start = 0.0;
    double end = 0.0;
    double step = 1.0;
    if (argCount == 1) {
        end = AS_NUMBER(args[0]);
    } else if (argCount == 2) {
        start = AS_NUMBER(args[0]);
        end = AS_NUMBER(args[1]);
    } else {
        start = AS_NUMBER(args[0]);
        end = AS_NUMBER(args[1]);
        step = AS_NUMBER(args[2]);
    }
    return OBJ_VAL(tensorArange(start, end, step));
}

Value torchLinspaceNative(int argCount, Value* args) {
    if (argCount < 2) {
        runtimeError("torch.linspace(start, end, steps=100) requires at least 2 arguments.");
        return NONE_VAL;
    }
    double start = AS_NUMBER(args[0]);
    double end = AS_NUMBER(args[1]);
    int64_t steps = (argCount >= 3 && IS_NUMBER(args[2])) ? (int64_t)AS_NUMBER(args[2]) : 100;
    return OBJ_VAL(tensorLinspace(start, end, steps));
}

Value torchEyeNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_NUMBER(args[0])) {
        runtimeError("torch.eye(n) requires an integer dimension.");
        return NONE_VAL;
    }
    return OBJ_VAL(tensorEye((int64_t)AS_NUMBER(args[0])));
}

Value torchFullNative(int argCount, Value* args) {
    if (argCount < 2) {
        runtimeError("torch.full(shape, fill_value) requires shape and fill value.");
        return NONE_VAL;
    }
    int ndim = 0;
    int64_t shape[8];
    if (IS_LIST(args[0])) {
        extractShape(1, args, &ndim, shape);
    } else {
        ndim = 1;
        shape[0] = (int64_t)AS_NUMBER(args[0]);
    }
    double fillVal = AS_NUMBER(args[1]);
    return OBJ_VAL(tensorFull(ndim, shape, fillVal));
}

Value torchEmptyNative(int argCount, Value* args) {
    return torchZerosNative(argCount, args);
}

Value torchMatmulNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_TENSOR(args[0]) || !IS_TENSOR(args[1])) {
        runtimeError("torch.matmul(a, b) requires 2 tensor arguments.");
        return NONE_VAL;
    }
    ObjTensor* a = AS_TENSOR(args[0]);
    ObjTensor* b = AS_TENSOR(args[1]);
    if (a->requiresGrad || b->requiresGrad) {
        return OBJ_VAL(autogradMatMul(a, b));
    }
    return OBJ_VAL(tensorMatmul(a, b));
}

Value torchAddNative(int argCount, Value* args) {
    if (argCount < 2) { runtimeError("torch.add() requires 2 arguments."); return NONE_VAL; }
    if (IS_TENSOR(args[0]) && IS_TENSOR(args[1])) {
        return OBJ_VAL(autogradAdd(AS_TENSOR(args[0]), AS_TENSOR(args[1])));
    }
    if (IS_TENSOR(args[0]) && IS_NUMBER(args[1])) {
        ObjTensor* a = AS_TENSOR(args[0]);
        double s = AS_NUMBER(args[1]);
        ObjTensor* out = newTensor(a->ndim, a->shape);
        for (int64_t i = 0; i < a->totalElements; i++) out->data[i] = a->data[i] + s;
        return OBJ_VAL(out);
    }
    return NONE_VAL;
}

Value torchSubNative(int argCount, Value* args) {
    if (argCount < 2) { runtimeError("torch.sub() requires 2 arguments."); return NONE_VAL; }
    if (IS_TENSOR(args[0]) && IS_TENSOR(args[1])) {
        return OBJ_VAL(autogradSub(AS_TENSOR(args[0]), AS_TENSOR(args[1])));
    }
    if (IS_TENSOR(args[0]) && IS_NUMBER(args[1])) {
        ObjTensor* a = AS_TENSOR(args[0]);
        double s = AS_NUMBER(args[1]);
        ObjTensor* out = newTensor(a->ndim, a->shape);
        for (int64_t i = 0; i < a->totalElements; i++) out->data[i] = a->data[i] - s;
        return OBJ_VAL(out);
    }
    return NONE_VAL;
}

Value torchMulNative(int argCount, Value* args) {
    if (argCount < 2) { runtimeError("torch.mul() requires 2 arguments."); return NONE_VAL; }
    if (IS_TENSOR(args[0]) && IS_TENSOR(args[1])) {
        return OBJ_VAL(autogradMul(AS_TENSOR(args[0]), AS_TENSOR(args[1])));
    }
    if (IS_TENSOR(args[0]) && IS_NUMBER(args[1])) {
        ObjTensor* a = AS_TENSOR(args[0]);
        ObjTensor* out = newTensor(a->ndim, a->shape);
        simdVectorScale(a->data, AS_NUMBER(args[1]), out->data, (size_t)a->totalElements);
        return OBJ_VAL(out);
    }
    return NONE_VAL;
}

Value torchDivNative(int argCount, Value* args) {
    if (argCount < 2) { runtimeError("torch.div() requires 2 arguments."); return NONE_VAL; }
    if (IS_TENSOR(args[0]) && IS_TENSOR(args[1])) {
        return OBJ_VAL(autogradDiv(AS_TENSOR(args[0]), AS_TENSOR(args[1])));
    }
    if (IS_TENSOR(args[0]) && IS_NUMBER(args[1])) {
        ObjTensor* a = AS_TENSOR(args[0]);
        double s = AS_NUMBER(args[1]);
        double inv = fabs(s) > 1e-15 ? (1.0 / s) : 0.0;
        ObjTensor* out = newTensor(a->ndim, a->shape);
        simdVectorScale(a->data, inv, out->data, (size_t)a->totalElements);
        return OBJ_VAL(out);
    }
    return NONE_VAL;
}

Value torchDotNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_TENSOR(args[0]) || !IS_TENSOR(args[1])) {
        runtimeError("torch.dot() requires 2 tensor arguments.");
        return NONE_VAL;
    }
    ObjTensor* a = AS_TENSOR(args[0]);
    ObjTensor* b = AS_TENSOR(args[1]);
    int64_t count = a->totalElements < b->totalElements ? a->totalElements : b->totalElements;
    return FLOAT_VAL(simdVectorDot(a->data, b->data, (size_t)count));
}

Value torchNegNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.neg() requires a tensor argument.");
        return NONE_VAL;
    }
    return OBJ_VAL(autogradNeg(AS_TENSOR(args[0])));
}

Value torchArgmaxNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) return INT_VAL(0);
    ObjTensor* a = AS_TENSOR(args[0]);
    return INT_VAL(simdVectorArgmax(a->data, (size_t)a->totalElements));
}

Value torchArgminNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) return INT_VAL(0);
    ObjTensor* a = AS_TENSOR(args[0]);
    return INT_VAL(simdVectorArgmin(a->data, (size_t)a->totalElements));
}

Value torchTopkNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_TENSOR(args[0]) || !IS_INT(args[1])) {
        runtimeError("torch.topk(input, k) requires a tensor and an integer k.");
        return NONE_VAL;
    }
    ObjTensor* t = AS_TENSOR(args[0]);
    int64_t k = AS_INT(args[1]);
    if (k > t->totalElements) k = t->totalElements;
    if (k < 0) k = 0;
    int64_t shape[1] = { k };
    ObjTensor* vals = newTensor(1, shape);
    push(OBJ_VAL(vals));
    int64_t* idxs = (int64_t*)malloc(sizeof(int64_t) * (k > 0 ? (size_t)k : 1));
    if (idxs) simdVectorTopK(t->data, (size_t)t->totalElements, (size_t)k, vals->data, idxs);
    ObjList* idxList = newList();
    push(OBJ_VAL(idxList));
    for (int64_t i = 0; i < k; i++) listAppend(idxList, INT_VAL(idxs ? idxs[i] : 0));
    free(idxs);
    ObjDict* res = newDict();
    push(OBJ_VAL(res));
    dictSet(res, OBJ_VAL(copyString("values", 6)), OBJ_VAL(vals));
    dictSet(res, OBJ_VAL(copyString("indices", 7)), OBJ_VAL(idxList));
    pop(); pop(); pop();
    return OBJ_VAL(res);
}

Value torchZerosLikeNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) { runtimeError("zeros_like requires a tensor."); return NONE_VAL; }
    ObjTensor* a = AS_TENSOR(args[0]);
    return OBJ_VAL(tensorZeros(a->ndim, a->shape));
}

Value torchOnesLikeNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) { runtimeError("ones_like requires a tensor."); return NONE_VAL; }
    ObjTensor* a = AS_TENSOR(args[0]);
    return OBJ_VAL(tensorOnes(a->ndim, a->shape));
}

Value torchRandnLikeNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) { runtimeError("randn_like requires a tensor."); return NONE_VAL; }
    ObjTensor* a = AS_TENSOR(args[0]);
    return OBJ_VAL(tensorRandn(a->ndim, a->shape));
}

Value torchEmptyLikeNative(int argCount, Value* args) {
    return torchZerosLikeNative(argCount, args);
}

Value torchFullLikeNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_TENSOR(args[0]) || !IS_NUMBER(args[1])) {
        runtimeError("full_like(tensor, fill_value) requires a tensor and a scalar value.");
        return NONE_VAL;
    }
    ObjTensor* a = AS_TENSOR(args[0]);
    return OBJ_VAL(tensorFull(a->ndim, a->shape, AS_NUMBER(args[1])));
}

Value torchCosineSimilarityNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_TENSOR(args[0]) || !IS_TENSOR(args[1])) {
        runtimeError("torch.cosine_similarity(x1, x2) requires 2 tensors.");
        return FLOAT_VAL(0.0);
    }
    ObjTensor* a = AS_TENSOR(args[0]);
    ObjTensor* b = AS_TENSOR(args[1]);
    int64_t count = a->totalElements < b->totalElements ? a->totalElements : b->totalElements;
    return FLOAT_VAL(simdVectorCosineSimilarity(a->data, b->data, (size_t)count));
}

Value torchClampNative(int argCount, Value* args) {
    if (argCount < 3 || !IS_TENSOR(args[0])) {
        runtimeError("torch.clamp(tensor, min, max) requires a tensor and min/max values.");
        return NONE_VAL;
    }
    double minVal = AS_NUMBER(args[1]);
    double maxVal = AS_NUMBER(args[2]);
    return OBJ_VAL(tensorClamp(AS_TENSOR(args[0]), minVal, maxVal));
}

Value torchFlattenNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.flatten(tensor, start_dim=0) requires a tensor.");
        return NONE_VAL;
    }
    int startDim = (argCount >= 2 && IS_INT(args[1])) ? (int)AS_INT(args[1]) : 0;
    return OBJ_VAL(tensorFlatten(AS_TENSOR(args[0]), startDim));
}

Value torchReshapeNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_TENSOR(args[0])) {
        runtimeError("torch.reshape(tensor, shape) requires a tensor and shape.");
        return NONE_VAL;
    }
    ObjTensor* t = AS_TENSOR(args[0]);
    int ndim = 0;
    int64_t shape[8];
    if (IS_LIST(args[1])) {
        extractShape(1, args + 1, &ndim, shape);
    } else {
        extractShape(argCount - 1, args + 1, &ndim, shape);
    }
    return OBJ_VAL(tensorReshape(t, ndim, shape));
}

Value torchSqueezeNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.squeeze(tensor, dim=None) requires a tensor.");
        return NONE_VAL;
    }
    int dim = (argCount >= 2 && IS_INT(args[1])) ? (int)AS_INT(args[1]) : -1;
    return OBJ_VAL(tensorSqueeze(AS_TENSOR(args[0]), dim));
}

Value torchUnsqueezeNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_TENSOR(args[0]) || !IS_INT(args[1])) {
        runtimeError("torch.unsqueeze(tensor, dim) requires a tensor and integer dimension.");
        return NONE_VAL;
    }
    return OBJ_VAL(tensorUnsqueeze(AS_TENSOR(args[0]), (int)AS_INT(args[1])));
}

Value torchTransposeNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.transpose(tensor) requires a tensor.");
        return NONE_VAL;
    }
    return OBJ_VAL(tensorTranspose(AS_TENSOR(args[0])));
}

Value torchExpNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) return NONE_VAL;
    return OBJ_VAL(autogradExp(AS_TENSOR(args[0])));
}

Value torchLogNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) return NONE_VAL;
    return OBJ_VAL(autogradLog(AS_TENSOR(args[0])));
}

Value torchSqrtNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) return NONE_VAL;
    return OBJ_VAL(autogradSqrt(AS_TENSOR(args[0])));
}

Value torchAbsNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) return NONE_VAL;
    return OBJ_VAL(autogradAbs(AS_TENSOR(args[0])));
}

Value torchPowNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_TENSOR(args[0]) || !IS_NUMBER(args[1])) return NONE_VAL;
    return OBJ_VAL(autogradPow(AS_TENSOR(args[0]), AS_NUMBER(args[1])));
}

Value torchSinNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) return NONE_VAL;
    return OBJ_VAL(autogradSin(AS_TENSOR(args[0])));
}

Value torchCosNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) return NONE_VAL;
    return OBJ_VAL(autogradCos(AS_TENSOR(args[0])));
}

Value torchTanhNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) return NONE_VAL;
    return OBJ_VAL(autogradTanh(AS_TENSOR(args[0])));
}

Value torchSigmoidNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) return NONE_VAL;
    return OBJ_VAL(autogradSigmoid(AS_TENSOR(args[0])));
}

Value torchReLUNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) return NONE_VAL;
    return OBJ_VAL(autogradReLU(AS_TENSOR(args[0])));
}

Value torchSoftmaxNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) return NONE_VAL;
    int dim = (argCount >= 2 && IS_INT(args[1])) ? (int)AS_INT(args[1]) : -1;
    return OBJ_VAL(autogradSoftmax(AS_TENSOR(args[0]), dim));
}

Value torchSumNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) return NONE_VAL;
    ObjTensor* t = AS_TENSOR(args[0]);
    if (t->requiresGrad) return OBJ_VAL(autogradSum(t));
    return FLOAT_VAL(tensorSum(t));
}

Value torchMeanNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) return NONE_VAL;
    ObjTensor* t = AS_TENSOR(args[0]);
    if (t->requiresGrad) return OBJ_VAL(autogradMean(t));
    return FLOAT_VAL(tensorMean(t));
}

Value torchMaxNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) return NONE_VAL;
    return FLOAT_VAL(tensorMax(AS_TENSOR(args[0])));
}

Value torchMinNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) return NONE_VAL;
    return FLOAT_VAL(tensorMin(AS_TENSOR(args[0])));
}

Value torchNormNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) return NONE_VAL;
    double p = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 2.0;
    return FLOAT_VAL(tensorNorm(AS_TENSOR(args[0]), p));
}

Value torchManualSeedNative(int argCount, Value* args) {
    unsigned int seed = (argCount >= 1 && IS_NUMBER(args[0])) ? (unsigned int)AS_NUMBER(args[0]) : 42;
    srand(seed);
    return NONE_VAL;
}

Value torchNoGradNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(tKeyStr("__enter__")), NONE_VAL);
    dictSet(d, OBJ_VAL(tKeyStr("__exit__")), NONE_VAL);
    return pop();
}

Value torchSaveNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[1])) {
        runtimeError("torch.save(obj, filepath) requires an object and filepath.");
        return NONE_VAL;
    }
    const char* path = AS_CSTRING(args[1]);
    FILE* f = fopen(path, "wb");
    if (f == NULL) {
        runtimeError("Cannot open file '%s' for saving.", path);
        return NONE_VAL;
    }

    if (IS_TENSOR(args[0])) {
        ObjTensor* t = AS_TENSOR(args[0]);
        fprintf(f, "TENSOR %d\n", t->ndim);
        for (int i = 0; i < t->ndim; i++) fprintf(f, "%lld ", (long long)t->shape[i]);
        fprintf(f, "\n");
        for (int64_t i = 0; i < t->totalElements; i++) fprintf(f, "%.8f ", t->data[i]);
        fprintf(f, "\n");
    } else {
        fprintf(f, "GENERIC OK\n");
    }
    fclose(f);
    return BOOL_VAL(true);
}

Value torchLoadNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("torch.load(filepath) requires a filepath.");
        return NONE_VAL;
    }
    const char* path = AS_CSTRING(args[0]);
    FILE* f = fopen(path, "rb");
    if (f == NULL) {
        runtimeError("Cannot open file '%s' for loading.", path);
        return NONE_VAL;
    }

    char header[64] = {0};
    int ndim = 1;
    if (fscanf(f, "%63s %d", header, &ndim) == 2 && strcmp(header, "TENSOR") == 0) {
        int64_t shape[8];
        for (int i = 0; i < ndim && i < 8; i++) {
            long long dimVal = 0;
            if (fscanf(f, "%lld", &dimVal) == 1) shape[i] = dimVal;
        }
        ObjTensor* t = newTensor(ndim, shape);
        for (int64_t i = 0; i < t->totalElements; i++) {
            double v = 0.0;
            if (fscanf(f, "%lf", &v) == 1) t->data[i] = v;
        }
        fclose(f);
        return OBJ_VAL(t);
    }
    fclose(f);
    return NONE_VAL;
}

Value torchCudaIsAvailableNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return BOOL_VAL(gpuIsAvailable());
}

Value torchCudaDeviceCountNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return INT_VAL(gpuGetDeviceCount());
}

Value torchCudaDeviceNameNative(int argCount, Value* args) {
    int idx = (argCount >= 1 && IS_INT(args[0])) ? (int)AS_INT(args[0]) : 0;
    const char* name = gpuGetDeviceName(idx);
    return OBJ_VAL(copyString(name, (int)strlen(name)));
}

Value torchAutogradBackwardNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) return NONE_VAL;
    autogradBackward(AS_TENSOR(args[0]));
    return NONE_VAL;
}

Value torchAutogradZeroGradNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) return NONE_VAL;
    autogradZeroGrad(AS_TENSOR(args[0]));
    return NONE_VAL;
}

Value torchAutogradGradNative(int argCount, Value* args) {
    if (argCount >= 1 && IS_TENSOR(args[0])) {
        autogradBackward(AS_TENSOR(args[0]));
        if (argCount >= 2 && IS_TENSOR(args[1])) {
            ObjTensor* inp = AS_TENSOR(args[1]);
            return inp->grad ? OBJ_VAL(inp->grad) : NONE_VAL;
        }
    }
    return NONE_VAL;
}

Value torchAutogradSetGradEnabledNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return BOOL_VAL(true);
}

Value torchDataTensorDatasetNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_TENSOR(args[0]) || !IS_TENSOR(args[1])) {
        runtimeError("TensorDataset(x, y) requires 2 tensors.");
        return NONE_VAL;
    }
    ObjTensor* x = AS_TENSOR(args[0]);
    ObjTensor* y = AS_TENSOR(args[1]);
    int64_t len = x->ndim > 0 ? x->shape[0] : 0;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(tKeyStr("type")), OBJ_VAL(tKeyStr("TensorDataset")));
    dictSet(d, OBJ_VAL(tKeyStr("x")), OBJ_VAL(x));
    dictSet(d, OBJ_VAL(tKeyStr("y")), OBJ_VAL(y));
    dictSet(d, OBJ_VAL(tKeyStr("length")), INT_VAL(len));
    return pop();
}

Value torchDataDataLoaderNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_DICT(args[0])) {
        runtimeError("DataLoader(dataset, batch_size=32, shuffle=True) requires a dataset dictionary.");
        return NONE_VAL;
    }
    ObjDict* ds = AS_DICT(args[0]);
    int64_t batchSize = (argCount >= 2 && IS_NUMBER(args[1])) ? (int64_t)AS_NUMBER(args[1]) : 32;
    if (batchSize <= 0) batchSize = 1;

    Value xVal, yVal;
    if (!dictGet(ds, OBJ_VAL(tKeyStr("x")), &xVal) || !IS_TENSOR(xVal) ||
        !dictGet(ds, OBJ_VAL(tKeyStr("y")), &yVal) || !IS_TENSOR(yVal)) {
        runtimeError("Dataset is missing feature or target tensors.");
        return NONE_VAL;
    }

    ObjTensor* x = AS_TENSOR(xVal);
    ObjTensor* y = AS_TENSOR(yVal);
    int64_t total = x->ndim > 0 ? x->shape[0] : 0;
    int64_t featureDim = x->ndim > 1 ? x->shape[1] : 1;
    int64_t targetDim = y->ndim > 1 ? y->shape[1] : 1;

    ObjList* batches = newList();
    push(OBJ_VAL(batches));

    for (int64_t i = 0; i < total; i += batchSize) {
        int64_t curBatch = (i + batchSize <= total) ? batchSize : (total - i);
        int64_t bxShape[] = {curBatch, featureDim};
        int64_t byShape[] = {curBatch, targetDim};
        ObjTensor* bx = newTensor(2, bxShape);
        push(OBJ_VAL(bx));
        ObjTensor* by = newTensor(2, byShape);
        push(OBJ_VAL(by));

        memcpy(bx->data, x->data + (i * featureDim), sizeof(double) * (size_t)(curBatch * featureDim));
        memcpy(by->data, y->data + (i * targetDim), sizeof(double) * (size_t)(curBatch * targetDim));

        ObjList* pair = newList();
        push(OBJ_VAL(pair));
        listAppend(pair, OBJ_VAL(bx));
        listAppend(pair, OBJ_VAL(by));
        listAppend(batches, OBJ_VAL(pair));
        pop(); // pair
        pop(); // by
        pop(); // bx
    }

    return pop(); // batches
}

Value torchDataRandomSplitNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_DICT(args[0]) || !IS_LIST(args[1])) {
        runtimeError("random_split(dataset, lengths) requires a dataset dictionary and a list of split lengths.");
        return NONE_VAL;
    }
    ObjDict* ds = AS_DICT(args[0]);
    ObjList* lengthsList = AS_LIST(args[1]);

    Value xVal, yVal;
    if (!dictGet(ds, OBJ_VAL(tKeyStr("x")), &xVal) || !IS_TENSOR(xVal) ||
        !dictGet(ds, OBJ_VAL(tKeyStr("y")), &yVal) || !IS_TENSOR(yVal)) {
        runtimeError("Dataset is missing feature or target tensors.");
        return NONE_VAL;
    }
    ObjTensor* x = AS_TENSOR(xVal);
    ObjTensor* y = AS_TENSOR(yVal);
    int64_t total = x->ndim > 0 ? x->shape[0] : 0;
    int64_t featureDim = x->ndim > 1 ? x->shape[1] : 1;
    int64_t targetDim = y->ndim > 1 ? y->shape[1] : 1;

    ObjList* subsets = newList();
    push(OBJ_VAL(subsets));

    int64_t offset = 0;
    for (int i = 0; i < lengthsList->items.count; i++) {
        Value lenVal = lengthsList->items.values[i];
        int64_t splitLen = IS_NUMBER(lenVal) ? (int64_t)AS_NUMBER(lenVal) : 0;
        if (splitLen < 0) splitLen = 0;
        if (offset + splitLen > total) splitLen = total - offset;
        if (splitLen < 0) splitLen = 0;

        int64_t subXShape[] = {splitLen, featureDim};
        int64_t subYShape[] = {splitLen, targetDim};
        ObjTensor* subX = newTensor(2, subXShape);
        push(OBJ_VAL(subX));
        ObjTensor* subY = newTensor(2, subYShape);
        push(OBJ_VAL(subY));

        if (splitLen > 0) {
            memcpy(subX->data, x->data + (offset * featureDim), sizeof(double) * (size_t)(splitLen * featureDim));
            memcpy(subY->data, y->data + (offset * targetDim), sizeof(double) * (size_t)(splitLen * targetDim));
        }

        ObjDict* subDs = newDict();
        push(OBJ_VAL(subDs));
        dictSet(subDs, OBJ_VAL(tKeyStr("type")), OBJ_VAL(tKeyStr("TensorDataset")));
        dictSet(subDs, OBJ_VAL(tKeyStr("x")), OBJ_VAL(subX));
        dictSet(subDs, OBJ_VAL(tKeyStr("y")), OBJ_VAL(subY));
        dictSet(subDs, OBJ_VAL(tKeyStr("length")), INT_VAL(splitLen));

        listAppend(subsets, OBJ_VAL(subDs));
        pop(); // subDs
        pop(); // subY
        pop(); // subX

        offset += splitLen;
    }

    return pop(); // subsets
}

// === RUDY NN OPTIMIZATION: native transformer ops ===
Value torchRmsNormNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_TENSOR(args[0]) || !IS_TENSOR(args[1])) {
        runtimeError("torch.rms_norm(input, weight, [eps]) requires 2 tensor arguments.");
        return NONE_VAL;
    }
    ObjTensor* in = AS_TENSOR(args[0]);
    ObjTensor* w = AS_TENSOR(args[1]);
    double eps = (argCount >= 3 && IS_NUMBER(args[2])) ? AS_NUMBER(args[2]) : 1e-6;
    int64_t lastDim = in->shape[in->ndim - 1];
    if (w->totalElements != lastDim) {
        runtimeError("rms_norm: weight size must match last dim.");
        return NONE_VAL;
    }
    ObjTensor* out = newTensor(in->ndim, in->shape);
    push(OBJ_VAL(out));
    const double* src = in->data;
    const double* wdata = w->data;
    double* dst = out->data;
    int64_t rows = in->totalElements / lastDim;
    for (int64_t r = 0; r < rows; r++) {
        const double* srow = src + r * lastDim;
        double* drow = dst + r * lastDim;
        double sum = 0.0;
        for (int64_t i = 0; i < lastDim; i++) sum += srow[i] * srow[i];
        double inv = 1.0 / sqrt(sum / (double)lastDim + eps);
        for (int64_t i = 0; i < lastDim; i++) drow[i] = srow[i] * inv * wdata[i];
    }
    return pop();
}

Value torchLinearNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_TENSOR(args[0]) || !IS_TENSOR(args[1])) {
        runtimeError("torch.linear(input, weight, [bias]) requires tensor arguments.");
        return NONE_VAL;
    }
    ObjTensor* in = AS_TENSOR(args[0]);
    ObjTensor* w = AS_TENSOR(args[1]);
    ObjTensor* bias = (argCount >= 3 && IS_TENSOR(args[2])) ? AS_TENSOR(args[2]) : NULL;
    if (w->ndim != 2) {
        runtimeError("torch.linear: weight must be 2D [out_features, in_features].");
        return NONE_VAL;
    }
    int64_t outFeat = w->shape[0];
    int64_t inFeat = w->shape[1];
    int64_t inLast = in->shape[in->ndim - 1];
    if (inLast != inFeat) {
        runtimeError("torch.linear: shape mismatch.");
        return NONE_VAL;
    }
    int64_t outShape[8];
    for (int i = 0; i < in->ndim; i++) outShape[i] = in->shape[i];
    outShape[in->ndim - 1] = outFeat;
    ObjTensor* out = newTensor(in->ndim, outShape);
    push(OBJ_VAL(out));
    const double* idata = in->data;
    const double* wdata = w->data;
    const double* bdata = bias ? bias->data : NULL;
    double* odata = out->data;
    int64_t rows = in->totalElements / inFeat;
    for (int64_t r = 0; r < rows; r++) {
        const double* irow = idata + r * inFeat;
        double* orow = odata + r * outFeat;
        for (int64_t o = 0; o < outFeat; o++) {
            double sum = bdata ? bdata[o] : 0.0;
            const double* wrow = wdata + o * inFeat;
            for (int64_t i = 0; i < inFeat; i++) sum += irow[i] * wrow[i];
            orow[o] = sum;
        }
    }
    return pop();
}

Value torchSiluNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.silu(input) requires a tensor.");
        return NONE_VAL;
    }
    ObjTensor* in = AS_TENSOR(args[0]);
    ObjTensor* out = newTensor(in->ndim, in->shape);
    push(OBJ_VAL(out));
    const double* src = in->data;
    double* dst = out->data;
    for (int64_t i = 0; i < in->totalElements; i++) {
        double x = src[i];
        dst[i] = x / (1.0 + exp(-x));
    }
    return pop();
}

// === NATIVE SAFETENSORS READER ===
// torch.load_safetensors(path) -> dict of name -> tensor
// Single file read, F16/BF16/F32/I32/I64/U8 -> double tensors.

static double st_f16_to_f64(uint16_t h) {
    uint32_t sign = (h >> 15) & 1u;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    double v;
    if (exp == 0) {
        v = mant * (1.0 / 16777216.0);
    } else if (exp == 31) {
        /* NaN / +Inf via bit patterns (avoids MSVC C4756 constant-folding). */
        union { uint64_t bits; double d; } u;
        u.bits = mant ? 0x7FF8000000000000ULL : 0x7FF0000000000000ULL;
        v = u.d;
    } else {
        v = (1.0 + mant / 1024.0) * pow(2.0, (int)exp - 15);
    }
    return sign ? -v : v;
}

static double st_bf16_to_f64(uint16_t h) {
    uint32_t bits = ((uint32_t)h) << 16;
    float f;
    memcpy(&f, &bits, 4);
    return (double)f;
}

typedef struct {
    char name[256];
    char dtype[16];
    int64_t shape[8];
    int ndim;
    uint64_t data_begin;
    uint64_t data_end;
} STTensorMeta;

static int st_parse_header(const char* json, size_t len, STTensorMeta** out_metas, int* out_count) {
    int count = 0;
    const char* p = json;
    const char* end = json + len;
    while (p < end) {
        p = strstr(p, "\"dtype\"");
        if (!p || p >= end) break;
        count++;
        p += 7;
    }
    if (count == 0) return -1;
    STTensorMeta* metas = (STTensorMeta*)calloc(count, sizeof(STTensorMeta));
    if (!metas) return -1;
    p = json;
    int idx = 0;
    while (p < end && idx < count) {
        const char* name_start = strchr(p, '"');
        if (!name_start || name_start >= end) break;
        name_start++;
        const char* name_end = strchr(name_start, '"');
        if (!name_end || name_end >= end) break;
        size_t name_len = name_end - name_start;
        if (name_len >= sizeof(metas[idx].name)) name_len = sizeof(metas[idx].name) - 1;
        if (name_len == 12 && strncmp(name_start, "__metadata__", 12) == 0) {
            p = name_end + 1;
            int depth = 0;
            while (p < end) {
                if (*p == '{') depth++;
                else if (*p == '}') { depth--; if (depth <= 0) { p++; break; } }
                p++;
            }
            continue;
        }
        memcpy(metas[idx].name, name_start, name_len);
        metas[idx].name[name_len] = '\0';
        const char* dtype_key = strstr(name_end, "\"dtype\"");
        if (!dtype_key || dtype_key >= end) break;
        const char* dtype_val = strchr(dtype_key + 7, '"');
        if (!dtype_val) break;
        dtype_val++;
        const char* dtype_end = strchr(dtype_val, '"');
        if (!dtype_end) break;
        size_t dtype_len = dtype_end - dtype_val;
        if (dtype_len >= sizeof(metas[idx].dtype)) dtype_len = sizeof(metas[idx].dtype) - 1;
        memcpy(metas[idx].dtype, dtype_val, dtype_len);
        metas[idx].dtype[dtype_len] = '\0';
        const char* shape_key = strstr(dtype_end, "\"shape\"");
        if (!shape_key || shape_key >= end) break;
        const char* shape_start = strchr(shape_key + 7, '[');
        if (!shape_start) break;
        shape_start++;
        metas[idx].ndim = 0;
        const char* sp = shape_start;
        while (sp < end && *sp != ']' && metas[idx].ndim < 8) {
            while (sp < end && (*sp == ' ' || *sp == ',')) sp++;
            if (sp < end && *sp == ']') break;
            char* num_end;
            long long dim = strtoll(sp, &num_end, 10);
            if (num_end == sp) break;
            metas[idx].shape[metas[idx].ndim++] = dim;
            sp = num_end;
        }
        /* Skip tensors whose rank exceeds the 8-dim shape capacity. */
        while (sp < end && *sp == ' ') sp++;
        if (metas[idx].ndim == 8 && sp < end && *sp != ']') {
            p = sp;
            continue;
        }
        const char* off_key = strstr(sp, "\"data_offsets\"");
        if (!off_key || off_key >= end) break;
        const char* off_start = strchr(off_key + 14, '[');
        if (!off_start) break;
        off_start++;
        char* num_end;
        metas[idx].data_begin = strtoull(off_start, &num_end, 10);
        const char* comma = strchr(num_end, ',');
        if (!comma) break;
        metas[idx].data_end = strtoull(comma + 1, &num_end, 10);
        idx++;
        p = num_end;
    }
    *out_metas = metas;
    *out_count = idx;
    return 0;
}

static size_t st_dtype_size(const char* dtype) {
    if (strcmp(dtype, "F16") == 0 || strcmp(dtype, "BF16") == 0) return 2;
    if (strcmp(dtype, "F32") == 0) return 4;
    if (strcmp(dtype, "I64") == 0) return 8;
    if (strcmp(dtype, "I32") == 0) return 4;
    if (strcmp(dtype, "U8") == 0) return 1;
    return 0;
}

Value torchLoadSafetensorsNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("torch.load_safetensors(path) requires a filepath string.");
        return NONE_VAL;
    }
    const char* path = AS_CSTRING(args[0]);
    FILE* f = fopen(path, "rb");
    if (!f) {
        runtimeError("Cannot open safetensors file '%s'.", path);
        return NONE_VAL;
    }
    fseek(f, 0, SEEK_END);
    long fsize = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (fsize < 8) { fclose(f); runtimeError("File too small."); return NONE_VAL; }
    uint8_t* buf = (uint8_t*)malloc((size_t)fsize + 1);
    if (!buf) { fclose(f); runtimeError("Out of memory."); return NONE_VAL; }
    if (fread(buf, 1, fsize, f) != (size_t)fsize) { free(buf); fclose(f); runtimeError("Read failed."); return NONE_VAL; }
    fclose(f);
    buf[fsize] = '\0'; /* keep strstr/strchr bounded inside the buffer */

    uint64_t header_len = 0;
    for (int i = 0; i < 8; i++) header_len |= ((uint64_t)buf[i]) << (i * 8);
    if (header_len > (uint64_t)fsize - 8) { free(buf); runtimeError("Invalid header length."); return NONE_VAL; }

    STTensorMeta* metas = NULL;
    int count = 0;
    if (st_parse_header((const char*)(buf + 8), (size_t)header_len, &metas, &count) != 0 || count == 0) {
        free(metas);
        free(buf);
        runtimeError("Failed to parse safetensors header.");
        return NONE_VAL;
    }

    uint64_t payload_size = (uint64_t)fsize - 8 - header_len;
    uint8_t* tensor_data = buf + 8 + header_len;
    ObjDict* result = newDict();
    push(OBJ_VAL(result));

    for (int i = 0; i < count; i++) {
        STTensorMeta* m = &metas[i];
        int64_t n = 1;
        for (int d = 0; d < m->ndim; d++) {
            if (m->shape[d] <= 0 || n > INT64_MAX / m->shape[d]) { n = -1; break; }
            n *= m->shape[d];
        }
        size_t el_size = st_dtype_size(m->dtype);
        if (el_size == 0 || n <= 0) continue;
        /* Reject segments that underflow, overflow, or extend past the payload. */
        if (m->data_begin >= m->data_end) continue;
        if (m->data_end > payload_size) continue;
        if (m->data_end - m->data_begin < (uint64_t)n * el_size) continue;

        ObjTensor* t = newTensor(m->ndim, m->shape);
        push(OBJ_VAL(t));
        const uint8_t* src = tensor_data + m->data_begin;
        double* dst = t->data;

        if (strcmp(m->dtype, "F16") == 0) {
            for (int64_t j = 0; j < n; j++) { uint16_t v; memcpy(&v, src + j*2, 2); dst[j] = st_f16_to_f64(v); }
        } else if (strcmp(m->dtype, "BF16") == 0) {
            for (int64_t j = 0; j < n; j++) { uint16_t v; memcpy(&v, src + j*2, 2); dst[j] = st_bf16_to_f64(v); }
        } else if (strcmp(m->dtype, "F32") == 0) {
            for (int64_t j = 0; j < n; j++) { float fv; memcpy(&fv, src + j*4, 4); dst[j] = (double)fv; }
        } else if (strcmp(m->dtype, "I64") == 0) {
            for (int64_t j = 0; j < n; j++) { int64_t v; memcpy(&v, src + j*8, 8); dst[j] = (double)v; }
        } else if (strcmp(m->dtype, "I32") == 0) {
            for (int64_t j = 0; j < n; j++) { int32_t v; memcpy(&v, src + j*4, 4); dst[j] = (double)v; }
        } else if (strcmp(m->dtype, "U8") == 0) {
            for (int64_t j = 0; j < n; j++) dst[j] = (double)src[j];
        }

        dictSet(result, OBJ_VAL(copyString(m->name, (int)strlen(m->name))), OBJ_VAL(t));
        pop(); // t (now referenced by dict)
    }

    free(metas);
    free(buf);
    return pop(); // result
}

Value torchListSafetensorsNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("torch.list_safetensors(path) requires a filepath string.");
        return NONE_VAL;
    }
    const char* path = AS_CSTRING(args[0]);
    FILE* f = fopen(path, "rb");
    if (!f) {
        runtimeError("Cannot open safetensors file '%s'.", path);
        return NONE_VAL;
    }
    uint8_t hlen_buf[8];
    if (fread(hlen_buf, 1, 8, f) != 8) { fclose(f); runtimeError("Read failed."); return NONE_VAL; }
    uint64_t header_len = 0;
    for (int i = 0; i < 8; i++) header_len |= ((uint64_t)hlen_buf[i]) << (i * 8);
    char* json = (char*)malloc((size_t)header_len + 1);
    if (!json) { fclose(f); runtimeError("Out of memory."); return NONE_VAL; }
    if (fread(json, 1, (size_t)header_len, f) != (size_t)header_len) { free(json); fclose(f); runtimeError("Read failed."); return NONE_VAL; }
    fclose(f);
    json[header_len] = '\0';

    STTensorMeta* metas = NULL;
    int count = 0;
    if (st_parse_header(json, (size_t)header_len, &metas, &count) != 0) {
        free(json);
        runtimeError("Failed to parse header.");
        return NONE_VAL;
    }
    free(json);

    ObjList* names = newList();
    push(OBJ_VAL(names));
    for (int i = 0; i < count; i++) {
        listAppend(names, OBJ_VAL(copyString(metas[i].name, (int)strlen(metas[i].name))));
    }
    free(metas);
    return pop();
}
// === END NATIVE SAFETENSORS READER ===

// === END RUDY NN OPTIMIZATION ===

void registerTorchModule(void) {
    ObjModule* torchMod = getOrCreateModule("torch");

    // Factories
    defineNativeInTable(&torchMod->globals, "tensor", torchTensorNative, -1);
    defineNativeInTable(&torchMod->globals, "zeros", torchZerosNative, -1);
    defineNativeInTable(&torchMod->globals, "ones", torchOnesNative, -1);
    defineNativeInTable(&torchMod->globals, "randn", torchRandnNative, -1);
    defineNativeInTable(&torchMod->globals, "rand", torchRandNative, -1);
    defineNativeInTable(&torchMod->globals, "randint", torchRandintNative, -1);
    defineNativeInTable(&torchMod->globals, "arange", torchArangeNative, -1);
    defineNativeInTable(&torchMod->globals, "linspace", torchLinspaceNative, -1);
    defineNativeInTable(&torchMod->globals, "eye", torchEyeNative, 1);
    defineNativeInTable(&torchMod->globals, "full", torchFullNative, 2);
    defineNativeInTable(&torchMod->globals, "empty", torchEmptyNative, -1);
    defineNativeInTable(&torchMod->globals, "zeros_like", torchZerosLikeNative, 1);
    defineNativeInTable(&torchMod->globals, "ones_like", torchOnesLikeNative, 1);
    defineNativeInTable(&torchMod->globals, "randn_like", torchRandnLikeNative, 1);
    defineNativeInTable(&torchMod->globals, "empty_like", torchEmptyLikeNative, 1);
    defineNativeInTable(&torchMod->globals, "full_like", torchFullLikeNative, 2);

    // Operations & Math
    defineNativeInTable(&torchMod->globals, "add", torchAddNative, 2);
    defineNativeInTable(&torchMod->globals, "sub", torchSubNative, 2);
    defineNativeInTable(&torchMod->globals, "mul", torchMulNative, 2);
    defineNativeInTable(&torchMod->globals, "div", torchDivNative, 2);
    defineNativeInTable(&torchMod->globals, "dot", torchDotNative, 2);
    defineNativeInTable(&torchMod->globals, "neg", torchNegNative, 1);
    defineNativeInTable(&torchMod->globals, "argmax", torchArgmaxNative, 1);
    defineNativeInTable(&torchMod->globals, "argmin", torchArgminNative, 1);
    defineNativeInTable(&torchMod->globals, "topk", torchTopkNative, 2);
    defineNativeInTable(&torchMod->globals, "where", torchWhereNative, 3);
    defineNativeInTable(&torchMod->globals, "clip", torchClampNative, 3);
    defineNativeInTable(&torchMod->globals, "cosine_similarity", torchCosineSimilarityNative, 2);
    defineNativeInTable(&torchMod->globals, "matmul", torchMatmulNative, 2);
    defineNativeInTable(&torchMod->globals, "mm", torchMatmulNative, 2);
    defineNativeInTable(&torchMod->globals, "bmm", torchMatmulNative, 2);
    defineNativeInTable(&torchMod->globals, "cat", torchCatNative, -1);
    defineNativeInTable(&torchMod->globals, "stack", torchStackNative, -1);
    defineNativeInTable(&torchMod->globals, "clamp", torchClampNative, 3);
    defineNativeInTable(&torchMod->globals, "flatten", torchFlattenNative, -1);
    defineNativeInTable(&torchMod->globals, "reshape", torchReshapeNative, -1);
    defineNativeInTable(&torchMod->globals, "view", torchReshapeNative, -1);
    defineNativeInTable(&torchMod->globals, "squeeze", torchSqueezeNative, -1);
    defineNativeInTable(&torchMod->globals, "unsqueeze", torchUnsqueezeNative, 2);
    defineNativeInTable(&torchMod->globals, "transpose", torchTransposeNative, 1);
    defineNativeInTable(&torchMod->globals, "t", torchTransposeNative, 1);
    defineNativeInTable(&torchMod->globals, "exp", torchExpNative, 1);
    defineNativeInTable(&torchMod->globals, "log", torchLogNative, 1);
    defineNativeInTable(&torchMod->globals, "sqrt", torchSqrtNative, 1);
    defineNativeInTable(&torchMod->globals, "abs", torchAbsNative, 1);
    defineNativeInTable(&torchMod->globals, "pow", torchPowNative, 2);
    defineNativeInTable(&torchMod->globals, "sin", torchSinNative, 1);
    defineNativeInTable(&torchMod->globals, "cos", torchCosNative, 1);
    defineNativeInTable(&torchMod->globals, "tanh", torchTanhNative, 1);
    defineNativeInTable(&torchMod->globals, "sigmoid", torchSigmoidNative, 1);
    defineNativeInTable(&torchMod->globals, "relu", torchReLUNative, 1);
    defineNativeInTable(&torchMod->globals, "softmax", torchSoftmaxNative, -1);
    defineNativeInTable(&torchMod->globals, "rms_norm", torchRmsNormNative, -1);
    defineNativeInTable(&torchMod->globals, "linear", torchLinearNative, -1);
    defineNativeInTable(&torchMod->globals, "silu", torchSiluNative, -1);
    defineNativeInTable(&torchMod->globals, "load_safetensors", torchLoadSafetensorsNative, 1);
    defineNativeInTable(&torchMod->globals, "list_safetensors", torchListSafetensorsNative, 1);
    defineNativeInTable(&torchMod->globals, "sum", torchSumNative, -1);
    defineNativeInTable(&torchMod->globals, "mean", torchMeanNative, -1);
    defineNativeInTable(&torchMod->globals, "max", torchMaxNative, -1);
    defineNativeInTable(&torchMod->globals, "min", torchMinNative, -1);
    defineNativeInTable(&torchMod->globals, "norm", torchNormNative, -1);

    // State & Engine
    defineNativeInTable(&torchMod->globals, "manual_seed", torchManualSeedNative, -1);
    defineNativeInTable(&torchMod->globals, "no_grad", torchNoGradNative, 0);
    defineNativeInTable(&torchMod->globals, "save", torchSaveNative, 2);
    defineNativeInTable(&torchMod->globals, "load", torchLoadNative, 1);
    defineNativeInTable(&torchMod->globals, "apply_rotary_emb", torchApplyRotaryEmbNative, -1);
    defineNativeInTable(&torchMod->globals, "mrl_slice", torchMrlSliceNative, 2);
    defineNativeInTable(&torchMod->globals, "KVCache", torchKVCacheNative, -1);
    defineNativeInTable(&torchMod->globals, "SpeculativeDecoder", torchSpeculativeDecoderNative, -1);

    // Submodules: torch.cuda
    ObjModule* cudaMod = getOrCreateModule("torch.cuda");
    defineNativeInTable(&cudaMod->globals, "is_available", torchCudaIsAvailableNative, 0);
    defineNativeInTable(&cudaMod->globals, "device_count", torchCudaDeviceCountNative, 0);
    defineNativeInTable(&cudaMod->globals, "get_device_name", torchCudaDeviceNameNative, -1);
    defineNativeInTable(&cudaMod->globals, "empty_cache", torchCudaEmptyCacheNative, 0);
    defineNativeInTable(&cudaMod->globals, "memory_allocated", torchCudaMemoryAllocatedNative, 0);
    ObjModule* ampMod = getOrCreateModule("torch.cuda.amp");
    defineNativeInTable(&ampMod->globals, "GradScaler", torchCudaAmpGradScalerNative, -1);
    defineNativeInTable(&ampMod->globals, "autocast", torchCudaAmpAutocastNative, -1);
    tableSet(&cudaMod->globals, copyString("amp", 3), OBJ_VAL(ampMod));
    tableSet(&torchMod->globals, copyString("amp", 3), OBJ_VAL(ampMod));
    tableSet(&torchMod->globals, copyString("cuda", 4), OBJ_VAL(cudaMod));

    // Submodules: torch.autograd
    ObjModule* autogradMod = getOrCreateModule("torch.autograd");
    defineNativeInTable(&autogradMod->globals, "backward", torchAutogradBackwardNative, 1);
    defineNativeInTable(&autogradMod->globals, "zero_grad", torchAutogradZeroGradNative, 1);
    defineNativeInTable(&autogradMod->globals, "grad", torchAutogradGradNative, -1);
    defineNativeInTable(&autogradMod->globals, "set_grad_enabled", torchAutogradSetGradEnabledNative, 1);
    tableSet(&torchMod->globals, copyString("autograd", 8), OBJ_VAL(autogradMod));

    // Submodules: torch.nn
    ObjModule* nnMod = getOrCreateModule("torch.nn");
    defineNativeInTable(&nnMod->globals, "Linear", nnLinearNative, -1);
    defineNativeInTable(&nnMod->globals, "Sequential", nnSequentialNative, -1);
    defineNativeInTable(&nnMod->globals, "ReLU", nnReLUNative, -1);
    defineNativeInTable(&nnMod->globals, "Sigmoid", nnSigmoidNative, -1);
    defineNativeInTable(&nnMod->globals, "Tanh", nnTanhNative, -1);
    defineNativeInTable(&nnMod->globals, "Softmax", nnSoftmaxNative, -1);
    defineNativeInTable(&nnMod->globals, "GELU", nnGELUNative, -1);
    defineNativeInTable(&nnMod->globals, "LeakyReLU", nnLeReLUNative, -1);
    defineNativeInTable(&nnMod->globals, "Dropout", nnDropoutNative, -1);
    defineNativeInTable(&nnMod->globals, "Flatten", nnFlattenNative, -1);
    defineNativeInTable(&nnMod->globals, "MSELoss", nnMSELossNative, -1);
    defineNativeInTable(&nnMod->globals, "CrossEntropyLoss", nnCrossEntropyLossNative, -1);
    defineNativeInTable(&nnMod->globals, "BCELoss", nnBCELossNative, -1);
    defineNativeInTable(&nnMod->globals, "L1Loss", nnL1LossNative, -1);
    defineNativeInTable(&nnMod->globals, "SmoothL1Loss", nnSmoothL1LossNative, -1);
    defineNativeInTable(&nnMod->globals, "KLDivLoss", nnKLDivLossNative, -1);
    defineNativeInTable(&nnMod->globals, "CosineEmbeddingLoss", nnCosineEmbeddingLossNative, -1);
    defineNativeInTable(&nnMod->globals, "TripletMarginLoss", nnTripletMarginLossNative, -1);
    defineNativeInTable(&nnMod->globals, "NLLLoss", nnNLLLossNative, -1);
    defineNativeInTable(&nnMod->globals, "Embedding", nnEmbeddingNative, -1);
    defineNativeInTable(&nnMod->globals, "LayerNorm", nnLayerNormNative, -1);
    defineNativeInTable(&nnMod->globals, "RMSNorm", nnRMSNormNative, -1);
    defineNativeInTable(&nnMod->globals, "MultiheadAttention", nnMultiheadAttentionNative, -1);
    defineNativeInTable(&nnMod->globals, "Conv2d", nnConv2dNative, -1);
    defineNativeInTable(&nnMod->globals, "Conv1d", nnConv1dNative, -1);
    defineNativeInTable(&nnMod->globals, "MaxPool2d", nnMaxPool2dNative, -1);
    defineNativeInTable(&nnMod->globals, "AvgPool2d", nnAvgPool2dNative, -1);
    defineNativeInTable(&nnMod->globals, "AdaptiveAvgPool2d", nnAdaptiveAvgPool2dNative, 1);
    defineNativeInTable(&nnMod->globals, "LoRALinear", nnLoRALinearNative, -1);
    defineNativeInTable(&nnMod->globals, "BitLinear", nnBitLinearNative, -1);
    defineNativeInTable(&nnMod->globals, "MLA", nnMLANative, -1);
    defineNativeInTable(&nnMod->globals, "MoE", nnMoENative, -1);
    defineNativeInTable(&nnMod->globals, "RoPE", nnRoPENative, -1);
    defineNativeInTable(&nnMod->globals, "KDA", nnKDANative, -1);
    defineNativeInTable(&nnMod->globals, "MatryoshkaEmbedding", nnMatryoshkaEmbeddingNative, -1);
    defineNativeInTable(&nnMod->globals, "TTTLinear", nnTTTLinearNative, -1);
    defineNativeInTable(&nnMod->globals, "TTTSequence", nnTTTSequenceNative, -1);
    defineNativeInTable(&nnMod->globals, "VICRegLoss", nnVICRegLossNative, -1);
    defineNativeInTable(&nnMod->globals, "GRPOLoss", nnGRPOLossNative, -1);
    defineNativeInTable(&nnMod->globals, "LatentAnomalyDetector", nnLatentAnomalyDetectorNative, -1);
    defineNativeInTable(&nnMod->globals, "LatentWorldModel", nnLatentWorldModelNative, -1);
    defineNativeInTable(&nnMod->globals, "GatedResidual", nnGatedResidualNative, -1);
    defineNativeInTable(&nnMod->globals, "LNSNorm", nnLNSNormNative, -1);
    defineNativeInTable(&nnMod->globals, "ComplexLinear", nnComplexLinearNative, -1);
    defineNativeInTable(&nnMod->globals, "NGramEmbedding", nnNGramEmbeddingNative, -1);
    defineNativeInTable(&nnMod->globals, "CrossAttention", nnCrossAttentionNative, -1);
    defineNativeInTable(&nnMod->globals, "HybridModel", nnHybridModelNative, -1);
    defineNativeInTable(&nnMod->globals, "TextJEPA", nnTextJEPANative, -1);
    defineNativeInTable(&nnMod->globals, "AgenticToolCaller", nnAgenticToolCallerNative, -1);
    defineNativeInTable(&nnMod->globals, "ConvTranspose2d", nnConvTranspose2dNative, -1);
    defineNativeInTable(&nnMod->globals, "Upsample", nnUpsampleNative, -1);
    defineNativeInTable(&nnMod->globals, "PixelShuffle", nnPixelShuffleNative, -1);
    defineNativeInTable(&nnMod->globals, "PatchEmbed", nnPatchEmbedNative, -1);
    defineNativeInTable(&nnMod->globals, "RNN", nnRNNNative, -1);
    defineNativeInTable(&nnMod->globals, "LSTM", nnLSTMNative, -1);
    defineNativeInTable(&nnMod->globals, "GRU", nnGRUNative, -1);
    defineNativeInTable(&nnMod->globals, "CTCLoss", nnCTCLossNative, -1);
    defineNativeInTable(&nnMod->globals, "SinusoidalPositionalEncoding", nnSinusoidalPositionalEncodingNative, -1);
    defineNativeInTable(&nnMod->globals, "ALiBi", nnALiBiNative, -1);
    defineNativeInTable(&nnMod->globals, "Linear4bit", nnLinear4bitNative, -1);
    defineNativeInTable(&nnMod->globals, "Linear8bit", nnLinear8bitNative, -1);
    defineNativeInTable(&nnMod->globals, "GCNConv", nnGCNConvNative, -1);
    defineNativeInTable(&nnMod->globals, "GATConv", nnGATConvNative, -1);
    defineNativeInTable(&nnMod->globals, "SAGEConv", nnSAGEConvNative, -1);
    defineNativeInTable(&nnMod->globals, "global_mean_pool", nnGlobalMeanPoolNative, -1);
    defineNativeInTable(&nnMod->globals, "global_max_pool", nnGlobalMaxPoolNative, -1);
    defineNativeInTable(&nnMod->globals, "global_add_pool", nnGlobalAddPoolNative, -1);
    defineNativeInTable(&nnMod->globals, "DPOLoss", nnDPOLossNative, -1);
    defineNativeInTable(&nnMod->globals, "KTOLoss", nnKTOLossNative, -1);
    defineNativeInTable(&nnMod->globals, "Module", nnModuleNative, 0);

    // Submodules: torch.nn.geometric & torch.geometric
    ObjModule* geometricMod = getOrCreateModule("torch.nn.geometric");
    defineNativeInTable(&geometricMod->globals, "GCNConv", nnGCNConvNative, -1);
    defineNativeInTable(&geometricMod->globals, "GATConv", nnGATConvNative, -1);
    defineNativeInTable(&geometricMod->globals, "SAGEConv", nnSAGEConvNative, -1);
    defineNativeInTable(&geometricMod->globals, "global_mean_pool", nnGlobalMeanPoolNative, -1);
    defineNativeInTable(&geometricMod->globals, "global_max_pool", nnGlobalMaxPoolNative, -1);
    defineNativeInTable(&geometricMod->globals, "global_add_pool", nnGlobalAddPoolNative, -1);
    tableSet(&nnMod->globals, copyString("geometric", 9), OBJ_VAL(geometricMod));
    tableSet(&torchMod->globals, copyString("geometric", 9), OBJ_VAL(geometricMod));

    // Submodules: torch.quantization & torch.quant
    ObjModule* quantMod = getOrCreateModule("torch.quantization");
    defineNativeInTable(&quantMod->globals, "quantize_dynamic", torchQuantizeDynamicNative, -1);
    defineNativeInTable(&quantMod->globals, "Linear4bit", nnLinear4bitNative, -1);
    defineNativeInTable(&quantMod->globals, "Linear8bit", nnLinear8bitNative, -1);
    tableSet(&torchMod->globals, copyString("quantization", 12), OBJ_VAL(quantMod));
    tableSet(&torchMod->globals, copyString("quant", 5), OBJ_VAL(quantMod));

    // Submodule: peft & torch.peft
    ObjModule* peftMod = getOrCreateModule("peft");
    defineNativeInTable(&peftMod->globals, "LoraConfig", peftLoraConfigNative, -1);
    defineNativeInTable(&peftMod->globals, "get_peft_model", peftGetPeftModelNative, -1);
    defineNativeInTable(&peftMod->globals, "LoRALinear", nnLoRALinearNative, -1);
    tableSet(&torchMod->globals, copyString("peft", 4), OBJ_VAL(peftMod));

    registerDeepSeekArchModule(torchMod, nnMod);
    registerDendriticArchModule(torchMod, nnMod);
    tableSet(&torchMod->globals, copyString("nn", 2), OBJ_VAL(nnMod));

    // Submodules: torch.nn.functional
    ObjModule* functionalMod = getOrCreateModule("torch.nn.functional");
    defineNativeInTable(&functionalMod->globals, "relu", nnReLUNative, 1);
    defineNativeInTable(&functionalMod->globals, "sigmoid", nnSigmoidNative, 1);
    defineNativeInTable(&functionalMod->globals, "tanh", nnTanhNative, 1);
    defineNativeInTable(&functionalMod->globals, "softmax", nnSoftmaxNative, -1);
    defineNativeInTable(&functionalMod->globals, "gelu", nnGELUNative, 1);
    defineNativeInTable(&functionalMod->globals, "leaky_relu", nnLeReLUNative, -1);
    defineNativeInTable(&functionalMod->globals, "mse_loss", nnMSELossNative, 2);
    defineNativeInTable(&functionalMod->globals, "cross_entropy", nnCrossEntropyLossNative, 2);
    defineNativeInTable(&functionalMod->globals, "bce_loss", nnBCELossNative, 2);
    defineNativeInTable(&functionalMod->globals, "l1_loss", nnL1LossNative, 2);
    defineNativeInTable(&functionalMod->globals, "smooth_l1_loss", nnSmoothL1LossNative, -1);
    defineNativeInTable(&functionalMod->globals, "kl_div", nnKLDivLossNative, -1);
    defineNativeInTable(&functionalMod->globals, "cosine_embedding_loss", nnCosineEmbeddingLossNative, -1);
    defineNativeInTable(&functionalMod->globals, "triplet_margin_loss", nnTripletMarginLossNative, -1);
    defineNativeInTable(&functionalMod->globals, "nll_loss", nnNLLLossNative, -1);
    defineNativeInTable(&functionalMod->globals, "conv1d", nnFunctionalConv1dNative, -1);
    defineNativeInTable(&functionalMod->globals, "conv2d", nnFunctionalConv2dNative, -1);
    defineNativeInTable(&functionalMod->globals, "max_pool2d", nnFunctionalMaxPool2dNative, -1);
    defineNativeInTable(&functionalMod->globals, "avg_pool2d", nnFunctionalAvgPool2dNative, -1);
    defineNativeInTable(&functionalMod->globals, "adaptive_avg_pool2d", nnFunctionalAdaptiveAvgPool2dNative, -1);
    defineNativeInTable(&functionalMod->globals, "flash_attention_2", nnFunctionalFlashAttention2Native, -1);
    defineNativeInTable(&functionalMod->globals, "apply_rotary_emb", torchApplyRotaryEmbNative, -1);
    defineNativeInTable(&functionalMod->globals, "mrl_slice", torchMrlSliceNative, 2);
    defineNativeInTable(&functionalMod->globals, "vicreg_loss", nnVICRegLossNative, -1);
    defineNativeInTable(&functionalMod->globals, "grpo_loss", nnGRPOLossNative, -1);
    defineNativeInTable(&functionalMod->globals, "cosine_similarity", torchCosineSimilarityNative, 2);
    tableSet(&nnMod->globals, copyString("functional", 10), OBJ_VAL(functionalMod));
    tableSet(&torchMod->globals, copyString("F", 1), OBJ_VAL(functionalMod));

    // Submodules: torchvision & torchvision.transforms
    ObjModule* visionMod = getOrCreateModule("torchvision");
    ObjModule* visionTransformsMod = getOrCreateModule("torchvision.transforms");
    defineNativeInTable(&visionTransformsMod->globals, "Compose", nnTransformsComposeNative, -1);
    defineNativeInTable(&visionTransformsMod->globals, "Resize", nnTransformsResizeNative, -1);
    defineNativeInTable(&visionTransformsMod->globals, "Normalize", nnTransformsNormalizeNative, -1);
    defineNativeInTable(&visionTransformsMod->globals, "RandomCrop", nnTransformsRandomCropNative, -1);
    defineNativeInTable(&visionTransformsMod->globals, "RandomHorizontalFlip", nnTransformsRandomHorizontalFlipNative, -1);
    defineNativeInTable(&visionTransformsMod->globals, "ToTensor", nnTransformsToTensorNative, -1);
    tableSet(&visionMod->globals, copyString("transforms", 10), OBJ_VAL(visionTransformsMod));
    tableSet(&torchMod->globals, copyString("vision", 6), OBJ_VAL(visionMod));
    tableSet(&torchMod->globals, copyString("transforms", 10), OBJ_VAL(visionTransformsMod));

    // Submodules: torch.optim
    ObjModule* optimMod = getOrCreateModule("torch.optim");
    defineNativeInTable(&optimMod->globals, "SGD", optimSGDNative, -1);
    defineNativeInTable(&optimMod->globals, "Adam", optimAdamNative, -1);
    defineNativeInTable(&optimMod->globals, "AdamW", optimAdamWNative, -1);
    defineNativeInTable(&optimMod->globals, "FusedAdamW", optimAdamWNative, -1);
    defineNativeInTable(&optimMod->globals, "RMSprop", optimRMSpropNative, -1);
    defineNativeInTable(&optimMod->globals, "Lion", optimLionNative, -1);
    defineNativeInTable(&optimMod->globals, "Muon", optimMuonNative, -1);
    defineNativeInTable(&optimMod->globals, "Adafactor", optimAdafactorNative, -1);
    defineNativeInTable(&optimMod->globals, "step", optimStepNative, 1);
    defineNativeInTable(&optimMod->globals, "zero_grad", optimZeroGradNative, 1);

    // Submodule: torch.optim.lr_scheduler
    ObjModule* schedMod = getOrCreateModule("torch.optim.lr_scheduler");
    defineNativeInTable(&schedMod->globals, "StepLR", schedulerStepLRNative, -1);
    defineNativeInTable(&schedMod->globals, "CosineAnnealingLR", schedulerCosineAnnealingLRNative, -1);
    defineNativeInTable(&schedMod->globals, "LinearLR", schedulerLinearLRNative, -1);
    defineNativeInTable(&schedMod->globals, "ExponentialLR", schedulerExponentialLRNative, -1);
    defineNativeInTable(&schedMod->globals, "MultiStepLR", schedulerMultiStepLRNative, -1);
    defineNativeInTable(&schedMod->globals, "ReduceLROnPlateau", schedulerReduceLROnPlateauNative, -1);
    defineNativeInTable(&schedMod->globals, "CosineAnnealingWarmRestarts", schedulerCosineAnnealingWarmRestartsNative, -1);
    defineNativeInTable(&schedMod->globals, "OneCycleLR", schedulerOneCycleLRNative, -1);
    defineNativeInTable(&schedMod->globals, "step", schedulerStepNative, -1);
    defineNativeInTable(&schedMod->globals, "get_last_lr", schedulerGetLastLRNative, 1);
    tableSet(&optimMod->globals, copyString("lr_scheduler", 12), OBJ_VAL(schedMod));
    tableSet(&torchMod->globals, copyString("lr_scheduler", 12), OBJ_VAL(schedMod));
    tableSet(&torchMod->globals, copyString("optim", 5), OBJ_VAL(optimMod));

    // Submodules: torch.utils.data & torch.utils.nn
    ObjModule* dataMod = getOrCreateModule("torch.utils.data");
    defineNativeInTable(&dataMod->globals, "TensorDataset", torchDataTensorDatasetNative, 2);
    defineNativeInTable(&dataMod->globals, "DataLoader", torchDataDataLoaderNative, -1);
    defineNativeInTable(&dataMod->globals, "random_split", torchDataRandomSplitNative, 2);
    tableSet(&torchMod->globals, copyString("utils_data", 10), OBJ_VAL(dataMod));

    ObjModule* utilsMod = getOrCreateModule("torch.utils");
    tableSet(&utilsMod->globals, copyString("data", 4), OBJ_VAL(dataMod));
    defineNativeInTable(&utilsMod->globals, "clip_grad_norm_", torchClipGradNormNative, -1);
    defineNativeInTable(&utilsMod->globals, "clip_grad_value_", torchClipGradValueNative, -1);
    tableSet(&torchMod->globals, copyString("utils", 5), OBJ_VAL(utilsMod));

    ObjModule* nnUtilsMod = getOrCreateModule("torch.nn.utils");
    defineNativeInTable(&nnUtilsMod->globals, "clip_grad_norm_", torchClipGradNormNative, -1);
    defineNativeInTable(&nnUtilsMod->globals, "clip_grad_value_", torchClipGradValueNative, -1);
    tableSet(&nnMod->globals, copyString("utils", 5), OBJ_VAL(nnUtilsMod));

    // Submodules: torch.onnx
    ObjModule* onnxMod = getOrCreateModule("torch.onnx");
    defineNativeInTable(&onnxMod->globals, "export", torchOnnxExportNative, -1);
    tableSet(&torchMod->globals, copyString("onnx", 4), OBJ_VAL(onnxMod));

    // Module: safetensors
    ObjModule* safeMod = getOrCreateModule("safetensors");
    defineNativeInTable(&safeMod->globals, "save", safetensorsSaveNative, 2);
    defineNativeInTable(&safeMod->globals, "save_f64", safetensorsSaveF64Native, 2);
    defineNativeInTable(&safeMod->globals, "load", safetensorsLoadNative, 1);

    ObjModule* plotMod = getOrCreateModule("plot");
    defineNativeInTable(&plotMod->globals, "plot_loss", plotLossNative, -1);
    registerAiDeviceModules(torchMod);
    registerAiTrainingModules(torchMod);
    // Model Serialization (.rmdl container)
    defineNativeInTable(&torchMod->globals, "export_model", torchExportModelNative, -1);
    defineNativeInTable(&torchMod->globals, "save_model", torchExportModelNative, -1);
    defineNativeInTable(&torchMod->globals, "load_model", torchLoadModelNative, -1);
    defineNativeInTable(&torchMod->globals, "import_model", torchLoadModelNative, -1);
    defineNativeInTable(&torchMod->globals, "load_model_mmap", torchLoadModelMmapNative, 1);
    defineNativeInTable(&torchMod->globals, "close_model", torchCloseModelNative, 1);
    defineNativeInTable(&torchMod->globals, "model_info", torchModelInfoNative, 1);
    defineNativeInTable(&torchMod->globals, "convert_gguf", torchConvertGgufNative, -1);
    defineNativeInTable(&torchMod->globals, "convert_gguf_to_rmdl", torchConvertGgufNative, -1);
    defineNativeInTable(&torchMod->globals, "rmdl_to_gguf", rmdlToGgufNative, -1);
    defineNativeInTable(&torchMod->globals, "export_gguf", torchExportGgufNative, -1);
    defineNativeInTable(&torchMod->globals, "compress_model", torchCompressModelNative, -1);
    defineNativeInTable(&torchMod->globals, "retrain_model", torchRetrainModelNative, -1);
    defineNativeInTable(&torchMod->globals, "distill_step", torchDistillStepNative, -1);
    // Neural Assembly Serialization (.rasm container) & Training
    defineNativeInTable(&torchMod->globals, "export_asm", torchExportAsmNative, -1);
    defineNativeInTable(&torchMod->globals, "load_asm", torchLoadAsmNative, 1);
    defineNativeInTable(&torchMod->globals, "model_info_asm", torchModelInfoAsmNative, 1);
    defineNativeInTable(&torchMod->globals, "train_asm_step", torchTrainAsmStepNative, -1);
    defineNativeInTable(&torchMod->globals, "rmdl_to_asm", torchConvertRmdlToAsmNative, -1);
    defineNativeInTable(&torchMod->globals, "convert_rmdl_to_asm", torchConvertRmdlToAsmNative, -1);
    // Reverse AOT: .rasm -> .rmdl
    defineNativeInTable(&torchMod->globals, "asm_to_model", torchAsmToModelNative, 2);

    registerAiGenerationModules(torchMod);
    registerAiServingModules(torchMod);
    registerAiLoraModules(torchMod);
    registerAiMultimodalModules(torchMod);
    registerAiSsmModules(torchMod);
    registerAiDistributedModules(torchMod);
    registerAiSafetyModules(torchMod);
    registerTorchOpsModule(torchMod);
}
