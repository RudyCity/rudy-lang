#include "rudy/stdlib/builtin_internal.h"
#include "rudy/runtime/simd_vector.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

// 27. simd module
static Value simdListBinaryOp(ObjList* a, ObjList* b, int op) {
    int len = a->items.count < b->items.count ? a->items.count : b->items.count;
    ObjList* res = newListWithCapacity(len);
    push(OBJ_VAL(res));
    for (int i = 0; i < len; i++) {
        double va = IS_NUMBER(a->items.values[i]) ? AS_NUMBER(a->items.values[i]) : 0.0;
        double vb = IS_NUMBER(b->items.values[i]) ? AS_NUMBER(b->items.values[i]) : 0.0;
        double v = (op == 0) ? (va + vb) : (op == 1) ? (va - vb) : (op == 2) ? (va * vb) : (fabs(vb) > 1e-15 ? (va / vb) : 0.0);
        res->items.values[i] = FLOAT_VAL(v);
    }
    pop();
    return OBJ_VAL(res);
}

static Value simdTensorOrListBinaryOp(int argCount, Value* args, const char* name, int op, void (*kernel)(const double*, const double*, double*, size_t)) {
    if (argCount < 2) {
        runtimeError("simd.%s() requires two arguments.", name);
        return NONE_VAL;
    }
    if (IS_TENSOR(args[0]) && IS_TENSOR(args[1])) {
        ObjTensor* a = AS_TENSOR(args[0]);
        ObjTensor* b = AS_TENSOR(args[1]);
        int64_t count = a->totalElements < b->totalElements ? a->totalElements : b->totalElements;
        ObjTensor* res = newTensor(a->ndim, a->shape);
        push(OBJ_VAL(res));
        kernel(a->data, b->data, res->data, (size_t)count);
        pop();
        return OBJ_VAL(res);
    }
    if (IS_LIST(args[0]) && IS_LIST(args[1])) {
        return simdListBinaryOp(AS_LIST(args[0]), AS_LIST(args[1]), op);
    }
    runtimeError("simd.%s() requires list or tensor arguments.", name);
    return NONE_VAL;
}

static Value simdAddNative(int argCount, Value* args) {
    return simdTensorOrListBinaryOp(argCount, args, "add", 0, simdVectorAdd);
}

static Value simdSubNative(int argCount, Value* args) {
    return simdTensorOrListBinaryOp(argCount, args, "sub", 1, simdVectorSub);
}

Value simdMulNative(int argCount, Value* args) {
    return simdTensorOrListBinaryOp(argCount, args, "mul", 2, simdVectorMul);
}

static Value simdDivNative(int argCount, Value* args) {
    return simdTensorOrListBinaryOp(argCount, args, "div", 3, simdVectorDiv);
}

static Value simdTensorOrListUnaryOp(int argCount, Value* args, void (*kernel)(const double*, double*, size_t)) {
    if (argCount < 1) return NONE_VAL;
    if (IS_TENSOR(args[0])) {
        ObjTensor* a = AS_TENSOR(args[0]);
        ObjTensor* res = newTensor(a->ndim, a->shape);
        push(OBJ_VAL(res));
        kernel(a->data, res->data, (size_t)a->totalElements);
        pop();
        return OBJ_VAL(res);
    }
    if (IS_LIST(args[0])) {
        ObjList* list = AS_LIST(args[0]);
        int count = list->items.count;
        double* inBuf = (double*)malloc(sizeof(double) * (count > 0 ? count : 1));
        double* outBuf = (double*)malloc(sizeof(double) * (count > 0 ? count : 1));
        if (!inBuf || !outBuf) { free(inBuf); free(outBuf); return NONE_VAL; }
        for (int i = 0; i < count; i++) {
            inBuf[i] = IS_NUMBER(list->items.values[i]) ? AS_NUMBER(list->items.values[i]) : 0.0;
        }
        kernel(inBuf, outBuf, (size_t)count);
        ObjList* res = newList();
        push(OBJ_VAL(res));
        for (int i = 0; i < count; i++) listAppend(res, FLOAT_VAL(outBuf[i]));
        free(inBuf); free(outBuf);
        pop();
        return OBJ_VAL(res);
    }
    return NONE_VAL;
}

static Value simdTensorOrListReduction(int argCount, Value* args, double (*kernel)(const double*, size_t)) {
    if (argCount < 1) return FLOAT_VAL(0.0);
    if (IS_TENSOR(args[0])) {
        ObjTensor* a = AS_TENSOR(args[0]);
        return FLOAT_VAL(kernel(a->data, (size_t)a->totalElements));
    }
    if (IS_LIST(args[0])) {
        ObjList* list = AS_LIST(args[0]);
        int count = list->items.count;
        if (count == 0) return FLOAT_VAL(0.0);
        double* inBuf = (double*)malloc(sizeof(double) * count);
        if (!inBuf) return FLOAT_VAL(0.0);
        for (int i = 0; i < count; i++) {
            inBuf[i] = IS_NUMBER(list->items.values[i]) ? AS_NUMBER(list->items.values[i]) : 0.0;
        }
        double res = kernel(inBuf, (size_t)count);
        free(inBuf);
        return FLOAT_VAL(res);
    }
    return FLOAT_VAL(0.0);
}

static Value simdSumNative(int argCount, Value* args) { return simdTensorOrListReduction(argCount, args, simdVectorSum); }
static Value simdMinNative(int argCount, Value* args) { return simdTensorOrListReduction(argCount, args, simdVectorMin); }
static Value simdMaxNative(int argCount, Value* args) { return simdTensorOrListReduction(argCount, args, simdVectorMax); }
static double helperVar(const double* a, size_t n) { return simdVectorVariance(a, n, true); }
static double helperStd(const double* a, size_t n) { return simdVectorStd(a, n, true); }
static Value simdVarianceNative(int argCount, Value* args) { return simdTensorOrListReduction(argCount, args, helperVar); }
static Value simdStdNative(int argCount, Value* args) { return simdTensorOrListReduction(argCount, args, helperStd); }

static Value simdExpNative(int argCount, Value* args) { return simdTensorOrListUnaryOp(argCount, args, simdVectorExp); }
static Value simdLogNative(int argCount, Value* args) { return simdTensorOrListUnaryOp(argCount, args, simdVectorLog); }
static Value simdSqrtNative(int argCount, Value* args) { return simdTensorOrListUnaryOp(argCount, args, simdVectorSqrt); }
static Value simdAbsNative(int argCount, Value* args) { return simdTensorOrListUnaryOp(argCount, args, simdVectorAbs); }
static Value simdCumsumNative(int argCount, Value* args) { return simdTensorOrListUnaryOp(argCount, args, simdVectorCumsum); }

static Value simdNormalizeNative(int argCount, Value* args) {
    if (argCount < 1) return NONE_VAL;
    double eps = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 1e-5;
    if (IS_TENSOR(args[0])) {
        ObjTensor* a = AS_TENSOR(args[0]);
        ObjTensor* res = newTensor(a->ndim, a->shape);
        push(OBJ_VAL(res));
        simdVectorNormalize(a->data, res->data, (size_t)a->totalElements, eps);
        pop();
        return OBJ_VAL(res);
    }
    if (IS_LIST(args[0])) {
        ObjList* list = AS_LIST(args[0]);
        int count = list->items.count;
        double* inBuf = (double*)malloc(sizeof(double) * (count > 0 ? count : 1));
        double* outBuf = (double*)malloc(sizeof(double) * (count > 0 ? count : 1));
        if (!inBuf || !outBuf) { free(inBuf); free(outBuf); return NONE_VAL; }
        for (int i = 0; i < count; i++) inBuf[i] = IS_NUMBER(list->items.values[i]) ? AS_NUMBER(list->items.values[i]) : 0.0;
        simdVectorNormalize(inBuf, outBuf, (size_t)count, eps);
        ObjList* res = newList();
        push(OBJ_VAL(res));
        for (int i = 0; i < count; i++) listAppend(res, FLOAT_VAL(outBuf[i]));
        free(inBuf); free(outBuf);
        pop();
        return OBJ_VAL(res);
    }
    return NONE_VAL;
}

static Value simdPowNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_NUMBER(args[1])) return NONE_VAL;
    double p = AS_NUMBER(args[1]);
    if (IS_TENSOR(args[0])) {
        ObjTensor* a = AS_TENSOR(args[0]);
        ObjTensor* res = newTensor(a->ndim, a->shape);
        push(OBJ_VAL(res));
        simdVectorPow(a->data, p, res->data, (size_t)a->totalElements);
        pop();
        return OBJ_VAL(res);
    }
    if (IS_LIST(args[0])) {
        ObjList* list = AS_LIST(args[0]);
        int count = list->items.count;
        ObjList* res = newList();
        push(OBJ_VAL(res));
        for (int i = 0; i < count; i++) {
            double v = IS_NUMBER(list->items.values[i]) ? AS_NUMBER(list->items.values[i]) : 0.0;
            listAppend(res, FLOAT_VAL(pow(v, p)));
        }
        pop();
        return OBJ_VAL(res);
    }
    return NONE_VAL;
}

static Value simdClampNative(int argCount, Value* args) {
    if (argCount < 3 || !IS_NUMBER(args[1]) || !IS_NUMBER(args[2])) return NONE_VAL;
    double minVal = AS_NUMBER(args[1]);
    double maxVal = AS_NUMBER(args[2]);
    if (IS_TENSOR(args[0])) {
        ObjTensor* a = AS_TENSOR(args[0]);
        ObjTensor* res = newTensor(a->ndim, a->shape);
        push(OBJ_VAL(res));
        simdVectorClamp(a->data, minVal, maxVal, res->data, (size_t)a->totalElements);
        pop();
        return OBJ_VAL(res);
    }
    if (IS_LIST(args[0])) {
        ObjList* list = AS_LIST(args[0]);
        int count = list->items.count;
        ObjList* res = newList();
        push(OBJ_VAL(res));
        for (int i = 0; i < count; i++) {
            double v = IS_NUMBER(list->items.values[i]) ? AS_NUMBER(list->items.values[i]) : 0.0;
            if (v < minVal) v = minVal;
            else if (v > maxVal) v = maxVal;
            listAppend(res, FLOAT_VAL(v));
        }
        pop();
        return OBJ_VAL(res);
    }
    return NONE_VAL;
}

static Value simdFmaNative(int argCount, Value* args) {
    if (argCount < 3) return NONE_VAL;
    if (IS_TENSOR(args[0]) && IS_TENSOR(args[1]) && IS_TENSOR(args[2])) {
        ObjTensor* a = AS_TENSOR(args[0]);
        ObjTensor* b = AS_TENSOR(args[1]);
        ObjTensor* c = AS_TENSOR(args[2]);
        int64_t n = a->totalElements;
        if (b->totalElements < n) n = b->totalElements;
        if (c->totalElements < n) n = c->totalElements;
        ObjTensor* out = newTensor(a->ndim, a->shape);
        push(OBJ_VAL(out));
        simdVectorFMA(a->data, b->data, c->data, out->data, (size_t)n);
        pop();
        return OBJ_VAL(out);
    }
    if (IS_LIST(args[0]) && IS_LIST(args[1]) && IS_LIST(args[2])) {
        ObjList* a = AS_LIST(args[0]);
        ObjList* b = AS_LIST(args[1]);
        ObjList* c = AS_LIST(args[2]);
        int len = a->items.count < b->items.count ? a->items.count : b->items.count;
        if (c->items.count < len) len = c->items.count;
        ObjList* res = newList();
        push(OBJ_VAL(res));
        for (int i = 0; i < len; i++) {
            double va = IS_NUMBER(a->items.values[i]) ? AS_NUMBER(a->items.values[i]) : 0.0;
            double vb = IS_NUMBER(b->items.values[i]) ? AS_NUMBER(b->items.values[i]) : 0.0;
            double vc = IS_NUMBER(c->items.values[i]) ? AS_NUMBER(c->items.values[i]) : 0.0;
            listAppend(res, FLOAT_VAL(va * vb + vc));
        }
        pop();
        return OBJ_VAL(res);
    }
    return NONE_VAL;
}

static Value simdScaleNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_NUMBER(args[1])) {
        runtimeError("simd.scale() requires (target, scalar).");
        return NONE_VAL;
    }
    double scalar = AS_NUMBER(args[1]);
    if (IS_TENSOR(args[0])) {
        ObjTensor* a = AS_TENSOR(args[0]);
        ObjTensor* res = newTensor(a->ndim, a->shape);
        push(OBJ_VAL(res));
        simdVectorScale(a->data, scalar, res->data, (size_t)a->totalElements);
        pop();
        return OBJ_VAL(res);
    }
    if (IS_LIST(args[0])) {
        ObjList* a = AS_LIST(args[0]);
        int len = a->items.count;
        ObjList* result = newListWithCapacity(len);
        push(OBJ_VAL(result));
        for (int i = 0; i < len; i++) {
            double va = IS_NUMBER(a->items.values[i]) ? AS_NUMBER(a->items.values[i]) : 0.0;
            result->items.values[i] = FLOAT_VAL(va * scalar);
        }
        pop();
        return OBJ_VAL(result);
    }
    runtimeError("simd.scale() requires list or tensor argument.");
    return NONE_VAL;
}

static Value simdDotNative(int argCount, Value* args) {
    if (argCount < 2) {
        runtimeError("simd.dot() requires two arguments.");
        return NONE_VAL;
    }
    if (IS_TENSOR(args[0]) && IS_TENSOR(args[1])) {
        int64_t count = AS_TENSOR(args[0])->totalElements < AS_TENSOR(args[1])->totalElements ? AS_TENSOR(args[0])->totalElements : AS_TENSOR(args[1])->totalElements;
        return FLOAT_VAL(simdVectorDot(AS_TENSOR(args[0])->data, AS_TENSOR(args[1])->data, (size_t)count));
    }
    if (IS_LIST(args[0]) && IS_LIST(args[1])) {
        ObjList* a = AS_LIST(args[0]);
        ObjList* b = AS_LIST(args[1]);
        int len = a->items.count < b->items.count ? a->items.count : b->items.count;
        double total = 0.0;
        for (int i = 0; i < len; i++) {
            double va = IS_NUMBER(a->items.values[i]) ? AS_NUMBER(a->items.values[i]) : 0.0;
            double vb = IS_NUMBER(b->items.values[i]) ? AS_NUMBER(b->items.values[i]) : 0.0;
            total += va * vb;
        }
        return FLOAT_VAL(total);
    }
    runtimeError("simd.dot() requires two lists or tensors.");
    return NONE_VAL;
}

static Value simdNormNative(int argCount, Value* args) {
    if (argCount < 1) {
        runtimeError("simd.norm() requires a list or tensor argument.");
        return NONE_VAL;
    }
    if (IS_TENSOR(args[0])) {
        return FLOAT_VAL(sqrt(simdVectorDot(AS_TENSOR(args[0])->data, AS_TENSOR(args[0])->data, (size_t)AS_TENSOR(args[0])->totalElements)));
    }
    if (IS_LIST(args[0])) {
        ObjList* a = AS_LIST(args[0]);
        double sumSq = 0.0;
        for (int i = 0; i < a->items.count; i++) {
            double v = IS_NUMBER(a->items.values[i]) ? AS_NUMBER(a->items.values[i]) : 0.0;
            sumSq += v * v;
        }
        return FLOAT_VAL(sqrt(sumSq));
    }
    runtimeError("simd.norm() requires a list or tensor.");
    return NONE_VAL;
}

static Value simdBase3PackNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) return NONE_VAL;
    ObjList* list = AS_LIST(args[0]);
    int count = list->items.count, numChunks = (count + 9) / 10, offset = 0;
    char* buffer = (char*)malloc((size_t)numChunks * 4 + 1);
    if (!buffer) return NONE_VAL;
    for (int c = 0; c < numChunks; c++) {
        uint16_t acc = 0, p3 = 1;
        for (int i = 0; i < 10; i++) {
            int idx = c * 10 + i, trit = 0;
            if (idx < count) {
                double num = IS_NUMBER(list->items.values[idx]) ? AS_NUMBER(list->items.values[idx]) : 0.0;
                trit = (num > 0.3) ? 1 : ((num < -0.3) ? -1 : 0);
            }
            acc += (uint16_t)(trit + 1) * p3;
            p3 *= 3;
        }
        offset += snprintf(buffer + offset, 5, "%04x", acc);
    }
    buffer[offset] = '\0';
    ObjString* res = copyString(buffer, offset);
    free(buffer);
    return OBJ_VAL(res);
}

static Value simdBase3UnpackNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[0]) || !IS_INT(args[1])) return NONE_VAL;
    ObjString* str = AS_STRING(args[0]);
    int64_t targetCount = AS_INT(args[1]);
    ObjList* list = newList();
    push(OBJ_VAL(list));
    int numChunks = str->length / 4, produced = 0;
    for (int c = 0; c < numChunks && produced < targetCount; c++) {
        char chunkHex[5] = {0};
        memcpy(chunkHex, objStringChars(str) + c * 4, 4);
        uint32_t val = (uint32_t)strtoul(chunkHex, NULL, 16);
        for (int i = 0; i < 10 && produced < targetCount; i++) {
            listAppend(list, INT_VAL((int)(val % 3) - 1));
            val /= 3;
            produced++;
        }
    }
    pop();
    return OBJ_VAL(list);
}

static Value simdQuantizeTernaryNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) return NONE_VAL;
    ObjList* list = AS_LIST(args[0]);
    double gamma = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 1.0;
    if (gamma <= 1e-8) gamma = 1.0;
    ObjList* res = newList();
    push(OBJ_VAL(res));
    for (int i = 0; i < list->items.count; i++) {
        double scaled = (IS_NUMBER(list->items.values[i]) ? AS_NUMBER(list->items.values[i]) : 0.0) / gamma;
        listAppend(res, INT_VAL(scaled > 0.5 ? 1 : (scaled < -0.5 ? -1 : 0)));
    }
    pop();
    return OBJ_VAL(res);
}

static Value simdSoftmaxNative(int argCount, Value* args) {
    return simdTensorOrListUnaryOp(argCount, args, simdVectorSoftmax);
}

Value simdRmsNormNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) {
        runtimeError("simd.rms_norm() requires a list of numbers.");
        return NONE_VAL;
    }
    ObjList* list = AS_LIST(args[0]);
    int count = list->items.count;
    if (count == 0) return OBJ_VAL(newList());
    double eps = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 1e-6;

    double sumSq = 0.0;
    for (int i = 0; i < count; i++) {
        double v = IS_NUMBER(list->items.values[i]) ? AS_NUMBER(list->items.values[i]) : 0.0;
        sumSq += v * v;
    }
    double rms = sqrt(sumSq / count + eps);

    ObjList* res = newListWithCapacity(count);
    push(OBJ_VAL(res));
    for (int i = 0; i < count; i++) {
        double v = IS_NUMBER(list->items.values[i]) ? AS_NUMBER(list->items.values[i]) : 0.0;
        res->items.values[i] = FLOAT_VAL(v / rms);
    }
    pop();
    return OBJ_VAL(res);
}

static Value simdLayerNormNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) {
        runtimeError("simd.layer_norm() requires a list of numbers.");
        return NONE_VAL;
    }
    ObjList* list = AS_LIST(args[0]);
    int count = list->items.count;
    if (count == 0) return OBJ_VAL(newList());
    double eps = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 1e-6;

    double sum = 0.0;
    for (int i = 0; i < count; i++) {
        double v = IS_NUMBER(list->items.values[i]) ? AS_NUMBER(list->items.values[i]) : 0.0;
        sum += v;
    }
    double mean = sum / count;

    double varSum = 0.0;
    for (int i = 0; i < count; i++) {
        double v = IS_NUMBER(list->items.values[i]) ? AS_NUMBER(list->items.values[i]) : 0.0;
        double diff = v - mean;
        varSum += diff * diff;
    }
    double stddev = sqrt(varSum / count + eps);

    ObjList* res = newListWithCapacity(count);
    push(OBJ_VAL(res));
    for (int i = 0; i < count; i++) {
        double v = IS_NUMBER(list->items.values[i]) ? AS_NUMBER(list->items.values[i]) : 0.0;
        res->items.values[i] = FLOAT_VAL((v - mean) / stddev);
    }
    pop();
    return OBJ_VAL(res);
}

Value simdSiluNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) {
        runtimeError("simd.silu() requires a list of numbers.");
        return NONE_VAL;
    }
    ObjList* list = AS_LIST(args[0]);
    int count = list->items.count;
    ObjList* res = newListWithCapacity(count);
    push(OBJ_VAL(res));
    for (int i = 0; i < count; i++) {
        double v = IS_NUMBER(list->items.values[i]) ? AS_NUMBER(list->items.values[i]) : 0.0;
        double sig = 1.0 / (1.0 + exp(-v));
        res->items.values[i] = FLOAT_VAL(v * sig);
    }
    pop();
    return OBJ_VAL(res);
}

Value simdGeluNative(int argCount, Value* args) {
    return simdTensorOrListUnaryOp(argCount, args, simdVectorGelu);
}

static Value simdCosineSimilarityNative(int argCount, Value* args) {
    if (argCount < 2) return FLOAT_VAL(0.0);
    if (IS_TENSOR(args[0]) && IS_TENSOR(args[1])) {
        ObjTensor* a = AS_TENSOR(args[0]);
        ObjTensor* b = AS_TENSOR(args[1]);
        int64_t count = a->totalElements < b->totalElements ? a->totalElements : b->totalElements;
        return FLOAT_VAL(simdVectorCosineSimilarity(a->data, b->data, (size_t)count));
    }
    if (IS_LIST(args[0]) && IS_LIST(args[1])) {
        ObjList* a = AS_LIST(args[0]);
        ObjList* b = AS_LIST(args[1]);
        int len = a->items.count < b->items.count ? a->items.count : b->items.count;
        double dot = 0.0, sqA = 0.0, sqB = 0.0;
        for (int i = 0; i < len; i++) {
            double va = IS_NUMBER(a->items.values[i]) ? AS_NUMBER(a->items.values[i]) : 0.0;
            double vb = IS_NUMBER(b->items.values[i]) ? AS_NUMBER(b->items.values[i]) : 0.0;
            dot += va * vb;
            sqA += va * va;
            sqB += vb * vb;
        }
        double denom = sqrt(sqA) * sqrt(sqB);
        return FLOAT_VAL(denom > 1e-12 ? (dot / denom) : 0.0);
    }
    return FLOAT_VAL(0.0);
}

static Value simdTopkNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_INT(args[1])) {
        runtimeError("simd.topk() requires (target, k).");
        return NONE_VAL;
    }
    int64_t k = AS_INT(args[1]);
    if (k < 0) k = 0;
    if (IS_TENSOR(args[0])) {
        ObjTensor* t = AS_TENSOR(args[0]);
        if (k > t->totalElements) k = t->totalElements;
        int64_t outShape[1] = { k };
        ObjTensor* outVals = newTensor(1, outShape);
        push(OBJ_VAL(outVals));
        int64_t* outIndices = (int64_t*)malloc(sizeof(int64_t) * (k > 0 ? (size_t)k : 1));
        if (outIndices) {
            simdVectorTopK(t->data, (size_t)t->totalElements, (size_t)k, outVals->data, outIndices);
        }
        ObjList* idxList = newList();
        push(OBJ_VAL(idxList));
        for (int64_t i = 0; i < k; i++) {
            listAppend(idxList, INT_VAL(outIndices ? outIndices[i] : 0));
        }
        free(outIndices);
        ObjDict* res = newDict();
        push(OBJ_VAL(res));
        dictSet(res, OBJ_VAL(copyString("values", 6)), OBJ_VAL(outVals));
        dictSet(res, OBJ_VAL(copyString("indices", 7)), OBJ_VAL(idxList));
        pop(); pop(); pop();
        return OBJ_VAL(res);
    }
    if (IS_LIST(args[0])) {
        ObjList* list = AS_LIST(args[0]);
        if (k > list->items.count) k = list->items.count;
        int* idxs = (int*)malloc(sizeof(int) * (list->items.count > 0 ? list->items.count : 1));
        double* vals = (double*)malloc(sizeof(double) * (list->items.count > 0 ? list->items.count : 1));
        if (!idxs || !vals) { free(idxs); free(vals); return NONE_VAL; }
        for (int i = 0; i < list->items.count; i++) {
            idxs[i] = i;
            vals[i] = IS_NUMBER(list->items.values[i]) ? AS_NUMBER(list->items.values[i]) : 0.0;
        }
        for (int i = 0; i < k; i++) {
            int maxIdx = i;
            for (int j = i + 1; j < list->items.count; j++) {
                if (vals[j] > vals[maxIdx]) maxIdx = j;
            }
            double tempV = vals[i]; vals[i] = vals[maxIdx]; vals[maxIdx] = tempV;
            int tempI = idxs[i]; idxs[i] = idxs[maxIdx]; idxs[maxIdx] = tempI;
        }
        ObjList* outVals = newListWithCapacity((int)k); push(OBJ_VAL(outVals));
        ObjList* outIdxs = newListWithCapacity((int)k); push(OBJ_VAL(outIdxs));
        for (int i = 0; i < k; i++) {
            outVals->items.values[i] = FLOAT_VAL(vals[i]);
            outIdxs->items.values[i] = INT_VAL(idxs[i]);
        }
        free(idxs); free(vals);
        ObjDict* res = newDict(); push(OBJ_VAL(res));
        dictSet(res, OBJ_VAL(copyString("values", 6)), OBJ_VAL(outVals));
        dictSet(res, OBJ_VAL(copyString("indices", 7)), OBJ_VAL(outIdxs));
        pop(); pop(); pop();
        return OBJ_VAL(res);
    }
    return NONE_VAL;
}

static Value simdSampleMultinomialNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) return INT_VAL(0);
    ObjList* list = AS_LIST(args[0]);
    int count = list->items.count;
    if (count == 0) return INT_VAL(0);

    double sum = 0.0;
    for (int i = 0; i < count; i++) {
        double v = IS_NUMBER(list->items.values[i]) ? AS_NUMBER(list->items.values[i]) : 0.0;
        sum += v > 0.0 ? v : 0.0;
    }
    if (sum <= 0.0) return INT_VAL(rand() % count);

    double r = ((double)rand() / ((double)RAND_MAX + 1.0)) * sum;
    double cum = 0.0;
    for (int i = 0; i < count; i++) {
        double v = IS_NUMBER(list->items.values[i]) ? AS_NUMBER(list->items.values[i]) : 0.0;
        cum += v > 0.0 ? v : 0.0;
        if (r <= cum) return INT_VAL(i);
    }
    return INT_VAL(count - 1);
}

Value simdMatmul2dNative(int argCount, Value* args) {
    if (argCount >= 2 && IS_TENSOR(args[0]) && IS_TENSOR(args[1])) {
        ObjTensor* a = AS_TENSOR(args[0]);
        ObjTensor* b = AS_TENSOR(args[1]);
        if (a->ndim == 2 && b->ndim == 2 && a->shape[1] == b->shape[0]) {
            int64_t outShape[2] = { a->shape[0], b->shape[1] };
            ObjTensor* out = newTensor(2, outShape);
            push(OBJ_VAL(out));
            simdVectorMatMul(a->data, b->data, out->data, (size_t)a->shape[0], (size_t)a->shape[1], (size_t)b->shape[1]);
            pop();
            return OBJ_VAL(out);
        }
    }
    if (argCount < 2 || !IS_LIST(args[0]) || !IS_LIST(args[1])) {
        runtimeError("simd.matmul() requires two 2D lists or tensors.");
        return NONE_VAL;
    }
    ObjList* a = AS_LIST(args[0]);
    ObjList* b = AS_LIST(args[1]);
    int m = a->items.count;
    if (m == 0 || !IS_LIST(a->items.values[0])) return OBJ_VAL(newList());
    int k = AS_LIST(a->items.values[0])->items.count;
    if (b->items.count < k || !IS_LIST(b->items.values[0])) return OBJ_VAL(newList());
    int n = AS_LIST(b->items.values[0])->items.count;

    ObjList* outMat = newListWithCapacity(m);
    push(OBJ_VAL(outMat));
    for (int r = 0; r < m; r++) {
        ObjList* rowA = AS_LIST(a->items.values[r]);
        ObjList* outRow = newListWithCapacity(n);
        push(OBJ_VAL(outRow));
        for (int c = 0; c < n; c++) {
            double sum = 0.0;
            for (int p = 0; p < k; p++) {
                double va = IS_NUMBER(rowA->items.values[p]) ? AS_NUMBER(rowA->items.values[p]) : 0.0;
                ObjList* rowB = AS_LIST(b->items.values[p]);
                double vb = (c < rowB->items.count && IS_NUMBER(rowB->items.values[c])) ? AS_NUMBER(rowB->items.values[c]) : 0.0;
                sum += va * vb;
            }
            outRow->items.values[c] = FLOAT_VAL(sum);
        }
        outMat->items.values[r] = OBJ_VAL(outRow);
        gcWriteBarrier((Obj*)outMat, OBJ_VAL(outRow));
        pop();
    }
    pop();
    return OBJ_VAL(outMat);
}

static Value simdSigmoidNative(int argCount, Value* args) {
    return simdTensorOrListUnaryOp(argCount, args, simdVectorSigmoid);
}

static Value simdReluNative(int argCount, Value* args) {
    return simdTensorOrListUnaryOp(argCount, args, simdVectorRelu);
}

static Value simdTanhNative(int argCount, Value* args) {
    return simdTensorOrListUnaryOp(argCount, args, simdVectorTanh);
}

static Value simdLeakyReluNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) return NONE_VAL;
    ObjList* list = AS_LIST(args[0]);
    double alpha = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 0.01;
    int count = list->items.count;
    ObjList* res = newListWithCapacity(count);
    push(OBJ_VAL(res));
    for (int i = 0; i < count; i++) {
        double v = IS_NUMBER(list->items.values[i]) ? AS_NUMBER(list->items.values[i]) : 0.0;
        res->items.values[i] = FLOAT_VAL(v > 0.0 ? v : (v * alpha));
    }
    pop();
    return OBJ_VAL(res);
}

static Value simdArgmaxNative(int argCount, Value* args) {
    if (argCount < 1) return INT_VAL(0);
    if (IS_TENSOR(args[0])) return INT_VAL(simdVectorArgmax(AS_TENSOR(args[0])->data, (size_t)AS_TENSOR(args[0])->totalElements));
    if (IS_LIST(args[0])) {
        ObjList* l = AS_LIST(args[0]);
        int mIdx = 0; double mV = -1e30;
        for (int i = 0; i < l->items.count; i++) {
            double v = IS_NUMBER(l->items.values[i]) ? AS_NUMBER(l->items.values[i]) : 0.0;
            if (i == 0 || v > mV) { mV = v; mIdx = i; }
        }
        return INT_VAL(mIdx);
    }
    return INT_VAL(0);
}

static Value simdArgminNative(int argCount, Value* args) {
    if (argCount < 1) return INT_VAL(0);
    if (IS_TENSOR(args[0])) return INT_VAL(simdVectorArgmin(AS_TENSOR(args[0])->data, (size_t)AS_TENSOR(args[0])->totalElements));
    if (IS_LIST(args[0])) {
        ObjList* l = AS_LIST(args[0]);
        int mIdx = 0; double mV = 1e30;
        for (int i = 0; i < l->items.count; i++) {
            double v = IS_NUMBER(l->items.values[i]) ? AS_NUMBER(l->items.values[i]) : 0.0;
            if (i == 0 || v < mV) { mV = v; mIdx = i; }
        }
        return INT_VAL(mIdx);
    }
    return INT_VAL(0);
}

static Value simdIsAvailableNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return BOOL_VAL(simdIsAvx2Supported() || simdIsSse4Supported() || simdIsNeonSupported());
}

static Value simdAvx2AvailableNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return BOOL_VAL(simdIsAvx2Supported());
}

static Value simdTransposeNative(int argCount, Value* args) {
    if (argCount < 1) return NONE_VAL;
    if (IS_TENSOR(args[0])) {
        ObjTensor* a = AS_TENSOR(args[0]);
        if (a->ndim == 2) {
            int64_t outShape[2] = { a->shape[1], a->shape[0] };
            ObjTensor* out = newTensor(2, outShape);
            push(OBJ_VAL(out));
            simdMatrixTranspose(a->data, out->data, (size_t)a->shape[0], (size_t)a->shape[1]);
            pop();
            return OBJ_VAL(out);
        }
    }
    if (IS_LIST(args[0])) {
        ObjList* m = AS_LIST(args[0]);
        int rows = m->items.count;
        if (rows == 0 || !IS_LIST(m->items.values[0])) return OBJ_VAL(newList());
        int cols = AS_LIST(m->items.values[0])->items.count;
        ObjList* outMat = newList();
        push(OBJ_VAL(outMat));
        for (int c = 0; c < cols; c++) {
            ObjList* row = newList();
            push(OBJ_VAL(row));
            for (int r = 0; r < rows; r++) {
                ObjList* srcRow = AS_LIST(m->items.values[r]);
                Value v = (c < srcRow->items.count) ? srcRow->items.values[c] : FLOAT_VAL(0.0);
                listAppend(row, v);
            }
            listAppend(outMat, OBJ_VAL(row));
            pop();
        }
        pop();
        return OBJ_VAL(outMat);
    }
    return NONE_VAL;
}

void registerBuiltinStdlibSimd(ObjModule* simdMod) {
    defineNativeInTable(&simdMod->globals, "add", simdAddNative, 2);
    defineNativeInTable(&simdMod->globals, "sub", simdSubNative, 2);
    defineNativeInTable(&simdMod->globals, "mul", simdMulNative, 2);
    defineNativeInTable(&simdMod->globals, "div", simdDivNative, 2);
    defineNativeInTable(&simdMod->globals, "scale", simdScaleNative, 2);
    defineNativeInTable(&simdMod->globals, "dot", simdDotNative, 2);
    defineNativeInTable(&simdMod->globals, "norm", simdNormNative, 1);
    defineNativeInTable(&simdMod->globals, "base3_pack", simdBase3PackNative, 1);
    defineNativeInTable(&simdMod->globals, "base3_unpack", simdBase3UnpackNative, 2);
    defineNativeInTable(&simdMod->globals, "quantize_ternary", simdQuantizeTernaryNative, -1);
    defineNativeInTable(&simdMod->globals, "softmax", simdSoftmaxNative, -1);
    defineNativeInTable(&simdMod->globals, "rms_norm", simdRmsNormNative, -1);
    defineNativeInTable(&simdMod->globals, "layer_norm", simdLayerNormNative, -1);
    defineNativeInTable(&simdMod->globals, "gelu", simdGeluNative, 1);
    defineNativeInTable(&simdMod->globals, "silu", simdSiluNative, 1);
    defineNativeInTable(&simdMod->globals, "sigmoid", simdSigmoidNative, 1);
    defineNativeInTable(&simdMod->globals, "relu", simdReluNative, 1);
    defineNativeInTable(&simdMod->globals, "leaky_relu", simdLeakyReluNative, -1);
    defineNativeInTable(&simdMod->globals, "cosine_similarity", simdCosineSimilarityNative, 2);
    defineNativeInTable(&simdMod->globals, "topk", simdTopkNative, 2);
    defineNativeInTable(&simdMod->globals, "sample_multinomial", simdSampleMultinomialNative, 1);
    defineNativeInTable(&simdMod->globals, "matmul", simdMatmul2dNative, 2);
    defineNativeInTable(&simdMod->globals, "matmul_2d", simdMatmul2dNative, 2);
    defineNativeInTable(&simdMod->globals, "transpose", simdTransposeNative, 1);
    defineNativeInTable(&simdMod->globals, "argmax", simdArgmaxNative, 1);
    defineNativeInTable(&simdMod->globals, "argmin", simdArgminNative, 1);
    defineNativeInTable(&simdMod->globals, "is_available", simdIsAvailableNative, 0);
    defineNativeInTable(&simdMod->globals, "avx2_available", simdAvx2AvailableNative, 0);
    defineNativeInTable(&simdMod->globals, "fma", simdFmaNative, 3);
    defineNativeInTable(&simdMod->globals, "sum", simdSumNative, 1);
    defineNativeInTable(&simdMod->globals, "min", simdMinNative, 1);
    defineNativeInTable(&simdMod->globals, "max", simdMaxNative, 1);
    defineNativeInTable(&simdMod->globals, "variance", simdVarianceNative, -1);
    defineNativeInTable(&simdMod->globals, "std", simdStdNative, -1);
    defineNativeInTable(&simdMod->globals, "normalize", simdNormalizeNative, -1);
    defineNativeInTable(&simdMod->globals, "cumsum", simdCumsumNative, -1);
    defineNativeInTable(&simdMod->globals, "exp", simdExpNative, 1);
    defineNativeInTable(&simdMod->globals, "log", simdLogNative, 1);
    defineNativeInTable(&simdMod->globals, "sqrt", simdSqrtNative, 1);
    defineNativeInTable(&simdMod->globals, "abs", simdAbsNative, 1);
    defineNativeInTable(&simdMod->globals, "pow", simdPowNative, 2);
    defineNativeInTable(&simdMod->globals, "clamp", simdClampNative, 3);
    defineNativeInTable(&simdMod->globals, "tanh", simdTanhNative, 1);
    registerBuiltinStdlibSimdNeural(simdMod);
}
