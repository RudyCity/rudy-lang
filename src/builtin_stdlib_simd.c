#include "rudy/builtin_internal.h"
#include "rudy/simd_vector.h"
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
    if (argCount < 1 || !IS_LIST(args[0])) {
        runtimeError("simd.base3_pack() requires a list of trits {-1, 0, 1}.");
        return NONE_VAL;
    }
    ObjList* list = AS_LIST(args[0]);
    int count = list->items.count;
    int numChunks = (count + 9) / 10;
    char* buffer = (char*)malloc((size_t)numChunks * 4 + 1);
    if (!buffer) return NONE_VAL;

    int offset = 0;
    for (int c = 0; c < numChunks; c++) {
        uint16_t acc = 0;
        uint16_t p3 = 1;
        for (int i = 0; i < 10; i++) {
            int idx = c * 10 + i;
            int trit = 0;
            if (idx < count) {
                Value v = list->items.values[idx];
                double num = IS_INT(v) ? (double)AS_INT(v) : (IS_FLOAT(v) ? AS_FLOAT(v) : 0.0);
                if (num > 0.3) trit = 1;
                else if (num < -0.3) trit = -1;
                else trit = 0;
            }
            uint16_t digit = (uint16_t)(trit + 1); // 0, 1, 2
            acc += digit * p3;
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
    if (argCount < 2 || !IS_STRING(args[0]) || !IS_INT(args[1])) {
        runtimeError("simd.base3_unpack() requires (hex_str, count).");
        return NONE_VAL;
    }
    ObjString* str = AS_STRING(args[0]);
    int64_t targetCount = AS_INT(args[1]);
    ObjList* list = newList();
    push(OBJ_VAL(list));

    int numChunks = str->length / 4;
    int produced = 0;
    for (int c = 0; c < numChunks && produced < targetCount; c++) {
        char chunkHex[5] = {0};
        memcpy(chunkHex, str->chars + c * 4, 4);
        uint32_t val = (uint32_t)strtoul(chunkHex, NULL, 16);
        for (int i = 0; i < 10 && produced < targetCount; i++) {
            int digit = (int)(val % 3);
            int trit = digit - 1; // -1, 0, 1
            listAppend(list, INT_VAL(trit));
            val /= 3;
            produced++;
        }
    }
    pop();
    return OBJ_VAL(list);
}

static Value simdQuantizeTernaryNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) {
        runtimeError("simd.quantize_ternary() requires a list of numbers.");
        return NONE_VAL;
    }
    ObjList* list = AS_LIST(args[0]);
    double gamma = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 1.0;
    if (gamma <= 1e-8) gamma = 1.0;

    int count = list->items.count;
    ObjList* res = newListWithCapacity(count);
    push(OBJ_VAL(res));
    for (int i = 0; i < count; i++) {
        Value v = list->items.values[i];
        double num = IS_NUMBER(v) ? AS_NUMBER(v) : 0.0;
        double scaled = num / gamma;
        int trit = 0;
        if (scaled > 0.5) trit = 1;
        else if (scaled < -0.5) trit = -1;
        res->items.values[i] = INT_VAL(trit);
    }
    pop();
    return OBJ_VAL(res);
}

static Value simdSoftmaxNative(int argCount, Value* args) {
    if (argCount < 1) {
        runtimeError("simd.softmax() requires a list or tensor argument.");
        return NONE_VAL;
    }
    if (IS_TENSOR(args[0])) {
        ObjTensor* a = AS_TENSOR(args[0]);
        ObjTensor* res = newTensor(a->ndim, a->shape);
        push(OBJ_VAL(res));
        simdVectorSoftmax(a->data, res->data, (size_t)a->totalElements);
        pop();
        return OBJ_VAL(res);
    }
    if (IS_LIST(args[0])) {
        ObjList* list = AS_LIST(args[0]);
        int count = list->items.count;
        if (count == 0) return OBJ_VAL(newList());

        double temp = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 1.0;
        if (temp <= 1e-8) temp = 1.0;

        double maxVal = -1e30;
        for (int i = 0; i < count; i++) {
            double v = IS_NUMBER(list->items.values[i]) ? AS_NUMBER(list->items.values[i]) : 0.0;
            if (v > maxVal) maxVal = v;
        }

        double sumExp = 0.0;
        double* exps = (double*)malloc(sizeof(double) * (size_t)count);
        if (!exps) return NONE_VAL;

        for (int i = 0; i < count; i++) {
            double v = IS_NUMBER(list->items.values[i]) ? AS_NUMBER(list->items.values[i]) : 0.0;
            exps[i] = exp((v - maxVal) / temp);
            sumExp += exps[i];
        }

        ObjList* res = newListWithCapacity(count);
        push(OBJ_VAL(res));
        for (int i = 0; i < count; i++) {
            res->items.values[i] = FLOAT_VAL(exps[i] / (sumExp > 1e-12 ? sumExp : 1.0));
        }
        free(exps);
        pop();
        return OBJ_VAL(res);
    }
    runtimeError("simd.softmax() requires a list or tensor of numbers.");
    return NONE_VAL;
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
    if (argCount < 1) return NONE_VAL;
    if (IS_TENSOR(args[0])) {
        ObjTensor* a = AS_TENSOR(args[0]);
        ObjTensor* res = newTensor(a->ndim, a->shape);
        push(OBJ_VAL(res));
        simdVectorGelu(a->data, res->data, (size_t)a->totalElements);
        pop();
        return OBJ_VAL(res);
    }
    if (IS_LIST(args[0])) {
        ObjList* list = AS_LIST(args[0]);
        int count = list->items.count;
        ObjList* res = newListWithCapacity(count);
        push(OBJ_VAL(res));
        const double sqrt_2_over_pi = 0.7978845608028654;
        for (int i = 0; i < count; i++) {
            double x = IS_NUMBER(list->items.values[i]) ? AS_NUMBER(list->items.values[i]) : 0.0;
            double cdf = 0.5 * (1.0 + tanh(sqrt_2_over_pi * (x + 0.044715 * x * x * x)));
            res->items.values[i] = FLOAT_VAL(x * cdf);
        }
        pop();
        return OBJ_VAL(res);
    }
    return NONE_VAL;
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

static Value simdLinearNative(int argCount, Value* args) {
    if (argCount < 4 || !IS_LIST(args[0]) || !IS_LIST(args[1]) || !IS_INT(args[2]) || !IS_INT(args[3])) {
        return OBJ_VAL(newList());
    }
    ObjList* x = AS_LIST(args[0]);
    ObjList* w = AS_LIST(args[1]);
    int out_feat = (int)AS_INT(args[2]);
    int in_feat = (int)AS_INT(args[3]);

    if (x->items.count < in_feat || w->items.count < out_feat * in_feat) {
        return OBJ_VAL(newList());
    }

    ObjList* res = newListWithCapacity(out_feat);
    push(OBJ_VAL(res));

    for (int c = 0; c < out_feat; c++) {
        int offset = c * in_feat;
        double total = 0.0;
        for (int k = 0; k < in_feat; k++) {
            double xk = IS_NUMBER(x->items.values[k]) ? AS_NUMBER(x->items.values[k]) : 0.0;
            double wk = IS_NUMBER(w->items.values[offset + k]) ? AS_NUMBER(w->items.values[offset + k]) : 0.0;
            total += xk * wk;
        }
        res->items.values[c] = FLOAT_VAL(total);
    }
    pop();
    return OBJ_VAL(res);
}

static Value simdBatchLinearNative(int argCount, Value* args) {
    if (argCount < 5 || !IS_LIST(args[0]) || !IS_LIST(args[1]) || !IS_INT(args[2]) || !IS_INT(args[3]) || !IS_INT(args[4])) {
        return OBJ_VAL(newList());
    }
    ObjList* x_batch = AS_LIST(args[0]);
    ObjList* w = AS_LIST(args[1]);
    int batch_size = (int)AS_INT(args[2]);
    int out_feat = (int)AS_INT(args[3]);
    int in_feat = (int)AS_INT(args[4]);

    if (x_batch->items.count < batch_size * in_feat || w->items.count < out_feat * in_feat) {
        return OBJ_VAL(newList());
    }

    int total_out = batch_size * out_feat;
    ObjList* res = newListWithCapacity(total_out);
    push(OBJ_VAL(res));

    for (int b = 0; b < batch_size; b++) {
        int b_offset = b * in_feat;
        int out_b_offset = b * out_feat;

        for (int c = 0; c < out_feat; c++) {
            int w_offset = c * in_feat;
            double total = 0.0;
            for (int k = 0; k < in_feat; k++) {
                double xk = IS_NUMBER(x_batch->items.values[b_offset + k]) ? AS_NUMBER(x_batch->items.values[b_offset + k]) : 0.0;
                double wk = IS_NUMBER(w->items.values[w_offset + k]) ? AS_NUMBER(w->items.values[w_offset + k]) : 0.0;
                total += xk * wk;
            }
            res->items.values[out_b_offset + c] = FLOAT_VAL(total);
        }
    }
    pop();
    return OBJ_VAL(res);
}

static Value simdSigmoidNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) return NONE_VAL;
    ObjList* list = AS_LIST(args[0]);
    int count = list->items.count;
    ObjList* res = newListWithCapacity(count);
    push(OBJ_VAL(res));
    for (int i = 0; i < count; i++) {
        double v = IS_NUMBER(list->items.values[i]) ? AS_NUMBER(list->items.values[i]) : 0.0;
        double sig = 1.0 / (1.0 + exp(-v));
        res->items.values[i] = FLOAT_VAL(sig);
    }
    pop();
    return OBJ_VAL(res);
}

static Value simdReluNative(int argCount, Value* args) {
    if (argCount < 1) return NONE_VAL;
    if (IS_TENSOR(args[0])) {
        ObjTensor* a = AS_TENSOR(args[0]);
        ObjTensor* res = newTensor(a->ndim, a->shape);
        push(OBJ_VAL(res));
        simdVectorRelu(a->data, res->data, (size_t)a->totalElements);
        pop();
        return OBJ_VAL(res);
    }
    if (IS_LIST(args[0])) {
        ObjList* list = AS_LIST(args[0]);
        int count = list->items.count;
        ObjList* res = newListWithCapacity(count);
        push(OBJ_VAL(res));
        for (int i = 0; i < count; i++) {
            double v = IS_NUMBER(list->items.values[i]) ? AS_NUMBER(list->items.values[i]) : 0.0;
            res->items.values[i] = FLOAT_VAL(v > 0.0 ? v : 0.0);
        }
        pop();
        return OBJ_VAL(res);
    }
    return NONE_VAL;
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

static Value simdCrossEntropyNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_LIST(args[0]) || !IS_INT(args[1])) return FLOAT_VAL(0.0);
    ObjList* logits = AS_LIST(args[0]);
    int target = (int)AS_INT(args[1]);
    if (logits->items.count == 0 || target < 0 || target >= logits->items.count) return FLOAT_VAL(0.0);

    double maxVal = -1e30, sumExp = 0.0;
    for (int i = 0; i < logits->items.count; i++) {
        double v = IS_NUMBER(logits->items.values[i]) ? AS_NUMBER(logits->items.values[i]) : 0.0;
        if (v > maxVal) maxVal = v;
    }
    for (int i = 0; i < logits->items.count; i++) {
        double v = IS_NUMBER(logits->items.values[i]) ? AS_NUMBER(logits->items.values[i]) : 0.0;
        sumExp += exp(v - maxVal);
    }
    double targetVal = IS_NUMBER(logits->items.values[target]) ? AS_NUMBER(logits->items.values[target]) : 0.0;
    return FLOAT_VAL(-((targetVal - maxVal) - log(sumExp)));
}

static Value simdCrossEntropyGradNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_LIST(args[0]) || !IS_INT(args[1])) return NONE_VAL;
    ObjList* logits = AS_LIST(args[0]);
    int target = (int)AS_INT(args[1]);
    int count = logits->items.count;
    if (count == 0 || target < 0 || target >= count) return NONE_VAL;

    double maxVal = -1e30, sumExp = 0.0;
    for (int i = 0; i < count; i++) {
        double v = IS_NUMBER(logits->items.values[i]) ? AS_NUMBER(logits->items.values[i]) : 0.0;
        if (v > maxVal) maxVal = v;
    }
    for (int i = 0; i < count; i++) {
        double v = IS_NUMBER(logits->items.values[i]) ? AS_NUMBER(logits->items.values[i]) : 0.0;
        sumExp += exp(v - maxVal);
    }
    double targetVal = IS_NUMBER(logits->items.values[target]) ? AS_NUMBER(logits->items.values[target]) : 0.0;
    double loss = -((targetVal - maxVal) - log(sumExp));

    ObjList* grads = newListWithCapacity(count);
    push(OBJ_VAL(grads));
    for (int i = 0; i < count; i++) {
        double v = IS_NUMBER(logits->items.values[i]) ? AS_NUMBER(logits->items.values[i]) : 0.0;
        double prob = exp(v - maxVal) / sumExp;
        double g = (i == target) ? (prob - 1.0) : prob;
        grads->items.values[i] = FLOAT_VAL(g);
    }

    ObjDict* res = newDict();
    push(OBJ_VAL(res));
    dictSet(res, OBJ_VAL(copyString("loss", 4)), FLOAT_VAL(loss));
    dictSet(res, OBJ_VAL(copyString("grads", 5)), OBJ_VAL(grads));
    pop();
    pop();
    return OBJ_VAL(res);
}

static Value simdAttentionContextNative(int argCount, Value* args) {
    if (argCount < 3 || !IS_LIST(args[0]) || !IS_LIST(args[1]) || !IS_INT(args[2])) {
        return OBJ_VAL(newList());
    }
    ObjList* weights = AS_LIST(args[0]);
    ObjList* v_list = AS_LIST(args[1]);
    int dim = (int)AS_INT(args[2]);
    int seq_len = weights->items.count < v_list->items.count ? weights->items.count : v_list->items.count;

    if (seq_len == 0 || dim == 0) return OBJ_VAL(newList());

    ObjList* out = newListWithCapacity(dim);
    push(OBJ_VAL(out));

    double* acc = (double*)calloc(dim, sizeof(double));
    if (!acc) {
        pop();
        return OBJ_VAL(newList());
    }

    for (int t = 0; t < seq_len; t++) {
        double w = IS_NUMBER(weights->items.values[t]) ? AS_NUMBER(weights->items.values[t]) : 0.0;
        if (fabs(w) < 1e-9 || !IS_LIST(v_list->items.values[t])) continue;
        ObjList* vt = AS_LIST(v_list->items.values[t]);
        int n = vt->items.count < dim ? vt->items.count : dim;

        for (int k = 0; k < n; k++) {
            double vk = IS_NUMBER(vt->items.values[k]) ? AS_NUMBER(vt->items.values[k]) : 0.0;
            acc[k] += w * vk;
        }
    }

    for (int d = 0; d < dim; d++) {
        out->items.values[d] = FLOAT_VAL(acc[d]);
    }
    free(acc);
    pop();
    return OBJ_VAL(out);
}

Value simdRoPENative(int argCount, Value* args) {
    if (argCount < 3 || !IS_LIST(args[0]) || !IS_INT(args[1]) || !IS_INT(args[2])) {
        return OBJ_VAL(newList());
    }
    ObjList* x = AS_LIST(args[0]);
    int pos = (int)AS_INT(args[1]);
    int dim = (int)AS_INT(args[2]);
    double theta = (argCount >= 4 && IS_NUMBER(args[3])) ? AS_NUMBER(args[3]) : 10000.0;

    if (x->items.count < dim || dim % 2 != 0) {
        return OBJ_VAL(x);
    }

    ObjList* out = newListWithCapacity(dim);
    push(OBJ_VAL(out));

    for (int i = 0; i < dim; i += 2) {
        double x0 = IS_NUMBER(x->items.values[i]) ? AS_NUMBER(x->items.values[i]) : 0.0;
        double x1 = IS_NUMBER(x->items.values[i+1]) ? AS_NUMBER(x->items.values[i+1]) : 0.0;
        double freq = 1.0 / pow(theta, (double)i / (double)dim);
        double angle = (double)pos * freq;
        double c = cos(angle);
        double s = sin(angle);
        out->items.values[i] = FLOAT_VAL(x0 * c - x1 * s);
        out->items.values[i+1] = FLOAT_VAL(x0 * s + x1 * c);
    }
    pop();
    return OBJ_VAL(out);
}

Value simdFlashAttentionNative(int argCount, Value* args) {
    if (argCount < 3 || !IS_LIST(args[0]) || !IS_LIST(args[1]) || !IS_LIST(args[2])) {
        return OBJ_VAL(newList());
    }
    ObjList* q = AS_LIST(args[0]);
    ObjList* k_list = AS_LIST(args[1]);
    ObjList* v_list = AS_LIST(args[2]);
    int dim = (argCount >= 4 && IS_INT(args[3])) ? (int)AS_INT(args[3]) : q->items.count;
    double scale = (argCount >= 5 && IS_NUMBER(args[4])) ? AS_NUMBER(args[4]) : (dim > 0 ? (1.0 / sqrt((double)dim)) : 1.0);

    int seq_len = k_list->items.count < v_list->items.count ? k_list->items.count : v_list->items.count;
    if (seq_len == 0 || dim == 0 || q->items.count < dim) return OBJ_VAL(newList());

    ObjList* out = newListWithCapacity(dim);
    push(OBJ_VAL(out));

    double* acc = (double*)calloc(dim, sizeof(double));
    if (!acc) {
        pop();
        return OBJ_VAL(newList());
    }

    double m = -1e30;
    double l = 0.0;

    for (int t = 0; t < seq_len; t++) {
        if (!IS_LIST(k_list->items.values[t]) || !IS_LIST(v_list->items.values[t])) continue;
        ObjList* kt = AS_LIST(k_list->items.values[t]);
        ObjList* vt = AS_LIST(v_list->items.values[t]);
        int n = kt->items.count < dim ? kt->items.count : dim;

        double dot_val = 0.0;
        for (int k = 0; k < n; k++) {
            double qk = IS_NUMBER(q->items.values[k]) ? AS_NUMBER(q->items.values[k]) : 0.0;
            double kk = IS_NUMBER(kt->items.values[k]) ? AS_NUMBER(kt->items.values[k]) : 0.0;
            dot_val += qk * kk;
        }
        double s = dot_val * scale;

        double m_new = s > m ? s : m;
        double alpha = exp(m - m_new);
        double beta = exp(s - m_new);
        l = l * alpha + beta;

        int vn = vt->items.count < dim ? vt->items.count : dim;
        for (int d = 0; d < vn; d++) {
            double vd = IS_NUMBER(vt->items.values[d]) ? AS_NUMBER(vt->items.values[d]) : 0.0;
            acc[d] = acc[d] * alpha + beta * vd;
        }
        m = m_new;
    }

    double inv_l = l > 1e-12 ? (1.0 / l) : 1.0;
    for (int d = 0; d < dim; d++) {
        out->items.values[d] = FLOAT_VAL(acc[d] * inv_l);
    }
    free(acc);
    pop();
    return OBJ_VAL(out);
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
    defineNativeInTable(&simdMod->globals, "linear", simdLinearNative, 4);
    defineNativeInTable(&simdMod->globals, "batch_linear", simdBatchLinearNative, 5);
    defineNativeInTable(&simdMod->globals, "attention_context", simdAttentionContextNative, 3);
    defineNativeInTable(&simdMod->globals, "rope", simdRoPENative, -1);
    defineNativeInTable(&simdMod->globals, "flash_attention", simdFlashAttentionNative, -1);
    defineNativeInTable(&simdMod->globals, "cross_entropy", simdCrossEntropyNative, 2);
    defineNativeInTable(&simdMod->globals, "cross_entropy_grad", simdCrossEntropyGradNative, 2);
}
