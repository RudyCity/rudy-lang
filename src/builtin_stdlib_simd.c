#include "rudy/builtin_internal.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

// 27. simd module
static Value simdAddNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_LIST(args[0]) || !IS_LIST(args[1])) {
        runtimeError("simd.add() requires two list arguments.");
        return NONE_VAL;
    }
    ObjList* a = AS_LIST(args[0]);
    ObjList* b = AS_LIST(args[1]);
    int len = a->items.count < b->items.count ? a->items.count : b->items.count;
    ObjList* result = newListWithCapacity(len);
    push(OBJ_VAL(result));
    
    int i = 0;
    int unroll = len - (len % 4);
    for (; i < unroll; i += 4) {
        result->items.values[i]     = FLOAT_VAL(AS_NUMBER(a->items.values[i])     + AS_NUMBER(b->items.values[i]));
        result->items.values[i + 1] = FLOAT_VAL(AS_NUMBER(a->items.values[i + 1]) + AS_NUMBER(b->items.values[i + 1]));
        result->items.values[i + 2] = FLOAT_VAL(AS_NUMBER(a->items.values[i + 2]) + AS_NUMBER(b->items.values[i + 2]));
        result->items.values[i + 3] = FLOAT_VAL(AS_NUMBER(a->items.values[i + 3]) + AS_NUMBER(b->items.values[i + 3]));
    }
    for (; i < len; i++) {
        result->items.values[i] = FLOAT_VAL(AS_NUMBER(a->items.values[i]) + AS_NUMBER(b->items.values[i]));
    }
    pop();
    return OBJ_VAL(result);
}

Value simdMulNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_LIST(args[0]) || !IS_LIST(args[1])) {
        runtimeError("simd.mul() requires two list arguments.");
        return NONE_VAL;
    }
    ObjList* a = AS_LIST(args[0]);
    ObjList* b = AS_LIST(args[1]);
    int len = a->items.count < b->items.count ? a->items.count : b->items.count;
    ObjList* result = newListWithCapacity(len);
    push(OBJ_VAL(result));
    
    int i = 0;
    int unroll = len - (len % 4);
    for (; i < unroll; i += 4) {
        result->items.values[i]     = FLOAT_VAL(AS_NUMBER(a->items.values[i])     * AS_NUMBER(b->items.values[i]));
        result->items.values[i + 1] = FLOAT_VAL(AS_NUMBER(a->items.values[i + 1]) * AS_NUMBER(b->items.values[i + 1]));
        result->items.values[i + 2] = FLOAT_VAL(AS_NUMBER(a->items.values[i + 2]) * AS_NUMBER(b->items.values[i + 2]));
        result->items.values[i + 3] = FLOAT_VAL(AS_NUMBER(a->items.values[i + 3]) * AS_NUMBER(b->items.values[i + 3]));
    }
    for (; i < len; i++) {
        result->items.values[i] = FLOAT_VAL(AS_NUMBER(a->items.values[i]) * AS_NUMBER(b->items.values[i]));
    }
    pop();
    return OBJ_VAL(result);
}

static Value simdDotNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_LIST(args[0]) || !IS_LIST(args[1])) {
        runtimeError("simd.dot() requires two list arguments.");
        return NONE_VAL;
    }
    ObjList* a = AS_LIST(args[0]);
    ObjList* b = AS_LIST(args[1]);
    int len = a->items.count < b->items.count ? a->items.count : b->items.count;
    double dot0 = 0.0, dot1 = 0.0, dot2 = 0.0, dot3 = 0.0;
    int i = 0;
    int unroll = len - (len % 4);
    for (; i < unroll; i += 4) {
        dot0 += AS_NUMBER(a->items.values[i])     * AS_NUMBER(b->items.values[i]);
        dot1 += AS_NUMBER(a->items.values[i + 1]) * AS_NUMBER(b->items.values[i + 1]);
        dot2 += AS_NUMBER(a->items.values[i + 2]) * AS_NUMBER(b->items.values[i + 2]);
        dot3 += AS_NUMBER(a->items.values[i + 3]) * AS_NUMBER(b->items.values[i + 3]);
    }
    double totalDot = (dot0 + dot1) + (dot2 + dot3);
    for (; i < len; i++) {
        totalDot += AS_NUMBER(a->items.values[i]) * AS_NUMBER(b->items.values[i]);
    }
    return FLOAT_VAL(totalDot);
}

static Value simdNormNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) {
        runtimeError("simd.norm() requires a list argument.");
        return NONE_VAL;
    }
    ObjList* a = AS_LIST(args[0]);
    int len = a->items.count;
    double sumSq0 = 0.0, sumSq1 = 0.0, sumSq2 = 0.0, sumSq3 = 0.0;
    int i = 0;
    int unroll = len - (len % 4);
    for (; i < unroll; i += 4) {
        double v0 = AS_NUMBER(a->items.values[i]);
        double v1 = AS_NUMBER(a->items.values[i + 1]);
        double v2 = AS_NUMBER(a->items.values[i + 2]);
        double v3 = AS_NUMBER(a->items.values[i + 3]);
        sumSq0 += v0 * v0;
        sumSq1 += v1 * v1;
        sumSq2 += v2 * v2;
        sumSq3 += v3 * v3;
    }
    double totalSumSq = (sumSq0 + sumSq1) + (sumSq2 + sumSq3);
    for (; i < len; i++) {
        double v = AS_NUMBER(a->items.values[i]);
        totalSumSq += v * v;
    }
    return FLOAT_VAL(sqrt(totalSumSq));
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
    if (argCount < 1 || !IS_LIST(args[0])) {
        runtimeError("simd.softmax() requires a list of numbers.");
        return NONE_VAL;
    }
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
    double* exps = (double*)malloc(sizeof(double) * (count > 0 ? count : 1));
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
    if (argCount < 1 || !IS_LIST(args[0])) {
        runtimeError("simd.gelu() requires a list of numbers.");
        return NONE_VAL;
    }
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

static Value simdCosineSimilarityNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_LIST(args[0]) || !IS_LIST(args[1])) {
        runtimeError("simd.cosine_similarity() requires two lists.");
        return FLOAT_VAL(0.0);
    }
    ObjList* a = AS_LIST(args[0]);
    ObjList* b = AS_LIST(args[1]);
    int len = a->items.count < b->items.count ? a->items.count : b->items.count;
    double dot0 = 0.0, dot1 = 0.0, dot2 = 0.0, dot3 = 0.0;
    double sumSqA0 = 0.0, sumSqA1 = 0.0, sumSqA2 = 0.0, sumSqA3 = 0.0;
    double sumSqB0 = 0.0, sumSqB1 = 0.0, sumSqB2 = 0.0, sumSqB3 = 0.0;
    int i = 0;
    int unroll = len - (len % 4);
    for (; i < unroll; i += 4) {
        double va0 = AS_NUMBER(a->items.values[i]);     double vb0 = AS_NUMBER(b->items.values[i]);
        double va1 = AS_NUMBER(a->items.values[i + 1]); double vb1 = AS_NUMBER(b->items.values[i + 1]);
        double va2 = AS_NUMBER(a->items.values[i + 2]); double vb2 = AS_NUMBER(b->items.values[i + 2]);
        double va3 = AS_NUMBER(a->items.values[i + 3]); double vb3 = AS_NUMBER(b->items.values[i + 3]);

        dot0 += va0 * vb0; sumSqA0 += va0 * va0; sumSqB0 += vb0 * vb0;
        dot1 += va1 * vb1; sumSqA1 += va1 * va1; sumSqB1 += vb1 * vb1;
        dot2 += va2 * vb2; sumSqA2 += va2 * va2; sumSqB2 += vb2 * vb2;
        dot3 += va3 * vb3; sumSqA3 += va3 * va3; sumSqB3 += vb3 * vb3;
    }
    double totalDot = (dot0 + dot1) + (dot2 + dot3);
    double totalSumSqA = (sumSqA0 + sumSqA1) + (sumSqA2 + sumSqA3);
    double totalSumSqB = (sumSqB0 + sumSqB1) + (sumSqB2 + sumSqB3);
    for (; i < len; i++) {
        double va = AS_NUMBER(a->items.values[i]);
        double vb = AS_NUMBER(b->items.values[i]);
        totalDot += va * vb;
        totalSumSqA += va * va;
        totalSumSqB += vb * vb;
    }
    double denom = sqrt(totalSumSqA) * sqrt(totalSumSqB);
    if (denom < 1e-12) return FLOAT_VAL(0.0);
    return FLOAT_VAL(totalDot / denom);
}

static Value simdTopkNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_LIST(args[0]) || !IS_INT(args[1])) {
        runtimeError("simd.topk() requires (list, k).");
        return NONE_VAL;
    }
    ObjList* list = AS_LIST(args[0]);
    int k = (int)AS_INT(args[1]);
    if (k > list->items.count) k = list->items.count;
    if (k <= 0) k = 0;

    int* idxs = (int*)malloc(sizeof(int) * (list->items.count > 0 ? list->items.count : 1));
    double* vals = (double*)malloc(sizeof(double) * (list->items.count > 0 ? list->items.count : 1));
    if (!idxs || !vals) return NONE_VAL;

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

    ObjList* outVals = newListWithCapacity(k); push(OBJ_VAL(outVals));
    ObjList* outIdxs = newListWithCapacity(k); push(OBJ_VAL(outIdxs));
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
    if (argCount < 2 || !IS_LIST(args[0]) || !IS_LIST(args[1])) {
        runtimeError("simd.matmul_2d() requires two 2D lists.");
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
        pop(); // outRow
    }
    pop(); // outMat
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
        double sum0 = 0.0, sum1 = 0.0, sum2 = 0.0, sum3 = 0.0;
        int k = 0;
        for (; k + 4 <= in_feat; k += 4) {
            double x0 = IS_NUMBER(x->items.values[k + 0]) ? AS_NUMBER(x->items.values[k + 0]) : 0.0;
            double w0 = IS_NUMBER(w->items.values[offset + k + 0]) ? AS_NUMBER(w->items.values[offset + k + 0]) : 0.0;
            sum0 += x0 * w0;

            double x1 = IS_NUMBER(x->items.values[k + 1]) ? AS_NUMBER(x->items.values[k + 1]) : 0.0;
            double w1 = IS_NUMBER(w->items.values[offset + k + 1]) ? AS_NUMBER(w->items.values[offset + k + 1]) : 0.0;
            sum1 += x1 * w1;

            double x2 = IS_NUMBER(x->items.values[k + 2]) ? AS_NUMBER(x->items.values[k + 2]) : 0.0;
            double w2 = IS_NUMBER(w->items.values[offset + k + 2]) ? AS_NUMBER(w->items.values[offset + k + 2]) : 0.0;
            sum2 += x2 * w2;

            double x3 = IS_NUMBER(x->items.values[k + 3]) ? AS_NUMBER(x->items.values[k + 3]) : 0.0;
            double w3 = IS_NUMBER(w->items.values[offset + k + 3]) ? AS_NUMBER(w->items.values[offset + k + 3]) : 0.0;
            sum3 += x3 * w3;
        }
        double total = sum0 + sum1 + sum2 + sum3;
        for (; k < in_feat; k++) {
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
            double sum0 = 0.0, sum1 = 0.0, sum2 = 0.0, sum3 = 0.0;
            int k = 0;
            for (; k + 4 <= in_feat; k += 4) {
                double x0 = IS_NUMBER(x_batch->items.values[b_offset + k + 0]) ? AS_NUMBER(x_batch->items.values[b_offset + k + 0]) : 0.0;
                double w0 = IS_NUMBER(w->items.values[w_offset + k + 0]) ? AS_NUMBER(w->items.values[w_offset + k + 0]) : 0.0;
                sum0 += x0 * w0;

                double x1 = IS_NUMBER(x_batch->items.values[b_offset + k + 1]) ? AS_NUMBER(x_batch->items.values[b_offset + k + 1]) : 0.0;
                double w1 = IS_NUMBER(w->items.values[w_offset + k + 1]) ? AS_NUMBER(w->items.values[w_offset + k + 1]) : 0.0;
                sum1 += x1 * w1;

                double x2 = IS_NUMBER(x_batch->items.values[b_offset + k + 2]) ? AS_NUMBER(x_batch->items.values[b_offset + k + 2]) : 0.0;
                double w2 = IS_NUMBER(w->items.values[w_offset + k + 2]) ? AS_NUMBER(w->items.values[w_offset + k + 2]) : 0.0;
                sum2 += x2 * w2;

                double x3 = IS_NUMBER(x_batch->items.values[b_offset + k + 3]) ? AS_NUMBER(x_batch->items.values[b_offset + k + 3]) : 0.0;
                double w3 = IS_NUMBER(w->items.values[w_offset + k + 3]) ? AS_NUMBER(w->items.values[w_offset + k + 3]) : 0.0;
                sum3 += x3 * w3;
            }
            double total = sum0 + sum1 + sum2 + sum3;
            for (; k < in_feat; k++) {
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
    if (argCount < 1 || !IS_LIST(args[0])) return NONE_VAL;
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

    double maxVal = -1e30;
    for (int i = 0; i < logits->items.count; i++) {
        double v = IS_NUMBER(logits->items.values[i]) ? AS_NUMBER(logits->items.values[i]) : 0.0;
        if (v > maxVal) maxVal = v;
    }
    double sumExp = 0.0;
    for (int i = 0; i < logits->items.count; i++) {
        double v = IS_NUMBER(logits->items.values[i]) ? AS_NUMBER(logits->items.values[i]) : 0.0;
        sumExp += exp(v - maxVal);
    }
    double targetVal = IS_NUMBER(logits->items.values[target]) ? AS_NUMBER(logits->items.values[target]) : 0.0;
    double logProb = (targetVal - maxVal) - log(sumExp);
    return FLOAT_VAL(-logProb);
}

static Value simdCrossEntropyGradNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_LIST(args[0]) || !IS_INT(args[1])) return NONE_VAL;
    ObjList* logits = AS_LIST(args[0]);
    int target = (int)AS_INT(args[1]);
    int count = logits->items.count;
    if (count == 0 || target < 0 || target >= count) return NONE_VAL;

    double maxVal = -1e30;
    for (int i = 0; i < count; i++) {
        double v = IS_NUMBER(logits->items.values[i]) ? AS_NUMBER(logits->items.values[i]) : 0.0;
        if (v > maxVal) maxVal = v;
    }
    double sumExp = 0.0;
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

        int k = 0;
        for (; k + 4 <= n; k += 4) {
            double v0 = IS_NUMBER(vt->items.values[k+0]) ? AS_NUMBER(vt->items.values[k+0]) : 0.0;
            double v1 = IS_NUMBER(vt->items.values[k+1]) ? AS_NUMBER(vt->items.values[k+1]) : 0.0;
            double v2 = IS_NUMBER(vt->items.values[k+2]) ? AS_NUMBER(vt->items.values[k+2]) : 0.0;
            double v3 = IS_NUMBER(vt->items.values[k+3]) ? AS_NUMBER(vt->items.values[k+3]) : 0.0;
            acc[k+0] += w * v0;
            acc[k+1] += w * v1;
            acc[k+2] += w * v2;
            acc[k+3] += w * v3;
        }
        for (; k < n; k++) {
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

    int half = dim / 2;
    for (int i = 0; i < half; i++) {
        double freq = 1.0 / pow(theta, (2.0 * (double)i) / (double)dim);
        double angle = (double)pos * freq;
        double cos_a = cos(angle);
        double sin_a = sin(angle);

        double x0 = IS_NUMBER(x->items.values[2 * i + 0]) ? AS_NUMBER(x->items.values[2 * i + 0]) : 0.0;
        double x1 = IS_NUMBER(x->items.values[2 * i + 1]) ? AS_NUMBER(x->items.values[2 * i + 1]) : 0.0;

        out->items.values[2 * i + 0] = FLOAT_VAL(x0 * cos_a - x1 * sin_a);
        out->items.values[2 * i + 1] = FLOAT_VAL(x0 * sin_a + x1 * cos_a);
    }

    pop();
    return OBJ_VAL(out);
}

static Value simdFlashAttentionNative(int argCount, Value* args) {
    if (argCount < 4 || !IS_LIST(args[0]) || !IS_LIST(args[1]) || !IS_LIST(args[2]) || !IS_INT(args[3])) {
        return OBJ_VAL(newList());
    }
    ObjList* q = AS_LIST(args[0]);
    ObjList* k_list = AS_LIST(args[1]);
    ObjList* v_list = AS_LIST(args[2]);
    int dim = (int)AS_INT(args[3]);
    double scale = (argCount >= 5 && IS_NUMBER(args[4])) ? AS_NUMBER(args[4]) : (1.0 / sqrt((double)dim));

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

        double sum0 = 0.0, sum1 = 0.0, sum2 = 0.0, sum3 = 0.0;
        int k = 0;
        for (; k + 4 <= n; k += 4) {
            double q0 = IS_NUMBER(q->items.values[k+0]) ? AS_NUMBER(q->items.values[k+0]) : 0.0;
            double k0 = IS_NUMBER(kt->items.values[k+0]) ? AS_NUMBER(kt->items.values[k+0]) : 0.0;
            sum0 += q0 * k0;

            double q1 = IS_NUMBER(q->items.values[k+1]) ? AS_NUMBER(q->items.values[k+1]) : 0.0;
            double k1 = IS_NUMBER(kt->items.values[k+1]) ? AS_NUMBER(kt->items.values[k+1]) : 0.0;
            sum1 += q1 * k1;

            double q2 = IS_NUMBER(q->items.values[k+2]) ? AS_NUMBER(q->items.values[k+2]) : 0.0;
            double k2 = IS_NUMBER(kt->items.values[k+2]) ? AS_NUMBER(kt->items.values[k+2]) : 0.0;
            sum2 += q2 * k2;

            double q3 = IS_NUMBER(q->items.values[k+3]) ? AS_NUMBER(q->items.values[k+3]) : 0.0;
            double k3 = IS_NUMBER(kt->items.values[k+3]) ? AS_NUMBER(kt->items.values[k+3]) : 0.0;
            sum3 += q3 * k3;
        }
        double dot_val = sum0 + sum1 + sum2 + sum3;
        for (; k < n; k++) {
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

void registerBuiltinStdlibSimd(ObjModule* simdMod) {
    defineNativeInTable(&simdMod->globals, "add", simdAddNative, 2);
    defineNativeInTable(&simdMod->globals, "mul", simdMulNative, 2);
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
    defineNativeInTable(&simdMod->globals, "matmul_2d", simdMatmul2dNative, 2);
    defineNativeInTable(&simdMod->globals, "linear", simdLinearNative, 4);
    defineNativeInTable(&simdMod->globals, "batch_linear", simdBatchLinearNative, 5);
    defineNativeInTable(&simdMod->globals, "attention_context", simdAttentionContextNative, 3);
    defineNativeInTable(&simdMod->globals, "rope", simdRoPENative, -1);
    defineNativeInTable(&simdMod->globals, "flash_attention", simdFlashAttentionNative, -1);
    defineNativeInTable(&simdMod->globals, "cross_entropy", simdCrossEntropyNative, 2);
    defineNativeInTable(&simdMod->globals, "cross_entropy_grad", simdCrossEntropyGradNative, 2);
}
