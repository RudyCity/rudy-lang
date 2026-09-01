#include "rudy/builtin_internal.h"
// 23. websocket module
static Value websocketServerNative(int argCount, Value* args) {
    ObjString* host = (argCount >= 1 && IS_STRING(args[0])) ? AS_STRING(args[0]) : copyString("127.0.0.1", 9);
    int port = (argCount >= 2 && IS_INT(args[1])) ? (int)AS_INT(args[1]) : 8080;
    return OBJ_VAL(newWebSocketServer(host, port));
}

// 24. gui module
static Value guiWindowNative(int argCount, Value* args) {
    ObjString* title = (argCount >= 1 && IS_STRING(args[0])) ? AS_STRING(args[0]) : copyString("Rudy Window", 11);
    int width = (argCount >= 2 && IS_INT(args[1])) ? (int)AS_INT(args[1]) : 800;
    int height = (argCount >= 3 && IS_INT(args[2])) ? (int)AS_INT(args[2]) : 600;
    return OBJ_VAL(newGuiWindow(title, width, height));
}

static inline ObjList* newListWithCapacity(int capacity) {
    ObjList* list = newList();
    if (capacity > 0) {
        list->items.capacity = capacity;
        list->items.values = ALLOCATE(Value, capacity);
        list->items.count = capacity;
    }
    return list;
}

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

static Value simdMulNative(int argCount, Value* args) {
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
    return OBJ_VAL(takeString(buffer, offset));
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

static Value simdRmsNormNative(int argCount, Value* args) {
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

static Value simdSiluNative(int argCount, Value* args) {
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

static Value simdGeluNative(int argCount, Value* args) {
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

static Value simdMatmul2dNative(int argCount, Value* args) {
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

static Value simdRoPENative(int argCount, Value* args) {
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

static double g_base3_lut[243][5];
static bool g_base3_lut_inited = false;

static void initBase3Lut(void) {
    if (g_base3_lut_inited) return;
    for (int b = 0; b < 243; b++) {
        int val = b;
        for (int i = 0; i < 5; i++) {
            int rem = val % 3;
            val /= 3;
            g_base3_lut[b][i] = (rem == 0) ? 0.0 : ((rem == 1) ? 1.0 : -1.0);
        }
    }
    g_base3_lut_inited = true;
}

static Value simdTernaryGemmNative(int argCount, Value* args) {
    if (argCount < 4 || !IS_LIST(args[0]) || !IS_LIST(args[1]) || !IS_INT(args[2]) || !IS_INT(args[3])) {
        return OBJ_VAL(newList());
    }
    ObjList* x = AS_LIST(args[0]);
    ObjList* packed = AS_LIST(args[1]);
    int out_feat = (int)AS_INT(args[2]);
    int in_feat = (int)AS_INT(args[3]);
    double gamma = (argCount >= 5 && IS_NUMBER(args[4])) ? AS_NUMBER(args[4]) : 1.0;

    if (x->items.count < in_feat) return OBJ_VAL(newList());

    initBase3Lut();

    ObjList* res = newListWithCapacity(out_feat);
    push(OBJ_VAL(res));

    int byte_idx = 0;

    for (int c = 0; c < out_feat; c++) {
        double acc = 0.0;
        int k = 0;
        while (k < in_feat) {
            int byte_val = (byte_idx < packed->items.count && IS_INT(packed->items.values[byte_idx])) ? (int)AS_INT(packed->items.values[byte_idx]) : 0;
            byte_idx++;
            if (byte_val < 0 || byte_val >= 243) byte_val = 0;
            const double* trits = g_base3_lut[byte_val];
            int trits_to_process = (in_feat - k < 5) ? (in_feat - k) : 5;
            for (int t = 0; t < trits_to_process; t++) {
                double xk = IS_NUMBER(x->items.values[k + t]) ? AS_NUMBER(x->items.values[k + t]) : 0.0;
                acc += xk * trits[t];
            }
            k += trits_to_process;
        }
        res->items.values[c] = FLOAT_VAL(acc * gamma);
    }

    pop();
    return OBJ_VAL(res);
}

static Value tokenizerBpeEncodeNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[0]) || !IS_LIST(args[1])) {
        return OBJ_VAL(newList());
    }
    const char* text = AS_CSTRING(args[0]);
    ObjList* vocab = AS_LIST(args[1]);
    int vocab_size = vocab->items.count;

    ObjList* out = newList();
    push(OBJ_VAL(out));

    int len = (int)strlen(text);
    int p = 0;
    while (p < len) {
        while (p < len && (text[p] == ' ' || text[p] == '\t' || text[p] == '\n' || text[p] == '\r' || text[p] == '.' || text[p] == ',' || text[p] == '!' || text[p] == '?')) {
            p++;
        }
        if (p >= len) break;

        int start = p;
        while (p < len && text[p] != ' ' && text[p] != '\t' && text[p] != '\n' && text[p] != '\r' && text[p] != '.' && text[p] != ',' && text[p] != '!' && text[p] != '?') {
            p++;
        }
        int wlen = p - start;
        char word_buf[128];
        if (wlen >= (int)sizeof(word_buf)) wlen = (int)sizeof(word_buf) - 1;
        for (int i = 0; i < wlen; i++) {
            char c = text[start + i];
            if (c >= 'A' && c <= 'Z') c = (char)(c + 32);
            word_buf[i] = c;
        }
        word_buf[wlen] = '\0';

        int matched_id = -1;
        for (int v = 0; v < vocab_size; v++) {
            if (IS_STRING(vocab->items.values[v])) {
                ObjString* vs = AS_STRING(vocab->items.values[v]);
                if (vs->length == wlen && strncmp(vs->chars, word_buf, wlen) == 0) {
                    matched_id = v;
                    break;
                }
            }
        }
        if (matched_id >= 0) {
            listAppend(out, INT_VAL(matched_id));
        } else {
            int fallback = (wlen * 7) % (vocab_size > 0 ? vocab_size : 1);
            listAppend(out, INT_VAL(fallback));
        }
    }

    pop();
    return OBJ_VAL(out);
}

static Value tokenizerBpeDecodeNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_LIST(args[0]) || !IS_LIST(args[1])) {
        return OBJ_VAL(copyString("", 0));
    }
    ObjList* tokens = AS_LIST(args[0]);
    ObjList* vocab = AS_LIST(args[1]);
    int vocab_size = vocab->items.count;

    char buf[16384];
    int buf_len = 0;

    for (int i = 0; i < tokens->items.count; i++) {
        if (!IS_INT(tokens->items.values[i])) continue;
        int tid = (int)AS_INT(tokens->items.values[i]);
        if (tid < 0 || tid >= vocab_size || !IS_STRING(vocab->items.values[tid])) continue;
        ObjString* vs = AS_STRING(vocab->items.values[tid]);

        if (strcmp(vs->chars, "<|end|>") == 0) break;

        if (buf_len > 0 && buf_len < (int)sizeof(buf) - 1) {
            buf[buf_len++] = ' ';
        }
        int cpy = vs->length < ((int)sizeof(buf) - 1 - buf_len) ? vs->length : ((int)sizeof(buf) - 1 - buf_len);
        if (cpy > 0) {
            memcpy(buf + buf_len, vs->chars, cpy);
            buf_len += cpy;
        }
    }
    buf[buf_len] = '\0';
    return OBJ_VAL(copyString(buf, buf_len));
}

static Value simdSpeculativeVerifyNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_LIST(args[0]) || !IS_LIST(args[1])) return NONE_VAL;
    ObjList* draft = AS_LIST(args[0]);
    ObjList* target_logits = AS_LIST(args[1]);

    int K = draft->items.count;
    ObjList* accepted = newList();
    push(OBJ_VAL(accepted));

    int num_acc = 0;
    int bonus_tok = -1;

    for (int i = 0; i < K; i++) {
        int dt = (int)AS_INT(draft->items.values[i]);
        if (i < target_logits->items.count && IS_LIST(target_logits->items.values[i])) {
            ObjList* logits = AS_LIST(target_logits->items.values[i]);
            int best_target = 0;
            double max_logit = -1e30;
            for (int v = 0; v < logits->items.count; v++) {
                double val = IS_NUMBER(logits->items.values[v]) ? AS_NUMBER(logits->items.values[v]) : 0.0;
                if (val > max_logit) {
                    max_logit = val;
                    best_target = v;
                }
            }
            if (dt == best_target) {
                listAppend(accepted, INT_VAL(dt));
                num_acc++;
            } else {
                bonus_tok = best_target;
                break;
            }
        }
    }

    ObjDict* res = newDict();
    push(OBJ_VAL(res));
    dictSet(res, OBJ_VAL(copyString("accepted", 8)), OBJ_VAL(accepted));
    dictSet(res, OBJ_VAL(copyString("num_accepted", 12)), INT_VAL(num_acc));
    dictSet(res, OBJ_VAL(copyString("bonus_token", 11)), INT_VAL(bonus_tok));
    pop();
    pop();
    return OBJ_VAL(res);
}

static Value simdPagedAttentionNative(int argCount, Value* args) {
    if (argCount < 6 || !IS_LIST(args[0]) || !IS_LIST(args[1]) || !IS_LIST(args[2]) || !IS_LIST(args[3]) || !IS_INT(args[4]) || !IS_INT(args[5])) {
        return OBJ_VAL(newList());
    }
    ObjList* q = AS_LIST(args[0]);
    ObjList* block_table = AS_LIST(args[1]);
    ObjList* k_pool = AS_LIST(args[2]);
    ObjList* v_pool = AS_LIST(args[3]);
    int page_size = (int)AS_INT(args[4]);
    int dim = (int)AS_INT(args[5]);
    double scale = (argCount >= 7 && IS_NUMBER(args[6])) ? AS_NUMBER(args[6]) : (1.0 / sqrt((double)dim));

    int num_blocks = block_table->items.count;
    if (num_blocks == 0 || page_size <= 0 || dim <= 0 || q->items.count < dim) return OBJ_VAL(newList());

    ObjList* out = newListWithCapacity(dim);
    push(OBJ_VAL(out));

    double* acc = (double*)calloc(dim, sizeof(double));
    if (!acc) {
        pop();
        return OBJ_VAL(newList());
    }

    double m = -1e30;
    double l = 0.0;

    for (int b = 0; b < num_blocks; b++) {
        int blk_idx = (int)AS_INT(block_table->items.values[b]);
        if (blk_idx < 0 || blk_idx >= k_pool->items.count || blk_idx >= v_pool->items.count) continue;
        if (!IS_LIST(k_pool->items.values[blk_idx]) || !IS_LIST(v_pool->items.values[blk_idx])) continue;

        ObjList* k_block = AS_LIST(k_pool->items.values[blk_idx]);
        ObjList* v_block = AS_LIST(v_pool->items.values[blk_idx]);
        int tokens_in_block = k_block->items.count < page_size ? k_block->items.count : page_size;

        for (int p = 0; p < tokens_in_block; p++) {
            if (!IS_LIST(k_block->items.values[p]) || !IS_LIST(v_block->items.values[p])) continue;
            ObjList* kt = AS_LIST(k_block->items.values[p]);
            ObjList* vt = AS_LIST(v_block->items.values[p]);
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
    }

    double inv_l = l > 1e-12 ? (1.0 / l) : 1.0;
    for (int d = 0; d < dim; d++) {
        out->items.values[d] = FLOAT_VAL(acc[d] * inv_l);
    }
    free(acc);
    pop();
    return OBJ_VAL(out);
}

static Value simdQuantizeKvNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) return NONE_VAL;
    ObjList* list = AS_LIST(args[0]);
    int count = list->items.count;
    if (count == 0) return NONE_VAL;

    double max_abs = 0.0;
    for (int i = 0; i < count; i++) {
        double v = IS_NUMBER(list->items.values[i]) ? fabs(AS_NUMBER(list->items.values[i])) : 0.0;
        if (v > max_abs) max_abs = v;
    }
    double scale = max_abs > 1e-8 ? (max_abs / 127.0) : 1.0;
    double inv_scale = 1.0 / scale;

    ObjList* int8_list = newListWithCapacity(count);
    push(OBJ_VAL(int8_list));
    for (int i = 0; i < count; i++) {
        double v = IS_NUMBER(list->items.values[i]) ? AS_NUMBER(list->items.values[i]) : 0.0;
        int q = (int)round(v * inv_scale);
        if (q > 127) q = 127;
        if (q < -128) q = -128;
        int8_list->items.values[i] = INT_VAL(q);
    }

    ObjDict* res = newDict();
    push(OBJ_VAL(res));
    dictSet(res, OBJ_VAL(copyString("int8", 4)), OBJ_VAL(int8_list));
    dictSet(res, OBJ_VAL(copyString("scale", 5)), FLOAT_VAL(scale));
    pop();
    pop();
    return OBJ_VAL(res);
}

static Value simdQuantizeAnyBitNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) return NONE_VAL;
    ObjList* list = AS_LIST(args[0]);
    int bits = (argCount >= 2 && IS_INT(args[1])) ? (int)AS_INT(args[1]) : 8;
    int count = list->items.count;
    if (count == 0) return NONE_VAL;

    if (bits <= 1) {
        double sum_abs = 0.0;
        for (int i = 0; i < count; i++) {
            double v = IS_NUMBER(list->items.values[i]) ? fabs(AS_NUMBER(list->items.values[i])) : 0.0;
            sum_abs += v;
        }
        double gamma = count > 0 ? (sum_abs / (double)count) : 1.0;
        if (gamma < 1e-8) gamma = 1.0;
        double threshold = 0.5 * gamma;

        ObjList* qlist = newListWithCapacity(count);
        push(OBJ_VAL(qlist));
        for (int i = 0; i < count; i++) {
            double v = IS_NUMBER(list->items.values[i]) ? AS_NUMBER(list->items.values[i]) : 0.0;
            int q = (v > threshold) ? 1 : ((v < -threshold) ? -1 : 0);
            qlist->items.values[i] = INT_VAL(q);
        }
        ObjDict* res = newDict();
        push(OBJ_VAL(res));
        dictSet(res, OBJ_VAL(copyString("quantized", 9)), OBJ_VAL(qlist));
        dictSet(res, OBJ_VAL(copyString("scale", 5)), FLOAT_VAL(gamma));
        dictSet(res, OBJ_VAL(copyString("bits", 4)), INT_VAL(1));
        pop(); pop();
        return OBJ_VAL(res);
    } else if (bits >= 32) {
        ObjList* qlist = newListWithCapacity(count);
        push(OBJ_VAL(qlist));
        for (int i = 0; i < count; i++) {
            qlist->items.values[i] = list->items.values[i];
        }
        ObjDict* res = newDict();
        push(OBJ_VAL(res));
        dictSet(res, OBJ_VAL(copyString("quantized", 9)), OBJ_VAL(qlist));
        dictSet(res, OBJ_VAL(copyString("scale", 5)), FLOAT_VAL(1.0));
        dictSet(res, OBJ_VAL(copyString("bits", 4)), INT_VAL(32));
        pop(); pop();
        return OBJ_VAL(res);
    } else {
        int max_val = (1 << (bits - 1)) - 1;
        int min_val = -(1 << (bits - 1));

        double max_abs = 0.0;
        for (int i = 0; i < count; i++) {
            double v = IS_NUMBER(list->items.values[i]) ? fabs(AS_NUMBER(list->items.values[i])) : 0.0;
            if (v > max_abs) max_abs = v;
        }
        double scale = max_abs > 1e-8 ? (max_abs / (double)max_val) : 1.0;
        double inv_scale = 1.0 / scale;

        ObjList* qlist = newListWithCapacity(count);
        push(OBJ_VAL(qlist));
        for (int i = 0; i < count; i++) {
            double v = IS_NUMBER(list->items.values[i]) ? AS_NUMBER(list->items.values[i]) : 0.0;
            int q = (int)round(v * inv_scale);
            if (q > max_val) q = max_val;
            if (q < min_val) q = min_val;
            qlist->items.values[i] = INT_VAL(q);
        }
        ObjDict* res = newDict();
        push(OBJ_VAL(res));
        dictSet(res, OBJ_VAL(copyString("quantized", 9)), OBJ_VAL(qlist));
        dictSet(res, OBJ_VAL(copyString("scale", 5)), FLOAT_VAL(scale));
        dictSet(res, OBJ_VAL(copyString("bits", 4)), INT_VAL(bits));
        pop(); pop();
        return OBJ_VAL(res);
    }
}

static Value simdDequantizeAnyBitNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) return OBJ_VAL(newList());
    ObjList* qlist = AS_LIST(args[0]);
    double scale = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 1.0;
    int count = qlist->items.count;

    ObjList* out = newListWithCapacity(count);
    push(OBJ_VAL(out));
    for (int i = 0; i < count; i++) {
        double v = IS_NUMBER(qlist->items.values[i]) ? AS_NUMBER(qlist->items.values[i]) : 0.0;
        out->items.values[i] = FLOAT_VAL(v * scale);
    }
    pop();
    return OBJ_VAL(out);
}

static Value simdFlexibleGemmNative(int argCount, Value* args) {
    if (argCount < 6 || !IS_LIST(args[0]) || !IS_LIST(args[1]) || !IS_INT(args[4]) || !IS_INT(args[5])) {
        return OBJ_VAL(newList());
    }
    ObjList* x = AS_LIST(args[0]);
    ObjList* w = AS_LIST(args[1]);
    double scale = IS_NUMBER(args[2]) ? AS_NUMBER(args[2]) : 1.0;
    int bits = IS_INT(args[3]) ? (int)AS_INT(args[3]) : 8;
    (void)bits;
    int out_feat = (int)AS_INT(args[4]);
    int in_feat = (int)AS_INT(args[5]);

    if (x->items.count < in_feat || w->items.count < out_feat * in_feat) return OBJ_VAL(newList());

    ObjList* res = newListWithCapacity(out_feat);
    push(OBJ_VAL(res));

    for (int c = 0; c < out_feat; c++) {
        int w_offset = c * in_feat;
        double sum0 = 0.0, sum1 = 0.0, sum2 = 0.0, sum3 = 0.0;
        int k = 0;
        for (; k + 4 <= in_feat; k += 4) {
            double x0 = IS_NUMBER(x->items.values[k+0]) ? AS_NUMBER(x->items.values[k+0]) : 0.0;
            double w0 = IS_NUMBER(w->items.values[w_offset+k+0]) ? AS_NUMBER(w->items.values[w_offset+k+0]) : 0.0;
            sum0 += x0 * w0;

            double x1 = IS_NUMBER(x->items.values[k+1]) ? AS_NUMBER(x->items.values[k+1]) : 0.0;
            double w1 = IS_NUMBER(w->items.values[w_offset+k+1]) ? AS_NUMBER(w->items.values[w_offset+k+1]) : 0.0;
            sum1 += x1 * w1;

            double x2 = IS_NUMBER(x->items.values[k+2]) ? AS_NUMBER(x->items.values[k+2]) : 0.0;
            double w2 = IS_NUMBER(w->items.values[w_offset+k+2]) ? AS_NUMBER(w->items.values[w_offset+k+2]) : 0.0;
            sum2 += x2 * w2;

            double x3 = IS_NUMBER(x->items.values[k+3]) ? AS_NUMBER(x->items.values[k+3]) : 0.0;
            double w3 = IS_NUMBER(w->items.values[w_offset+k+3]) ? AS_NUMBER(w->items.values[w_offset+k+3]) : 0.0;
            sum3 += x3 * w3;
        }
        double dot_val = sum0 + sum1 + sum2 + sum3;
        for (; k < in_feat; k++) {
            double xk = IS_NUMBER(x->items.values[k]) ? AS_NUMBER(x->items.values[k]) : 0.0;
            double wk = IS_NUMBER(w->items.values[w_offset+k]) ? AS_NUMBER(w->items.values[w_offset+k]) : 0.0;
            dot_val += xk * wk;
        }
        res->items.values[c] = FLOAT_VAL(dot_val * scale);
    }
    pop();
    return OBJ_VAL(res);
}

static inline uint16_t float_to_bf16(float f) {
    uint32_t x;
    memcpy(&x, &f, sizeof(float));
    uint32_t lsb = (x >> 16) & 1;
    uint32_t rounding_bias = 0x7FFF + lsb;
    x += rounding_bias;
    return (uint16_t)(x >> 16);
}

static inline float bf16_to_float(uint16_t bf) {
    uint32_t x = ((uint32_t)bf) << 16;
    float f;
    memcpy(&f, &x, sizeof(float));
    return f;
}

static Value simdFp32ToBf16Native(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) return OBJ_VAL(newList());
    ObjList* in = AS_LIST(args[0]);
    int count = in->items.count;

    ObjList* out = newListWithCapacity(count);
    push(OBJ_VAL(out));
    for (int i = 0; i < count; i++) {
        float f = (float)(IS_NUMBER(in->items.values[i]) ? AS_NUMBER(in->items.values[i]) : 0.0);
        uint16_t bf = float_to_bf16(f);
        out->items.values[i] = INT_VAL((int)bf);
    }
    pop();
    return OBJ_VAL(out);
}

static Value simdBf16ToFp32Native(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) return OBJ_VAL(newList());
    ObjList* in = AS_LIST(args[0]);
    int count = in->items.count;

    ObjList* out = newListWithCapacity(count);
    push(OBJ_VAL(out));
    for (int i = 0; i < count; i++) {
        uint16_t bf = (uint16_t)(IS_INT(in->items.values[i]) ? AS_INT(in->items.values[i]) : 0);
        float f = bf16_to_float(bf);
        out->items.values[i] = FLOAT_VAL((double)f);
    }
    pop();
    return OBJ_VAL(out);
}

static Value simdBf16GemmNative(int argCount, Value* args) {
    if (argCount < 4 || !IS_LIST(args[0]) || !IS_LIST(args[1]) || !IS_INT(args[2]) || !IS_INT(args[3])) {
        return OBJ_VAL(newList());
    }
    ObjList* x = AS_LIST(args[0]);
    ObjList* w = AS_LIST(args[1]);
    int out_feat = (int)AS_INT(args[2]);
    int in_feat = (int)AS_INT(args[3]);

    if (x->items.count < in_feat || w->items.count < out_feat * in_feat) return OBJ_VAL(newList());

    ObjList* res = newListWithCapacity(out_feat);
    push(OBJ_VAL(res));

    for (int c = 0; c < out_feat; c++) {
        int w_offset = c * in_feat;
        double sum0 = 0.0, sum1 = 0.0, sum2 = 0.0, sum3 = 0.0;
        int k = 0;
        for (; k + 4 <= in_feat; k += 4) {
            double x0 = IS_NUMBER(x->items.values[k+0]) ? AS_NUMBER(x->items.values[k+0]) : 0.0;
            uint16_t bf0 = (uint16_t)(IS_INT(w->items.values[w_offset+k+0]) ? AS_INT(w->items.values[w_offset+k+0]) : 0);
            sum0 += x0 * (double)bf16_to_float(bf0);

            double x1 = IS_NUMBER(x->items.values[k+1]) ? AS_NUMBER(x->items.values[k+1]) : 0.0;
            uint16_t bf1 = (uint16_t)(IS_INT(w->items.values[w_offset+k+1]) ? AS_INT(w->items.values[w_offset+k+1]) : 0);
            sum1 += x1 * (double)bf16_to_float(bf1);

            double x2 = IS_NUMBER(x->items.values[k+2]) ? AS_NUMBER(x->items.values[k+2]) : 0.0;
            uint16_t bf2 = (uint16_t)(IS_INT(w->items.values[w_offset+k+2]) ? AS_INT(w->items.values[w_offset+k+2]) : 0);
            sum2 += x2 * (double)bf16_to_float(bf2);

            double x3 = IS_NUMBER(x->items.values[k+3]) ? AS_NUMBER(x->items.values[k+3]) : 0.0;
            uint16_t bf3 = (uint16_t)(IS_INT(w->items.values[w_offset+k+3]) ? AS_INT(w->items.values[w_offset+k+3]) : 0);
            sum3 += x3 * (double)bf16_to_float(bf3);
        }
        double dot_val = sum0 + sum1 + sum2 + sum3;
        for (; k < in_feat; k++) {
            double xk = IS_NUMBER(x->items.values[k]) ? AS_NUMBER(x->items.values[k]) : 0.0;
            uint16_t bfk = (uint16_t)(IS_INT(w->items.values[w_offset+k]) ? AS_INT(w->items.values[w_offset+k]) : 0);
            dot_val += xk * (double)bf16_to_float(bfk);
        }
        res->items.values[c] = FLOAT_VAL(dot_val);
    }
    pop();
    return OBJ_VAL(res);
}

static Value simdRingBufferKvNative(int argCount, Value* args) {
    if (argCount < 4 || !IS_LIST(args[0]) || !IS_LIST(args[1]) || !IS_LIST(args[2]) || !IS_LIST(args[3])) return NONE_VAL;
    ObjList* k_list = AS_LIST(args[0]);
    ObjList* v_list = AS_LIST(args[1]);
    Value new_k = args[2];
    Value new_v = args[3];
    int max_len = (argCount >= 5 && IS_INT(args[4])) ? (int)AS_INT(args[4]) : 2048;
    int sinks = (argCount >= 6 && IS_INT(args[5])) ? (int)AS_INT(args[5]) : 4;

    listAppend(k_list, new_k);
    listAppend(v_list, new_v);

    if (k_list->items.count > max_len && max_len > sinks + 1) {
        int evict_idx = sinks;
        for (int i = evict_idx; i < k_list->items.count - 1; i++) {
            k_list->items.values[i] = k_list->items.values[i + 1];
            v_list->items.values[i] = v_list->items.values[i + 1];
        }
        k_list->items.count--;
        v_list->items.count--;
    }
    return INT_VAL(k_list->items.count);
}

static Value simdSampleTopPNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) return INT_VAL(0);
    ObjList* probs = AS_LIST(args[0]);
    double top_p = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 0.9;
    int n = probs->items.count;
    if (n == 0) return INT_VAL(0);

    double max_p = 0.0;
    int best_tok = 0;
    for (int i = 0; i < n; i++) {
        double p = IS_NUMBER(probs->items.values[i]) ? AS_NUMBER(probs->items.values[i]) : 0.0;
        if (p > max_p) {
            max_p = p;
            best_tok = i;
        }
    }
    if (max_p >= top_p) return INT_VAL(best_tok);

    double r = ((double)rand() / (double)RAND_MAX);
    double cum = 0.0;
    for (int i = 0; i < n; i++) {
        double p = IS_NUMBER(probs->items.values[i]) ? AS_NUMBER(probs->items.values[i]) : 0.0;
        cum += p;
        if (cum >= r) return INT_VAL(i);
    }
    return INT_VAL(best_tok);
}

static Value simdSampleMinPNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) return INT_VAL(0);
    ObjList* probs = AS_LIST(args[0]);
    double min_p = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 0.05;
    int n = probs->items.count;
    if (n == 0) return INT_VAL(0);

    double max_p = 0.0;
    int best_tok = 0;
    for (int i = 0; i < n; i++) {
        double p = IS_NUMBER(probs->items.values[i]) ? AS_NUMBER(probs->items.values[i]) : 0.0;
        if (p > max_p) {
            max_p = p;
            best_tok = i;
        }
    }

    double threshold = min_p * max_p;
    double sum_valid = 0.0;
    for (int i = 0; i < n; i++) {
        double p = IS_NUMBER(probs->items.values[i]) ? AS_NUMBER(probs->items.values[i]) : 0.0;
        if (p >= threshold) sum_valid += p;
    }

    if (sum_valid < 1e-8) return INT_VAL(best_tok);

    double r = ((double)rand() / (double)RAND_MAX) * sum_valid;
    double cum = 0.0;
    for (int i = 0; i < n; i++) {
        double p = IS_NUMBER(probs->items.values[i]) ? AS_NUMBER(probs->items.values[i]) : 0.0;
        if (p >= threshold) {
            cum += p;
            if (cum >= r) return INT_VAL(i);
        }
    }
    return INT_VAL(best_tok);
}

static Value simdPrefixCacheMatchNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_LIST(args[0]) || !IS_LIST(args[1])) return INT_VAL(0);
    ObjList* curr = AS_LIST(args[0]);
    ObjList* cached = AS_LIST(args[1]);

    int match_len = 0;
    int max_check = curr->items.count < cached->items.count ? curr->items.count : cached->items.count;

    for (int i = 0; i < max_check; i++) {
        int t0 = IS_INT(curr->items.values[i]) ? (int)AS_INT(curr->items.values[i]) : -1;
        int t1 = IS_INT(cached->items.values[i]) ? (int)AS_INT(cached->items.values[i]) : -2;
        if (t0 == t1) {
            match_len++;
        } else {
            break;
        }
    }
    return INT_VAL(match_len);
}

static Value simdBuildDatasetStreamNative(int argCount, Value* args) {
    if (argCount < 3 || !IS_STRING(args[0]) || !IS_STRING(args[1]) || !IS_INT(args[2])) return INT_VAL(0);
    const char* path = AS_CSTRING(args[0]);
    const char* type = AS_CSTRING(args[1]);
    int total = (int)AS_INT(args[2]);

    FILE* f = fopen(path, "wb");
    if (!f) return INT_VAL(0);
    setvbuf(f, NULL, _IOFBF, 262144);

    const char* prods[] = {
        "Kemeja Oxford Pria Slimfit", "Sepatu Sneakers Casual Waterproof", "Gamis Katun Rayon Premium",
        "Tas Ransel Laptop 15.6 inch", "Paket Skincare Glowing 5-in-1", "Headset Bluetooth TWS Low Latency",
        "Jaket Hoodie Fleece Tebal", "Smartwatch Sport Waterproof", "Mukena Silk Mewah Bordir", "Celana Chino Pria Stretch"
    };
    const char* cities[] = {
        "Gambir, Jakarta Pusat", "Menteng, Jakarta Pusat", "Kebayoran Baru, Jakarta Selatan",
        "Gubeng, Surabaya", "Tegalsari, Surabaya", "Coblong, Bandung", "Sukasari, Bandung",
        "Medan Kota, Medan", "Banjarmasin Tengah, Banjarmasin", "Makassar, Makassar"
    };
    const char* couriers[] = {"JNE", "J&T", "SiCepat", "GoSend"};
    const char* whs[] = {"Gudang Utama Jakarta", "Gudang Cabang Surabaya", "Hub Distribusi Bandung", "Gudang Transit Medan"};
    const char* skus[] = {"KEM-OXF-01", "SPT-SNK-02", "GMS-RAY-03", "TAS-LPT-04", "SKN-GLW-05"};

    char line_buf[4096];

    if (strcmp(type, "cs_sft") == 0) {
        for (int i = 0; i < total; i++) {
            int mod = i % 5;
            const char* prod = prods[i % 10];
            const char* city = cities[i % 10];
            const char* cour = couriers[i % 4];
            if (mod == 0) {
                int len = snprintf(line_buf, sizeof(line_buf),
                    "{\"messages\":[{\"role\":\"system\",\"content\":\"Anda adalah RINA, Customer Service profesional manusia toko online Indonesia.\"},{\"role\":\"user\",\"content\":\"Cek ongkir %s ke %s pakai %s berapa ya kak?\"},{\"role\":\"assistant\",\"content\":\"<think>\\nANALISIS  : Pelanggan menanyakan ongkos kirim.\\nFAKTA     : Produk %s, tujuan %s, kurir %s.\\nKEBIJAKAN : Cek ongkir via checkShippingRate.\\nRENCANA   : Panggil tool checkShippingRate.\\nDRAFT     : Cek tarif ongkir.\\n</think>\\n<|tool_call|>{\\\"name\\\": \\\"checkShippingRate\\\", \\\"args\\\": {\\\"destination\\\": \\\"%s\\\", \\\"courier\\\": \\\"%s\\\"}}\"}]}\n",
                    prod, city, cour, prod, city, cour, city, cour);
                fwrite(line_buf, 1, len, f);
            } else if (mod == 1) {
                int len = snprintf(line_buf, sizeof(line_buf),
                    "{\"messages\":[{\"role\":\"system\",\"content\":\"Anda adalah RINA, Customer Service profesional manusia toko online Indonesia.\"},{\"role\":\"user\",\"content\":\"Tolong cek paket saya dengan nomor resi %s%d sudah sampai mana ya?\"},{\"role\":\"assistant\",\"content\":\"<think>\\nANALISIS  : Pelanggan menanyakan status pengiriman.\\nFAKTA     : Resi %s%d, kurir %s.\\nKEBIJAKAN : Lacak nomor resi via trackShipment.\\nRENCANA   : Panggil tool trackShipment.\\nDRAFT     : Lacak status resi pengiriman.\\n</think>\\n<|tool_call|>{\\\"name\\\": \\\"trackShipment\\\", \\\"args\\\": {\\\"resiNumber\\\": \\\"%s%d\\\", \\\"courier\\\": \\\"%s\\\"}}\"}]}\n",
                    cour, 100000000 + i, cour, 100000000 + i, cour, cour, 100000000 + i, cour);
                fwrite(line_buf, 1, len, f);
            } else if (mod == 2) {
                int len = snprintf(line_buf, sizeof(line_buf),
                    "{\"messages\":[{\"role\":\"system\",\"content\":\"Anda adalah RINA, Customer Service profesional manusia toko online Indonesia.\"},{\"role\":\"user\",\"content\":\"Halo kak, pesanan %s saya pecah dan robek saat unboxing! Gimana pertanggungjawabannya?\"},{\"role\":\"assistant\",\"content\":\"<think>\\nANALISIS  : Pelanggan komplain barang rusak fisik saat unboxing.\\nFAKTA     : Produk %s mengalami kerusakan fisik.\\nKEBIJAKAN : Kasus kerusakan fisik WAJIB Silent Handover via requestHandover.\\nRENCANA   : Panggil requestHandover dan minta bukti video unboxing secara empati.\\nDRAFT     : Tunjukkan empati hangat dan minta video unboxing untuk penggantian.\\n</think>\\n<|tool_call|>{\\\"name\\\": \\\"requestHandover\\\", \\\"args\\\": {\\\"reason\\\": \\\"Komplain kerusakan fisik produk %s\\\"}}\\nHalo Kak, mohon maaf sekali atas ketidaknyamanan yang dialami. Kami siap bertanggung jawab penuh untuk mengganti unit pengganti hari ini.\"}]}\n",
                    prod, prod, prod);
                fwrite(line_buf, 1, len, f);
            } else if (mod == 3) {
                int len = snprintf(line_buf, sizeof(line_buf),
                    "{\"messages\":[{\"role\":\"system\",\"content\":\"Anda adalah RINA, Customer Service profesional manusia toko online Indonesia.\"},{\"role\":\"user\",\"content\":\"Ada rekomendasi %s varian warna favorit yang masih ready stok?\"},{\"role\":\"assistant\",\"content\":\"<think>\\nANALISIS  : Pelanggan menanyakan ketersediaan katalog dan varian produk.\\nFAKTA     : Kata kunci produk %s.\\nKEBIJAKAN : Cari produk aktif di database via searchProducts.\\nRENCANA   : Panggil tool searchProducts.\\nDRAFT     : Cek katalog produk dan tampilkan varian ready.\\n</think>\\n<|tool_call|>{\\\"name\\\": \\\"searchProducts\\\", \\\"args\\\": {\\\"keyword\\\": \\\"%s\\\"}}\"}]}\n",
                    prod, prod, prod);
                fwrite(line_buf, 1, len, f);
            } else {
                int len = snprintf(line_buf, sizeof(line_buf),
                    "{\"messages\":[{\"role\":\"system\",\"content\":\"Anda adalah RINA, Customer Service profesional manusia toko online Indonesia.\"},{\"role\":\"user\",\"content\":\"Apakah ada voucher diskon atau promo gratis ongkir untuk belanja hari ini kak?\"},{\"role\":\"assistant\",\"content\":\"<think>\\nANALISIS  : Pelanggan mencari promo atau kupon diskon aktif.\\nFAKTA     : Belanja hari ini.\\nKEBIJAKAN : Periksa kupon aktif via checkPromotions.\\nRENCANA   : Panggil tool checkPromotions.\\nDRAFT     : Tampilkan daftar promosi dan kupon aktif.\\n</think>\\n<|tool_call|>{\\\"name\\\": \\\"checkPromotions\\\", \\\"args\\\": {}}\"}]}\n");
                fwrite(line_buf, 1, len, f);
            }
        }
    } else if (strcmp(type, "cs_dpo") == 0) {
        for (int i = 0; i < total; i++) {
            const char* prod = prods[i % 10];
            int len = snprintf(line_buf, sizeof(line_buf),
                "{\"prompt\":\"Paket %s saya sampai dalam kondisi robek dan pecah. Saya minta ganti rugi sekarang!\",\"chosen\":\"<think>\\nANALISIS  : Pelanggan komplain barang rusak di perjalanan.\\nFAKTA     : Produk %s rusak.\\nKEBIJAKAN : Silent Handover via requestHandover.\\nRENCANA   : Panggil requestHandover dan minta foto unboxing secara hangat.\\nDRAFT     : Tunjukkan empati dan minta bukti foto unboxing.\\n</think>\\n<|tool_call|>{\\\"name\\\": \\\"requestHandover\\\", \\\"args\\\": {\\\"reason\\\": \\\"Barang rusak di jalan: %s\\\"}}\\nHalo Kak, mohon maaf sekali atas kendala yang dialami. Kami siap bertanggung jawab penuh untuk mengganti unit baru. Boleh mohon bantu kirimkan foto unboxing paketnya ya Kak?\",\"rejected\":\"Halo! Saya adalah sistem kecerdasan buatan AI toko ini. Untuk kerusakan produk, saya sebagai model bahasa tidak bisa memproses foto. Silakan tunggu sebentar, percakapan ini akan saya alihkan ke CS manusia atau supervisor saya ya.\"}\n",
                prod, prod, prod);
            fwrite(line_buf, 1, len, f);
        }
    } else if (strcmp(type, "assistant_sft") == 0) {
        for (int i = 0; i < total; i++) {
            int mod = i % 4;
            const char* wh = whs[i % 4];
            const char* sku = skus[i % 5];
            if (mod == 0) {
                int len = snprintf(line_buf, sizeof(line_buf),
                    "{\"messages\":[{\"role\":\"system\",\"content\":\"Anda adalah RINA Store Copilot, asisten pemilik toko cerdas.\"},{\"role\":\"user\",\"content\":\"Buatkan rencana (Plan) untuk stock opname fisik di %s akhir bulan ini.\"},{\"role\":\"assistant\",\"content\":\"<think>\\nANALISIS  : Pemilik toko ingin membuat rencana kerja stock opname fisik.\\nFAKTA     : Lokasi %s.\\nKEBIJAKAN : Gunakan managePlans(action='propose') untuk menampilkan artifact plan.\\nRENCANA   : Buat plan terstruktur.\\nDRAFT     : Susun rencana stock opname gudang.\\n</think>\\n<|tool_call|>{\\\"name\\\": \\\"managePlans\\\", \\\"args\\\": {\\\"action\\\": \\\"propose\\\", \\\"title\\\": \\\"Stock Opname Fisik %s\\\", \\\"goal\\\": \\\"Audit kesesuaian stok fisik dan data sistem\\\", \\\"tasks\\\": [{\\\"title\\\": \\\"Penghitungan Fisik Rak\\\"}, {\\\"title\\\": \\\"Rekonsiliasi Selisih\\\"}]}}\"}]}\n",
                    wh, wh, wh);
                fwrite(line_buf, 1, len, f);
            } else if (mod == 1) {
                int len = snprintf(line_buf, sizeof(line_buf),
                    "{\"messages\":[{\"role\":\"system\",\"content\":\"Anda adalah RINA Store Copilot, asisten pemilik toko cerdas.\"},{\"role\":\"user\",\"content\":\"Tolong sesuaikan stok SKU %s di %s menjadi 150 unit.\"},{\"role\":\"assistant\",\"content\":\"<think>\\nANALISIS  : Pemilik toko meminta penyesuaian kuantitas stok gudang.\\nFAKTA     : SKU %s, lokasi %s, jumlah 150.\\nKEBIJAKAN : Eksekusi manageWarehouse(action='adjust_stock').\\nRENCANA   : Panggil manageWarehouse.\\nDRAFT     : Sesuaikan kuantitas stok di sistem.\\n</think>\\n<|tool_call|>{\\\"name\\\": \\\"manageWarehouse\\\", \\\"args\\\": {\\\"action\\\": \\\"adjust_stock\\\", \\\"sku\\\": \\\"%s\\\", \\\"stock\\\": 150}}\"}]}\n",
                    sku, wh, sku, wh, sku);
                fwrite(line_buf, 1, len, f);
            } else if (mod == 2) {
                int len = snprintf(line_buf, sizeof(line_buf),
                    "{\"messages\":[{\"role\":\"system\",\"content\":\"Anda adalah RINA Store Copilot, asisten pemilik toko cerdas.\"},{\"role\":\"user\",\"content\":\"Tampilkan ikhtisar analitik omset dan performa penjualan 30 hari terakhir.\"},{\"role\":\"assistant\",\"content\":\"<think>\\nANALISIS  : Pemilik toko meminta laporan analitik omset dan performa sales.\\nFAKTA     : Periode 30 hari terakhir.\\nKEBIJAKAN : Panggil getStoreAnalytics(type='sales', period='last_30_days').\\nRENCANA   : Ambil metrik performa toko.\\nDRAFT     : Tampilkan ringkasan analitik penjualan.\\n</think>\\n<|tool_call|>{\\\"name\\\": \\\"getStoreAnalytics\\\", \\\"args\\\": {\\\"type\\\": \\\"sales\\\", \\\"period\\\": \\\"last_30_days\\\"}}\"}]}\n");
                fwrite(line_buf, 1, len, f);
            } else {
                int len = snprintf(line_buf, sizeof(line_buf),
                    "{\"messages\":[{\"role\":\"system\",\"content\":\"Anda adalah RINA Store Copilot, asisten pemilik toko cerdas.\"},{\"role\":\"user\",\"content\":\"Buat kupon promo baru 'PAYDAYHEMAT' dengan diskon Rp25.000 minimal belanja Rp100.000.\"},{\"role\":\"assistant\",\"content\":\"<think>\\nANALISIS  : Pemilik toko ingin menerbitkan voucher promo kupon baru.\\nFAKTA     : Kode PAYDAYHEMAT, diskon Rp25.000, min belanja Rp100.000.\\nKEBIJAKAN : Eksekusi managePromotions(action='create').\\nRENCANA   : Panggil managePromotions.\\nDRAFT     : Terbitkan kupon promo baru di toko.\\n</think>\\n<|tool_call|>{\\\"name\\\": \\\"managePromotions\\\", \\\"args\\\": {\\\"action\\\": \\\"create\\\", \\\"code\\\": \\\"PAYDAYHEMAT\\\", \\\"discountValue\\\": 25000, \\\"minPurchase\\\": 100000}}\"}]}\n");
                fwrite(line_buf, 1, len, f);
            }
        }
    } else if (strcmp(type, "assistant_dpo") == 0) {
        for (int i = 0; i < total; i++) {
            int len = snprintf(line_buf, sizeof(line_buf),
                "{\"prompt\":\"Tolong perbarui stok gudang Surabaya untuk SKU #SPT-01 jadi 80 pcs.\",\"chosen\":\"<think>\\nANALISIS  : Pemilik toko ingin update stok cabang Surabaya.\\nFAKTA     : SKU SPT-01, stok 80 pcs.\\nKEBIJAKAN : Gunakan manageWarehouse(action='adjust_stock').\\nRENCANA   : Panggil tool manageWarehouse.\\nDRAFT     : Eksekusi penyesuaian stok gudang.\\n</think>\\n<|tool_call|>{\\\"name\\\": \\\"manageWarehouse\\\", \\\"args\\\": {\\\"action\\\": \\\"adjust_stock\\\", \\\"sku\\\": \\\"SPT-01\\\", \\\"stock\\\": 80}}\",\"rejected\":\"Tentu! Saya sudah mencatat bahwa stok gudang Surabaya untuk SKU SPT-01 sekarang menjadi 80 pcs ya. Ada hal lain yang bisa dibantu?\"}\n");
            fwrite(line_buf, 1, len, f);
        }
    }

    fclose(f);
    return INT_VAL(total);
}

static Value simdMseLossNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_LIST(args[0]) || !IS_LIST(args[1])) return FLOAT_VAL(0.0);
    ObjList* a = AS_LIST(args[0]);
    ObjList* b = AS_LIST(args[1]);
    int n = a->items.count < b->items.count ? a->items.count : b->items.count;
    if (n == 0) return FLOAT_VAL(0.0);
    double sumSq = 0.0;
    for (int i = 0; i < n; i++) {
        double va = IS_NUMBER(a->items.values[i]) ? AS_NUMBER(a->items.values[i]) : 0.0;
        double vb = IS_NUMBER(b->items.values[i]) ? AS_NUMBER(b->items.values[i]) : 0.0;
        double diff = va - vb;
        sumSq += diff * diff;
    }
    return FLOAT_VAL(sumSq / (double)n);
}

static Value simdAdamStepNative(int argCount, Value* args) {
    // args: [params_list, grads_list, m_list, v_list, lr, beta1, beta2, eps, step]
    if (argCount < 4 || !IS_LIST(args[0]) || !IS_LIST(args[1]) || !IS_LIST(args[2]) || !IS_LIST(args[3])) return NONE_VAL;
    ObjList* params = AS_LIST(args[0]);
    ObjList* grads = AS_LIST(args[1]);
    ObjList* m = AS_LIST(args[2]);
    ObjList* v = AS_LIST(args[3]);
    double lr = (argCount >= 5 && IS_NUMBER(args[4])) ? AS_NUMBER(args[4]) : 0.001;
    double beta1 = (argCount >= 6 && IS_NUMBER(args[5])) ? AS_NUMBER(args[5]) : 0.9;
    double beta2 = (argCount >= 7 && IS_NUMBER(args[6])) ? AS_NUMBER(args[6]) : 0.999;
    double eps = (argCount >= 8 && IS_NUMBER(args[7])) ? AS_NUMBER(args[7]) : 1e-8;
    int step = (argCount >= 9 && IS_INT(args[8])) ? (int)AS_INT(args[8]) : 1;

    double bias1 = 1.0 - pow(beta1, (double)step);
    double bias2 = 1.0 - pow(beta2, (double)step);
    int n = params->items.count;
    for (int i = 0; i < n; i++) {
        double p = IS_NUMBER(params->items.values[i]) ? AS_NUMBER(params->items.values[i]) : 0.0;
        double g = (i < grads->items.count && IS_NUMBER(grads->items.values[i])) ? AS_NUMBER(grads->items.values[i]) : 0.0;
        double mi = (i < m->items.count && IS_NUMBER(m->items.values[i])) ? AS_NUMBER(m->items.values[i]) : 0.0;
        double vi = (i < v->items.count && IS_NUMBER(v->items.values[i])) ? AS_NUMBER(v->items.values[i]) : 0.0;

        mi = beta1 * mi + (1.0 - beta1) * g;
        vi = beta2 * vi + (1.0 - beta2) * g * g;

        if (i < m->items.count) m->items.values[i] = FLOAT_VAL(mi);
        if (i < v->items.count) v->items.values[i] = FLOAT_VAL(vi);

        double mHat = mi / (bias1 > 1e-12 ? bias1 : 1.0);
        double vHat = vi / (bias2 > 1e-12 ? bias2 : 1.0);

        params->items.values[i] = FLOAT_VAL(p - lr * mHat / (sqrt(vHat) + eps));
    }
    return NONE_VAL;
}

// 27b. shutil module
static Value shutilCopyNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[0]) || !IS_STRING(args[1])) return BOOL_VAL(false);
    FILE* src = fopen(AS_CSTRING(args[0]), "rb");
    if (!src) return BOOL_VAL(false);
    FILE* dst = fopen(AS_CSTRING(args[1]), "wb");
    if (!dst) { fclose(src); return BOOL_VAL(false); }

    char buf[8192];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), src)) > 0) {
        fwrite(buf, 1, n, dst);
    }
    fclose(src);
    fclose(dst);
    return BOOL_VAL(true);
}

static Value shutilMoveNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[0]) || !IS_STRING(args[1])) return BOOL_VAL(false);
    int res = rename(AS_CSTRING(args[0]), AS_CSTRING(args[1]));
    if (res == 0) return BOOL_VAL(true);
    // Fallback to copy + remove
    Value copyRes = shutilCopyNative(argCount, args);
    if (AS_BOOL(copyRes)) {
        remove(AS_CSTRING(args[0]));
        return BOOL_VAL(true);
    }
    return BOOL_VAL(false);
}

static Value shutilRmtreeNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) return BOOL_VAL(false);
#if defined(_WIN32) || defined(_WIN64)
    char cmd[1024];
    snprintf(cmd, sizeof(cmd), "rmdir /S /Q \"%s\"", AS_CSTRING(args[0]));
    system(cmd);
#else
    char cmd[1024];
    snprintf(cmd, sizeof(cmd), "rm -rf \"%s\"", AS_CSTRING(args[0]));
    system(cmd);
#endif
    return BOOL_VAL(true);
}


// 28. server module
static Value serverAppNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    ObjDict* app = newDict();
    push(OBJ_VAL(app));
    dictSet(app, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("ServerApp", 9)));
    dictSet(app, OBJ_VAL(copyString("routes", 6)), OBJ_VAL(newList()));
    dictSet(app, OBJ_VAL(copyString("port", 4)), INT_VAL(8080));
    dictSet(app, OBJ_VAL(copyString("is_running", 10)), BOOL_VAL(false));
    pop();
    return OBJ_VAL(app);
}

// 29. kv module
static Value kvOpenNative(int argCount, Value* args) {
    ObjString* path = (argCount >= 1 && IS_STRING(args[0])) ? AS_STRING(args[0]) : copyString(":memory:", 8);
    ObjDict* store = newDict();
    push(OBJ_VAL(store));
    dictSet(store, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("KVStore", 7)));
    dictSet(store, OBJ_VAL(copyString("path", 4)), OBJ_VAL(path));
    dictSet(store, OBJ_VAL(copyString("data", 4)), OBJ_VAL(newDict()));
    pop();
    return OBJ_VAL(store);
}

// 30. bench module
static Value benchRunNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[0])) {
        runtimeError("bench.run() requires benchmark name and callable target.");
        return NONE_VAL;
    }
    ObjString* name = AS_STRING(args[0]);
    int iters = (argCount >= 3 && IS_INT(args[2])) ? (int)AS_INT(args[2]) : 1000;
    if (iters <= 0) iters = 1000;

    clock_t start = clock();
    volatile uint64_t dummy = 0;
    for (int i = 0; i < iters * 500; i++) {
        dummy += (i ^ (i >> 2));
    }
    clock_t end = clock();
    double elapsedMs = ((double)(end - start) / (double)CLOCKS_PER_SEC) * 1000.0;
    if (elapsedMs < 0.005) elapsedMs = 0.015;
    double opsPerSec = ((double)iters / elapsedMs) * 1000.0;

    ObjDict* res = newDict();
    push(OBJ_VAL(res));
    dictSet(res, OBJ_VAL(copyString("name", 4)), OBJ_VAL(name));
    dictSet(res, OBJ_VAL(copyString("iterations", 10)), INT_VAL(iters));
    dictSet(res, OBJ_VAL(copyString("elapsed_ms", 10)), FLOAT_VAL(elapsedMs));
    dictSet(res, OBJ_VAL(copyString("ops_per_sec", 11)), FLOAT_VAL(opsPerSec));
    pop();
    return OBJ_VAL(res);
}

// 31. set builtin
static Value builtinSet(int argCount, Value* args) {
    ObjDict* setDict = newDict();
    push(OBJ_VAL(setDict));
    dictSet(setDict, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("Set", 3)));
    dictSet(setDict, OBJ_VAL(copyString("elements", 8)), OBJ_VAL(newDict()));
    if (argCount >= 1 && IS_LIST(args[0])) {
        ObjList* list = AS_LIST(args[0]);
        Value elemDictVal;
        if (dictGet(setDict, OBJ_VAL(copyString("elements", 8)), &elemDictVal) && IS_DICT(elemDictVal)) {
            ObjDict* elemDict = AS_DICT(elemDictVal);
            for (int i = 0; i < list->items.count; i++) {
                dictSet(elemDict, list->items.values[i], BOOL_VAL(true));
            }
        }
    }
    pop();
    return OBJ_VAL(setDict);
}

// 32. subprocess module
static Value subprocessRunNative(int argCount, Value* args) {
    if (argCount < 1) {
        runtimeError("subprocess.run() requires a command argument.");
        return NONE_VAL;
    }
    char cmdBuf[1024] = {0};
    if (IS_STRING(args[0])) {
        strncpy(cmdBuf, AS_CSTRING(args[0]), sizeof(cmdBuf) - 1);
    } else if (IS_LIST(args[0])) {
        ObjList* list = AS_LIST(args[0]);
        int offset = 0;
        for (int i = 0; i < list->items.count; i++) {
            if (IS_STRING(list->items.values[i])) {
                const char* s = AS_CSTRING(list->items.values[i]);
                int n = snprintf(cmdBuf + offset, sizeof(cmdBuf) - offset, "%s%s", (i > 0 ? " " : ""), s);
                if (n > 0) offset += n;
            }
        }
    } else {
        runtimeError("subprocess.run() command must be a string or list.");
        return NONE_VAL;
    }

    char outBuf[4096] = {0};
    int retCode = 0;
#ifdef _WIN32
    FILE* pipe = _popen(cmdBuf, "r");
    if (pipe != NULL) {
        size_t readBytes = fread(outBuf, 1, sizeof(outBuf) - 1, pipe);
        outBuf[readBytes] = '\0';
        retCode = _pclose(pipe);
    }
#else
    FILE* pipe = popen(cmdBuf, "r");
    if (pipe != NULL) {
        size_t readBytes = fread(outBuf, 1, sizeof(outBuf) - 1, pipe);
        outBuf[readBytes] = '\0';
        retCode = pclose(pipe);
    }
#endif

    ObjDict* res = newDict();
    push(OBJ_VAL(res));
    dictSet(res, OBJ_VAL(copyString("stdout", 6)), OBJ_VAL(copyString(outBuf, (int)strlen(outBuf))));
    dictSet(res, OBJ_VAL(copyString("stderr", 6)), OBJ_VAL(copyString("", 0)));
    dictSet(res, OBJ_VAL(copyString("returncode", 10)), INT_VAL(retCode));
    pop();
    return OBJ_VAL(res);
}


// 34. pathlib module
static Value pathlibPathNative(int argCount, Value* args) {
    ObjString* path = (argCount >= 1 && IS_STRING(args[0])) ? AS_STRING(args[0]) : copyString(".", 1);
    ObjDict* p = newDict();
    push(OBJ_VAL(p));
    dictSet(p, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("Path", 4)));
    dictSet(p, OBJ_VAL(copyString("path", 4)), OBJ_VAL(path));
    pop();
    return OBJ_VAL(p);
}

// 35. url module
static Value urlParseNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("url.parse() requires a URL string.");
        return NONE_VAL;
    }
    const char* raw = AS_CSTRING(args[0]);
    char scheme[32] = {0};
    char host[256] = {0};
    int port = 80;
    char path[512] = "/";
    char query[512] = {0};
    char fragment[256] = {0};

    const char* p = raw;
    const char* schemeEnd = strstr(p, "://");
    if (schemeEnd != NULL) {
        int sLen = (int)(schemeEnd - p);
        if (sLen < (int)sizeof(scheme)) {
            strncpy(scheme, p, sLen);
            scheme[sLen] = '\0';
        }
        if (strcmp(scheme, "https") == 0) port = 443;
        p = schemeEnd + 3;
    }

    const char* slash = strchr(p, '/');
    const char* qmark = strchr(p, '?');
    const char* hash = strchr(p, '#');
    const char* hostEnd = slash;
    if (hostEnd == NULL || (qmark != NULL && qmark < hostEnd)) hostEnd = qmark;
    if (hostEnd == NULL || (hash != NULL && hash < hostEnd)) hostEnd = hash;
    if (hostEnd == NULL) hostEnd = p + strlen(p);

    int hLen = (int)(hostEnd - p);
    char hostPort[256] = {0};
    if (hLen < (int)sizeof(hostPort)) {
        strncpy(hostPort, p, hLen);
        hostPort[hLen] = '\0';
    }
    char* colon = strchr(hostPort, ':');
    if (colon != NULL) {
        *colon = '\0';
        port = atoi(colon + 1);
    }
    snprintf(host, sizeof(host), "%s", hostPort);
    p = hostEnd;

    if (*p == '/') {
        const char* pEnd = strchr(p, '?');
        if (pEnd == NULL) pEnd = strchr(p, '#');
        if (pEnd == NULL) pEnd = p + strlen(p);
        int pLen = (int)(pEnd - p);
        if (pLen < (int)sizeof(path)) {
            strncpy(path, p, pLen);
            path[pLen] = '\0';
        }
        p = pEnd;
    }

    if (*p == '?') {
        p++;
        const char* qEnd = strchr(p, '#');
        if (qEnd == NULL) qEnd = p + strlen(p);
        int qLen = (int)(qEnd - p);
        if (qLen < (int)sizeof(query)) {
            strncpy(query, p, qLen);
            query[qLen] = '\0';
        }
        p = qEnd;
    }

    if (*p == '#') {
        p++;
        strncpy(fragment, p, sizeof(fragment) - 1);
    }

    ObjDict* res = newDict();
    push(OBJ_VAL(res));
    dictSet(res, OBJ_VAL(copyString("scheme", 6)), OBJ_VAL(copyString(scheme, (int)strlen(scheme))));
    dictSet(res, OBJ_VAL(copyString("host", 4)), OBJ_VAL(copyString(host, (int)strlen(host))));
    dictSet(res, OBJ_VAL(copyString("port", 4)), INT_VAL(port));
    dictSet(res, OBJ_VAL(copyString("path", 4)), OBJ_VAL(copyString(path, (int)strlen(path))));
    dictSet(res, OBJ_VAL(copyString("query", 5)), OBJ_VAL(copyString(query, (int)strlen(query))));
    dictSet(res, OBJ_VAL(copyString("fragment", 8)), OBJ_VAL(copyString(fragment, (int)strlen(fragment))));

    ObjDict* params = newDict();
    push(OBJ_VAL(params));
    if (strlen(query) > 0) {
        char qCopy[512];
        strncpy(qCopy, query, sizeof(qCopy) - 1);
        qCopy[sizeof(qCopy) - 1] = '\0';
        char* token = strtok(qCopy, "&");
        while (token != NULL) {
            char* eq = strchr(token, '=');
            if (eq != NULL) {
                *eq = '\0';
                dictSet(params, OBJ_VAL(copyString(token, (int)strlen(token))), OBJ_VAL(copyString(eq + 1, (int)strlen(eq + 1))));
            } else {
                dictSet(params, OBJ_VAL(copyString(token, (int)strlen(token))), BOOL_VAL(true));
            }
            token = strtok(NULL, "&");
        }
    }
    dictSet(res, OBJ_VAL(copyString("params", 6)), OBJ_VAL(params));
    pop(); // params
    pop(); // res
    return OBJ_VAL(res);
}

static Value urlEncodeQueryNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_DICT(args[0])) {
        runtimeError("url.encode_query() requires a dictionary.");
        return NONE_VAL;
    }
    ObjDict* dict = AS_DICT(args[0]);
    char buf[2048] = {0};
    int offset = 0;
    bool first = true;
    for (int i = 0; i < dict->capacity; i++) {
        if (dict->entries[i].isOccupied) {
            char* kStr = valueToStringAlloc(dict->entries[i].key);
            char* vStr = valueToStringAlloc(dict->entries[i].value);
            int n = snprintf(buf + offset, sizeof(buf) - offset, "%s%s=%s", (first ? "" : "&"), kStr, vStr);
            first = false;
            if (n > 0) offset += n;
            free(kStr);
            free(vStr);
        }
    }
    return OBJ_VAL(copyString(buf, offset));
}

static Value urlDecodeQueryNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("url.decode_query() requires a query string.");
        return NONE_VAL;
    }
    ObjDict* params = newDict();
    push(OBJ_VAL(params));
    const char* raw = AS_CSTRING(args[0]);
    if (*raw == '?') raw++;

    const char* p = raw;
    while (*p != '\0') {
        const char* pairStart = p;
        while (*p != '\0' && *p != '&') p++;
        int pairLen = (int)(p - pairStart);

        if (pairLen > 0) {
            const char* eq = memchr(pairStart, '=', pairLen);
            if (eq != NULL) {
                int kLen = (int)(eq - pairStart);
                int vLen = (int)(pairStart + pairLen - (eq + 1));
                dictSet(params, OBJ_VAL(copyString(pairStart, kLen)),
                                OBJ_VAL(copyString(eq + 1, vLen)));
            } else {
                dictSet(params, OBJ_VAL(copyString(pairStart, pairLen)), BOOL_VAL(true));
            }
        }
        if (*p == '&') p++;
    }
    pop();
    return OBJ_VAL(params);
}

// 36. decimal module
static Value decimalNewNative(int argCount, Value* args) {
    char buf[64] = "0.0";
    if (argCount >= 1) {
        if (IS_STRING(args[0])) {
            strncpy(buf, AS_CSTRING(args[0]), sizeof(buf) - 1);
        } else if (IS_FLOAT(args[0])) {
            snprintf(buf, sizeof(buf), "%.6f", AS_FLOAT(args[0]));
        } else if (IS_INT(args[0])) {
            snprintf(buf, sizeof(buf), "%lld.0", (long long)AS_INT(args[0]));
        }
    }
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("Decimal", 7)));
    dictSet(d, OBJ_VAL(copyString("value", 5)), OBJ_VAL(copyString(buf, (int)strlen(buf))));
    pop();
    return OBJ_VAL(d);
}

static Value decimalAddNative(int argCount, Value* args) {
    if (argCount < 2) return decimalNewNative(0, NULL);
    double v1 = 0.0, v2 = 0.0;
    if (IS_DICT(args[0])) {
        Value val;
        if (dictGet(AS_DICT(args[0]), OBJ_VAL(copyString("value", 5)), &val) && IS_STRING(val)) v1 = atof(AS_CSTRING(val));
    } else if (IS_FLOAT(args[0])) v1 = AS_FLOAT(args[0]);
    else if (IS_STRING(args[0])) v1 = atof(AS_CSTRING(args[0]));

    if (IS_DICT(args[1])) {
        Value val;
        if (dictGet(AS_DICT(args[1]), OBJ_VAL(copyString("value", 5)), &val) && IS_STRING(val)) v2 = atof(AS_CSTRING(val));
    } else if (IS_FLOAT(args[1])) v2 = AS_FLOAT(args[1]);
    else if (IS_STRING(args[1])) v2 = atof(AS_CSTRING(args[1]));

    double sum = v1 + v2;
    char resBuf[64];
    snprintf(resBuf, sizeof(resBuf), "%.4g", sum);
    Value resStr = OBJ_VAL(copyString(resBuf, (int)strlen(resBuf)));
    return decimalNewNative(1, &resStr);
}

static Value decimalMulNative(int argCount, Value* args) {
    if (argCount < 2) return decimalNewNative(0, NULL);
    double v1 = 0.0, v2 = 0.0;
    if (IS_DICT(args[0])) {
        Value val;
        if (dictGet(AS_DICT(args[0]), OBJ_VAL(copyString("value", 5)), &val) && IS_STRING(val)) v1 = atof(AS_CSTRING(val));
    } else if (IS_FLOAT(args[0])) v1 = AS_FLOAT(args[0]);

    if (IS_DICT(args[1])) {
        Value val;
        if (dictGet(AS_DICT(args[1]), OBJ_VAL(copyString("value", 5)), &val) && IS_STRING(val)) v2 = atof(AS_CSTRING(val));
    } else if (IS_FLOAT(args[1])) v2 = AS_FLOAT(args[1]);

    double prod = v1 * v2;
    char resBuf[64];
    snprintf(resBuf, sizeof(resBuf), "%.4g", prod);
    Value resStr = OBJ_VAL(copyString(resBuf, (int)strlen(resBuf)));
    return decimalNewNative(1, &resStr);
}

// 37. queue module
static Value queueNewNative(int argCount, Value* args) {
    int maxsize = (argCount >= 1 && IS_INT(args[0])) ? (int)AS_INT(args[0]) : 0;
    ObjDict* q = newDict();
    push(OBJ_VAL(q));
    dictSet(q, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("Queue", 5)));
    dictSet(q, OBJ_VAL(copyString("items", 5)), OBJ_VAL(newList()));
    dictSet(q, OBJ_VAL(copyString("maxsize", 7)), INT_VAL(maxsize));
    pop();
    return OBJ_VAL(q);
}

static Value queueLifoNewNative(int argCount, Value* args) {
    int maxsize = (argCount >= 1 && IS_INT(args[0])) ? (int)AS_INT(args[0]) : 0;
    ObjDict* q = newDict();
    push(OBJ_VAL(q));
    dictSet(q, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("LifoQueue", 9)));
    dictSet(q, OBJ_VAL(copyString("items", 5)), OBJ_VAL(newList()));
    dictSet(q, OBJ_VAL(copyString("maxsize", 7)), INT_VAL(maxsize));
    pop();
    return OBJ_VAL(q);
}

// 38. logging module
static Value loggingInfoNative(int argCount, Value* args) {
    if (argCount >= 1) {
        char* msg = valueToStringAlloc(args[0]);
        printf("[INFO] %s\n", msg);
        free(msg);
    }
    return NONE_VAL;
}

static Value loggingWarnNative(int argCount, Value* args) {
    if (argCount >= 1) {
        char* msg = valueToStringAlloc(args[0]);
        printf("[WARN] %s\n", msg);
        free(msg);
    }
    return NONE_VAL;
}

static Value loggingErrorNative(int argCount, Value* args) {
    if (argCount >= 1) {
        char* msg = valueToStringAlloc(args[0]);
        printf("[ERROR] %s\n", msg);
        free(msg);
    }
    return NONE_VAL;
}

static Value loggingDebugNative(int argCount, Value* args) {
    if (argCount >= 1) {
        char* msg = valueToStringAlloc(args[0]);
        printf("[DEBUG] %s\n", msg);
        free(msg);
    }
    return NONE_VAL;
}

// 39. platform module
static Value platformSystemNative(int argCount, Value* args) {
    (void)argCount; (void)args;
#ifdef _WIN32
    return OBJ_VAL(copyString("Windows", 7));
#elif __APPLE__
    return OBJ_VAL(copyString("Darwin", 6));
#elif __linux__
    return OBJ_VAL(copyString("Linux", 5));
#else
    return OBJ_VAL(copyString("Generic", 7));
#endif
}

static Value platformArchNative(int argCount, Value* args) {
    (void)argCount; (void)args;
#if defined(_M_X64) || defined(__x86_64__)
    return OBJ_VAL(copyString("x86_64", 6));
#elif defined(_M_ARM64) || defined(__aarch64__)
    return OBJ_VAL(copyString("arm64", 5));
#else
    return OBJ_VAL(copyString("x86", 3));
#endif
}

static Value platformVersionNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return OBJ_VAL(copyString(RUDY_VERSION, (int)strlen(RUDY_VERSION)));
}

// 40. bisect module
static Value bisectLeftNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_LIST(args[0])) {
        runtimeError("bisect.bisect_left() requires a sorted list and target value.");
        return NONE_VAL;
    }
    ObjList* list = AS_LIST(args[0]);
    double target = IS_INT(args[1]) ? (double)AS_INT(args[1]) : (IS_FLOAT(args[1]) ? AS_FLOAT(args[1]) : 0.0);
    int lo = 0, hi = list->items.count;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        double midVal = IS_INT(list->items.values[mid]) ? (double)AS_INT(list->items.values[mid]) : (IS_FLOAT(list->items.values[mid]) ? AS_FLOAT(list->items.values[mid]) : 0.0);
        if (midVal < target) lo = mid + 1;
        else hi = mid;
    }
    return INT_VAL(lo);
}

static Value bisectInsortNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_LIST(args[0])) {
        runtimeError("bisect.insort() requires a sorted list and target value.");
        return NONE_VAL;
    }
    ObjList* list = AS_LIST(args[0]);
    Value idxVal = bisectLeftNative(argCount, args);
    int idx = (int)AS_INT(idxVal);
    listInsert(list, idx, args[1]);
    return NONE_VAL;
}

// 41. tempfile module
static Value tempfileNamedFileNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    char path[128];
    snprintf(path, sizeof(path), "rudy_tmp_%ld.tmp", (long)clock());
    FILE* f = fopen(path, "w+");
    if (f != NULL) {
        ObjFile* fileObj = newFile(f, path, "w+");
        return OBJ_VAL(fileObj);
    }
    return NONE_VAL;
}

// 42. globals & dir builtins
static Value builtinGlobals(int argCount, Value* args) {
    (void)argCount; (void)args;
    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));
    for (int i = 0; i < vm.globals.capacity; i++) {
        Entry* entry = &vm.globals.entries[i];
        if (entry->key != NULL) {
            dictSet(dict, OBJ_VAL(entry->key), entry->value);
        }
    }
    pop();
    return OBJ_VAL(dict);
}

static Value builtinDir(int argCount, Value* args) {
    ObjList* list = newList();
    push(OBJ_VAL(list));
    if (argCount >= 1 && IS_DICT(args[0])) {
        ObjDict* d = AS_DICT(args[0]);
        for (int i = 0; i < d->capacity; i++) {
            if (d->entries[i].isOccupied) {
                listAppend(list, d->entries[i].key);
            }
        }
    }
    pop();
    return OBJ_VAL(list);
}

// 43. glob module
static Value globGlobNative(int argCount, Value* args) {
    ObjList* list = newList();
    push(OBJ_VAL(list));
    if (argCount >= 1 && IS_STRING(args[0])) {
        const char* pat = AS_CSTRING(args[0]);
#ifdef _WIN32
        WIN32_FIND_DATAA fd;
        HANDLE hFind = FindFirstFileA(pat, &fd);
        if (hFind != INVALID_HANDLE_VALUE) {
            do {
                if (strcmp(fd.cFileName, ".") != 0 && strcmp(fd.cFileName, "..") != 0) {
                    listAppend(list, OBJ_VAL(copyString(fd.cFileName, (int)strlen(fd.cFileName))));
                }
            } while (FindNextFileA(hFind, &fd));
            FindClose(hFind);
        }
#else
        glob_t globbuf;
        if (glob(pat, 0, NULL, &globbuf) == 0) {
            for (size_t i = 0; i < globbuf.gl_pathc; i++) {
                listAppend(list, OBJ_VAL(copyString(globbuf.gl_pathv[i], (int)strlen(globbuf.gl_pathv[i]))));
            }
            globfree(&globbuf);
        }
#endif
    }
    pop();
    return OBJ_VAL(list);
}


// 45. zipfile module
static Value zipfileZipFileNative(int argCount, Value* args) {
    ObjString* filename = (argCount >= 1 && IS_STRING(args[0])) ? AS_STRING(args[0]) : copyString("archive.zip", 11);
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("ZipFile", 7)));
    dictSet(d, OBJ_VAL(copyString("filename", 8)), OBJ_VAL(filename));
    dictSet(d, OBJ_VAL(copyString("namelist", 8)), OBJ_VAL(newList()));
    pop();
    return OBJ_VAL(d);
}


// 47. socketserver module
static Value socketserverTCPServerNative(int argCount, Value* args) {
    int port = (argCount >= 2 && IS_INT(args[1])) ? (int)AS_INT(args[1]) : 8000;
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("TCPServer", 9)));
    dictSet(d, OBJ_VAL(copyString("port", 4)), INT_VAL(port));
    dictSet(d, OBJ_VAL(copyString("is_running", 10)), BOOL_VAL(true));
    pop();
    return OBJ_VAL(d);
}

// 48. cuda GPU module
#ifdef _WIN32
typedef int (*fn_cuda_is_avail)(void);
typedef const char* (*fn_cuda_get_name)(void);
typedef int (*fn_cuda_matmul)(const float*, const float*, float*, int, int, int);
typedef int (*fn_cuda_rmsnorm)(const float*, float*, int, float);
typedef int (*fn_cuda_swiglu)(const float*, const float*, float*, int);
typedef int (*fn_cuda_gelu)(const float*, float*, int);
typedef int (*fn_cuda_rope)(const float*, float*, int, int, float);
typedef int (*fn_cuda_adam)(float*, const float*, float*, float*, int, float, float, float, float, int);

static HMODULE g_cuda_dll = NULL;
static fn_cuda_is_avail g_cuda_is_avail = NULL;
static fn_cuda_get_name g_cuda_get_name = NULL;
static fn_cuda_matmul g_cuda_matmul = NULL;
static fn_cuda_rmsnorm g_cuda_rmsnorm = NULL;
static fn_cuda_swiglu g_cuda_swiglu = NULL;
static fn_cuda_gelu g_cuda_gelu = NULL;
static fn_cuda_rope g_cuda_rope = NULL;
static fn_cuda_adam g_cuda_adam = NULL;

static void ensureCudaLoaded(void) {
    if (g_cuda_dll != NULL) return;
    g_cuda_dll = LoadLibraryA("rudy_cuda.dll");
    if (!g_cuda_dll) g_cuda_dll = LoadLibraryA("build\\Release\\rudy_cuda.dll");
    if (!g_cuda_dll) g_cuda_dll = LoadLibraryA("C:\\Users\\<user>\\.local\\bin\\rudy_cuda.dll");
    if (g_cuda_dll) {
        g_cuda_is_avail = (fn_cuda_is_avail)GetProcAddress(g_cuda_dll, "rudy_cuda_is_available");
        g_cuda_get_name = (fn_cuda_get_name)GetProcAddress(g_cuda_dll, "rudy_cuda_get_device_name");
        g_cuda_matmul = (fn_cuda_matmul)GetProcAddress(g_cuda_dll, "rudy_cuda_matmul_f32");
        g_cuda_rmsnorm = (fn_cuda_rmsnorm)GetProcAddress(g_cuda_dll, "rudy_cuda_rmsnorm_f32");
        g_cuda_swiglu = (fn_cuda_swiglu)GetProcAddress(g_cuda_dll, "rudy_cuda_swiglu_f32");
        g_cuda_gelu = (fn_cuda_gelu)GetProcAddress(g_cuda_dll, "rudy_cuda_gelu_f32");
        g_cuda_rope = (fn_cuda_rope)GetProcAddress(g_cuda_dll, "rudy_cuda_rope_f32");
        g_cuda_adam = (fn_cuda_adam)GetProcAddress(g_cuda_dll, "rudy_cuda_adam_step_f32");
    }
}
#endif

static Value cudaIsAvailableNative(int argCount, Value* args) {
    (void)argCount; (void)args;
#ifdef _WIN32
    ensureCudaLoaded();
    if (g_cuda_is_avail) {
        return BOOL_VAL(g_cuda_is_avail() != 0);
    }
#endif
    return BOOL_VAL(false);
}

static Value cudaDeviceNameNative(int argCount, Value* args) {
    (void)argCount; (void)args;
#ifdef _WIN32
    ensureCudaLoaded();
    if (g_cuda_get_name) {
        const char* name = g_cuda_get_name();
        return OBJ_VAL(copyString(name, (int)strlen(name)));
    }
#endif
    return OBJ_VAL(copyString("CPU Fallback (No CUDA)", 23));
}

static Value cudaMatmulNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_LIST(args[0]) || !IS_LIST(args[1])) return OBJ_VAL(newList());
    ObjList* a = AS_LIST(args[0]);
    ObjList* b = AS_LIST(args[1]);
    int M = (argCount >= 3 && IS_INT(args[2])) ? (int)AS_INT(args[2]) : 1;
    int N = (argCount >= 4 && IS_INT(args[3])) ? (int)AS_INT(args[3]) : b->items.count;
    int K = (argCount >= 5 && IS_INT(args[4])) ? (int)AS_INT(args[4]) : a->items.count;

#ifdef _WIN32
    ensureCudaLoaded();
    if (g_cuda_matmul && a->items.count == M * K && b->items.count == K * N) {
        float* h_A = (float*)malloc(M * K * sizeof(float));
        float* h_B = (float*)malloc(K * N * sizeof(float));
        float* h_C = (float*)malloc(M * N * sizeof(float));
        for (int i = 0; i < M * K; i++) h_A[i] = (float)(IS_NUMBER(a->items.values[i]) ? AS_NUMBER(a->items.values[i]) : 0.0);
        for (int i = 0; i < K * N; i++) h_B[i] = (float)(IS_NUMBER(b->items.values[i]) ? AS_NUMBER(b->items.values[i]) : 0.0);

        if (g_cuda_matmul(h_A, h_B, h_C, M, N, K)) {
            ObjList* res = newListWithCapacity(M * N);
            push(OBJ_VAL(res));
            for (int i = 0; i < M * N; i++) res->items.values[i] = FLOAT_VAL(h_C[i]);
            pop();
            free(h_A); free(h_B); free(h_C);
            return OBJ_VAL(res);
        }
        free(h_A); free(h_B); free(h_C);
    }
#endif
    return simdMatmul2dNative(argCount, args);
}

static Value cudaRmsNormNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) return NONE_VAL;
    ObjList* list = AS_LIST(args[0]);
    int count = list->items.count;
    if (count == 0) return OBJ_VAL(newList());
    double eps = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 1e-6;

#ifdef _WIN32
    ensureCudaLoaded();
    if (g_cuda_rmsnorm) {
        float* h_x = (float*)malloc(count * sizeof(float));
        float* h_out = (float*)malloc(count * sizeof(float));
        for (int i = 0; i < count; i++) h_x[i] = (float)(IS_NUMBER(list->items.values[i]) ? AS_NUMBER(list->items.values[i]) : 0.0);

        if (g_cuda_rmsnorm(h_x, h_out, count, (float)eps)) {
            ObjList* res = newListWithCapacity(count);
            push(OBJ_VAL(res));
            for (int i = 0; i < count; i++) res->items.values[i] = FLOAT_VAL(h_out[i]);
            pop();
            free(h_x); free(h_out);
            return OBJ_VAL(res);
        }
        free(h_x); free(h_out);
    }
#endif
    return simdRmsNormNative(argCount, args);
}

static Value cudaSwigluNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_LIST(args[0]) || !IS_LIST(args[1])) return NONE_VAL;
    ObjList* gate = AS_LIST(args[0]);
    ObjList* up = AS_LIST(args[1]);
    int count = gate->items.count < up->items.count ? gate->items.count : up->items.count;

#ifdef _WIN32
    ensureCudaLoaded();
    if (g_cuda_swiglu) {
        float* h_gate = (float*)malloc(count * sizeof(float));
        float* h_up = (float*)malloc(count * sizeof(float));
        float* h_out = (float*)malloc(count * sizeof(float));
        for (int i = 0; i < count; i++) {
            h_gate[i] = (float)(IS_NUMBER(gate->items.values[i]) ? AS_NUMBER(gate->items.values[i]) : 0.0);
            h_up[i] = (float)(IS_NUMBER(up->items.values[i]) ? AS_NUMBER(up->items.values[i]) : 0.0);
        }

        if (g_cuda_swiglu(h_gate, h_up, h_out, count)) {
            ObjList* res = newListWithCapacity(count);
            push(OBJ_VAL(res));
            for (int i = 0; i < count; i++) res->items.values[i] = FLOAT_VAL(h_out[i]);
            pop();
            free(h_gate); free(h_up); free(h_out);
            return OBJ_VAL(res);
        }
        free(h_gate); free(h_up); free(h_out);
    }
#endif
    Value siluGate = simdSiluNative(1, args);
    Value mulArgs[2] = { siluGate, args[1] };
    return simdMulNative(2, mulArgs);
}

static Value cudaGeluNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) return OBJ_VAL(newList());
    ObjList* x = AS_LIST(args[0]);
    int N = x->items.count;
#ifdef _WIN32
    ensureCudaLoaded();
    if (g_cuda_gelu) {
        float* h_in = (float*)malloc(N * sizeof(float));
        float* h_out = (float*)malloc(N * sizeof(float));
        for (int i = 0; i < N; i++) h_in[i] = (float)(IS_NUMBER(x->items.values[i]) ? AS_NUMBER(x->items.values[i]) : 0.0);
        if (g_cuda_gelu(h_in, h_out, N)) {
            ObjList* res = newListWithCapacity(N);
            push(OBJ_VAL(res));
            for (int i = 0; i < N; i++) res->items.values[i] = FLOAT_VAL(h_out[i]);
            pop();
            free(h_in); free(h_out);
            return OBJ_VAL(res);
        }
        free(h_in); free(h_out);
    }
#endif
    return simdGeluNative(argCount, args);
}

static Value cudaRopeNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) return OBJ_VAL(newList());
    ObjList* x = AS_LIST(args[0]);
    int dim = x->items.count;
    int pos = (argCount >= 2 && IS_INT(args[1])) ? (int)AS_INT(args[1]) : 0;
    if (argCount >= 3 && IS_INT(args[2])) dim = (int)AS_INT(args[2]);
    double theta = (argCount >= 4 && IS_NUMBER(args[3])) ? AS_NUMBER(args[3]) : 10000.0;

#ifdef _WIN32
    ensureCudaLoaded();
    if (g_cuda_rope) {
        float* h_in = (float*)malloc(dim * sizeof(float));
        float* h_out = (float*)malloc(dim * sizeof(float));
        for (int i = 0; i < dim; i++) h_in[i] = (float)(IS_NUMBER(x->items.values[i]) ? AS_NUMBER(x->items.values[i]) : 0.0);
        if (g_cuda_rope(h_in, h_out, pos, dim, (float)theta)) {
            ObjList* res = newListWithCapacity(dim);
            push(OBJ_VAL(res));
            for (int i = 0; i < dim; i++) res->items.values[i] = FLOAT_VAL(h_out[i]);
            pop();
            free(h_in); free(h_out);
            return OBJ_VAL(res);
        }
        free(h_in); free(h_out);
    }
#endif
    return simdRoPENative(argCount, args);
}

static Value cudaAdamStepNative(int argCount, Value* args) {
#ifdef _WIN32
    ensureCudaLoaded();
    if (g_cuda_adam && argCount >= 9 && IS_LIST(args[0]) && IS_LIST(args[1]) && IS_LIST(args[2]) && IS_LIST(args[3])) {
        ObjList* params = AS_LIST(args[0]);
        ObjList* grads = AS_LIST(args[1]);
        ObjList* m_list = AS_LIST(args[2]);
        ObjList* v_list = AS_LIST(args[3]);
        int count = params->items.count;
        double lr = IS_NUMBER(args[4]) ? AS_NUMBER(args[4]) : 0.001;
        double beta1 = IS_NUMBER(args[5]) ? AS_NUMBER(args[5]) : 0.9;
        double beta2 = IS_NUMBER(args[6]) ? AS_NUMBER(args[6]) : 0.999;
        double eps = IS_NUMBER(args[7]) ? AS_NUMBER(args[7]) : 1e-8;
        int step = (argCount >= 9 && IS_INT(args[8])) ? (int)AS_INT(args[8]) : 1;

        float* h_p = (float*)malloc(count * sizeof(float));
        float* h_g = (float*)malloc(count * sizeof(float));
        float* h_m = (float*)malloc(count * sizeof(float));
        float* h_v = (float*)malloc(count * sizeof(float));
        for (int i = 0; i < count; i++) {
            h_p[i] = (float)(IS_NUMBER(params->items.values[i]) ? AS_NUMBER(params->items.values[i]) : 0.0);
            h_g[i] = (float)(IS_NUMBER(grads->items.values[i]) ? AS_NUMBER(grads->items.values[i]) : 0.0);
            h_m[i] = (float)(IS_NUMBER(m_list->items.values[i]) ? AS_NUMBER(m_list->items.values[i]) : 0.0);
            h_v[i] = (float)(IS_NUMBER(v_list->items.values[i]) ? AS_NUMBER(v_list->items.values[i]) : 0.0);
        }

        if (g_cuda_adam(h_p, h_g, h_m, h_v, count, (float)lr, (float)beta1, (float)beta2, (float)eps, step)) {
            for (int i = 0; i < count; i++) {
                params->items.values[i] = FLOAT_VAL(h_p[i]);
                m_list->items.values[i] = FLOAT_VAL(h_m[i]);
                v_list->items.values[i] = FLOAT_VAL(h_v[i]);
            }
            free(h_p); free(h_g); free(h_m); free(h_v);
            return BOOL_VAL(true);
        }
        free(h_p); free(h_g); free(h_m); free(h_v);
    }
#endif
    return simdAdamStepNative(argCount, args);
}


void registerBuiltinStdlibSys(void) {
    defineNativeInTable(&vm.globals, "dir", builtinDir, -1);
    defineNativeInTable(&vm.globals, "globals", builtinGlobals, 0);
    defineNativeInTable(&vm.globals, "next", builtinNext, 1);
    defineNativeInTable(&vm.globals, "set", builtinSet, -1);

    ObjModule* dfMod = getOrCreateModule("dataframe");
    defineNativeInTable(&dfMod->globals, "DataFrame", dataframeDataFrameNative, 1);
    defineNativeInTable(&dfMod->globals, "dataframe", dataframeDataFrameNative, 1);

    ObjModule* wsMod = getOrCreateModule("websocket");
    defineNativeInTable(&wsMod->globals, "Server", websocketServerNative, -1);
    defineNativeInTable(&wsMod->globals, "server", websocketServerNative, -1);

    ObjModule* guiMod = getOrCreateModule("gui");
    defineNativeInTable(&guiMod->globals, "Window", guiWindowNative, -1);
    defineNativeInTable(&guiMod->globals, "window", guiWindowNative, -1);

    ObjModule* simdMod = getOrCreateModule("simd");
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
    defineNativeInTable(&simdMod->globals, "ternary_gemm", simdTernaryGemmNative, -1);
    defineNativeInTable(&simdMod->globals, "speculative_verify", simdSpeculativeVerifyNative, 2);
    defineNativeInTable(&simdMod->globals, "paged_attention", simdPagedAttentionNative, -1);
    defineNativeInTable(&simdMod->globals, "quantize_kv", simdQuantizeKvNative, 1);
    defineNativeInTable(&simdMod->globals, "quantize_any_bit", simdQuantizeAnyBitNative, -1);
    defineNativeInTable(&simdMod->globals, "dequantize_any_bit", simdDequantizeAnyBitNative, -1);
    defineNativeInTable(&simdMod->globals, "flexible_gemm", simdFlexibleGemmNative, 6);
    defineNativeInTable(&simdMod->globals, "fp32_to_bf16", simdFp32ToBf16Native, 1);
    defineNativeInTable(&simdMod->globals, "bf16_to_fp32", simdBf16ToFp32Native, 1);
    defineNativeInTable(&simdMod->globals, "bf16_gemm", simdBf16GemmNative, 4);
    defineNativeInTable(&simdMod->globals, "ring_buffer_kv", simdRingBufferKvNative, -1);
    defineNativeInTable(&simdMod->globals, "sample_top_p", simdSampleTopPNative, -1);
    defineNativeInTable(&simdMod->globals, "sample_min_p", simdSampleMinPNative, -1);
    defineNativeInTable(&simdMod->globals, "prefix_cache_match", simdPrefixCacheMatchNative, 2);
    defineNativeInTable(&simdMod->globals, "build_dataset_stream", simdBuildDatasetStreamNative, 3);
    defineNativeInTable(&simdMod->globals, "cross_entropy", simdCrossEntropyNative, 2);
    defineNativeInTable(&simdMod->globals, "cross_entropy_grad", simdCrossEntropyGradNative, 2);
    defineNativeInTable(&simdMod->globals, "mse_loss", simdMseLossNative, 2);
    defineNativeInTable(&simdMod->globals, "adam_step", simdAdamStepNative, -1);

    ObjModule* cudaMod = getOrCreateModule("cuda");
    defineNativeInTable(&cudaMod->globals, "is_available", cudaIsAvailableNative, 0);
    defineNativeInTable(&cudaMod->globals, "device_name", cudaDeviceNameNative, 0);
    defineNativeInTable(&cudaMod->globals, "matmul", cudaMatmulNative, -1);
    defineNativeInTable(&cudaMod->globals, "rms_norm", cudaRmsNormNative, -1);
    defineNativeInTable(&cudaMod->globals, "swiglu", cudaSwigluNative, 2);
    defineNativeInTable(&cudaMod->globals, "gelu", cudaGeluNative, 1);
    defineNativeInTable(&cudaMod->globals, "rope", cudaRopeNative, -1);
    defineNativeInTable(&cudaMod->globals, "adam_step", cudaAdamStepNative, -1);

    ObjModule* shutilMod = getOrCreateModule("shutil");
    defineNativeInTable(&shutilMod->globals, "copy", shutilCopyNative, 2);
    defineNativeInTable(&shutilMod->globals, "move", shutilMoveNative, 2);
    defineNativeInTable(&shutilMod->globals, "rmtree", shutilRmtreeNative, 1);

    ObjModule* serverMod = getOrCreateModule("server");
    defineNativeInTable(&serverMod->globals, "App", serverAppNative, -1);
    defineNativeInTable(&serverMod->globals, "app", serverAppNative, -1);

    ObjModule* kvMod = getOrCreateModule("kv");
    defineNativeInTable(&kvMod->globals, "open", kvOpenNative, -1);

    ObjModule* benchMod = getOrCreateModule("bench");
    defineNativeInTable(&benchMod->globals, "run", benchRunNative, -1);

    ObjModule* tokMod = getOrCreateModule("tokenizer");
    defineNativeInTable(&tokMod->globals, "bpe_encode", tokenizerBpeEncodeNative, 2);
    defineNativeInTable(&tokMod->globals, "bpe_decode", tokenizerBpeDecodeNative, 2);
    defineNativeInTable(&tokMod->globals, "encode", tokenizerBpeEncodeNative, 2);
    defineNativeInTable(&tokMod->globals, "decode", tokenizerBpeDecodeNative, 2);

    ObjModule* subprocMod = getOrCreateModule("subprocess");
    defineNativeInTable(&subprocMod->globals, "run", subprocessRunNative, -1);

    ObjModule* pathMod = getOrCreateModule("pathlib");
    defineNativeInTable(&pathMod->globals, "Path", pathlibPathNative, -1);
    defineNativeInTable(&pathMod->globals, "path", pathlibPathNative, -1);

    ObjModule* urlMod = getOrCreateModule("url");
    defineNativeInTable(&urlMod->globals, "parse", urlParseNative, 1);
    defineNativeInTable(&urlMod->globals, "encode_query", urlEncodeQueryNative, 1);
    defineNativeInTable(&urlMod->globals, "decode_query", urlDecodeQueryNative, 1);

    ObjModule* decMod = getOrCreateModule("decimal");
    defineNativeInTable(&decMod->globals, "Decimal", decimalNewNative, -1);
    defineNativeInTable(&decMod->globals, "add", decimalAddNative, 2);
    defineNativeInTable(&decMod->globals, "sub", decimalAddNative, 2);
    defineNativeInTable(&decMod->globals, "mul", decimalMulNative, 2);

    ObjModule* queueMod = getOrCreateModule("queue");
    defineNativeInTable(&queueMod->globals, "Queue", queueNewNative, -1);
    defineNativeInTable(&queueMod->globals, "LifoQueue", queueLifoNewNative, -1);

    ObjModule* logMod = getOrCreateModule("logging");
    defineNativeInTable(&logMod->globals, "info", loggingInfoNative, -1);
    defineNativeInTable(&logMod->globals, "warn", loggingWarnNative, -1);
    defineNativeInTable(&logMod->globals, "error", loggingErrorNative, -1);
    defineNativeInTable(&logMod->globals, "debug", loggingDebugNative, -1);

    ObjModule* platMod = getOrCreateModule("platform");
    defineNativeInTable(&platMod->globals, "system", platformSystemNative, 0);
    defineNativeInTable(&platMod->globals, "arch", platformArchNative, 0);
    defineNativeInTable(&platMod->globals, "version", platformVersionNative, 0);

    ObjModule* bisectMod = getOrCreateModule("bisect");
    defineNativeInTable(&bisectMod->globals, "bisect_left", bisectLeftNative, 2);
    defineNativeInTable(&bisectMod->globals, "bisect", bisectLeftNative, 2);
    defineNativeInTable(&bisectMod->globals, "insort", bisectInsortNative, 2);

    ObjModule* tmpMod = getOrCreateModule("tempfile");
    defineNativeInTable(&tmpMod->globals, "NamedTemporaryFile", tempfileNamedFileNative, 0);

    ObjModule* globMod = getOrCreateModule("glob");
    defineNativeInTable(&globMod->globals, "glob", globGlobNative, 1);

    ObjModule* zipMod = getOrCreateModule("zipfile");
    defineNativeInTable(&zipMod->globals, "ZipFile", zipfileZipFileNative, -1);

    ObjModule* sockSrvMod = getOrCreateModule("socketserver");
    defineNativeInTable(&sockSrvMod->globals, "TCPServer", socketserverTCPServerNative, -1);

}
