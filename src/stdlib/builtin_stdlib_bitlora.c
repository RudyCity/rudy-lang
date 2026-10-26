#include "rudy/stdlib/builtin_stdlib_bitlora.h"
#include "rudy/stdlib/builtin_internal.h"
#include "rudy/ai/ai_lora_svd.h"
#include "rudy/core/memory.h"
#include "rudy/core/object.h"
#include "rudy/core/table.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef _OPENMP
#include <omp.h>
#endif

/* Fast BF16 to FP32 conversion via IEEE-754 bit shift */
static inline float bf16ToFloat(uint16_t b) {
    union {
        uint32_t u;
        float f;
    } pun;
    pun.u = (uint32_t)b << 16;
    return pun.f;
}

/**
 * simd.quantize_bitlora(raw_bf16_bytes, rows, cols, rank=16) -> dict
 * Computes optimal BitNet gamma, ternary packing (2-bit), and rank-r SVD adapter.
 */
static Value simdQuantizeBitloraNative(int argCount, Value* args) {
    if (argCount < 3 || !IS_STRING(args[0]) || !IS_INT(args[1]) || !IS_INT(args[2])) {
        runtimeError("simd.quantize_bitlora requires (bytes, rows, cols, [rank]).");
        return NONE_VAL;
    }

    ObjString* rawStr = AS_STRING(args[0]);
    int rows = (int)AS_INT(args[1]);
    int cols = (int)AS_INT(args[2]);
    int rank = (argCount >= 4 && IS_INT(args[3])) ? (int)AS_INT(args[3]) : 16;
    if (rank <= 0) rank = 16;

    size_t totalElements = (size_t)rows * (size_t)cols;
    if (totalElements == 0) return NONE_VAL;

    size_t minBytes = totalElements * 2; /* 2 bytes per BF16 */
    if ((size_t)rawStr->length < minBytes) {
        runtimeError("simd.quantize_bitlora: input buffer too small for specified shape.");
        return NONE_VAL;
    }

    /* 1. Allocate FP32 buffer and unpack BF16 */
    float* W = (float*)malloc(totalElements * sizeof(float));
    if (!W) return NONE_VAL;

    const uint16_t* srcBf16 = (const uint16_t*)objStringChars(rawStr);
    int r;
    #pragma omp parallel for
    for (r = 0; r < rows; r++) {
        size_t rowOffset = (size_t)r * (size_t)cols;
        int c;
        for (c = 0; c < cols; c++) {
            W[rowOffset + c] = bf16ToFloat(srcBf16[rowOffset + c]);
        }
    }

    /* 2. Compute BitNet optimal scale: gamma = mean(|W|) */
    double absSum = 0.0;
    #pragma omp parallel for reduction(+:absSum)
    for (r = 0; r < rows; r++) {
        size_t rowOffset = (size_t)r * (size_t)cols;
        double rowSum = 0.0;
        int c;
        for (c = 0; c < cols; c++) {
            rowSum += (double)fabsf(W[rowOffset + c]);
        }
        absSum += rowSum;
    }
    float gamma = (totalElements > 0) ? (float)(absSum / (double)totalElements) : 1.0f;
    if (gamma < 1e-8f) gamma = 1e-8f;
    float invGamma = 1.0f / gamma;

    /* 3. Ternary quantization {-1, 0, 1} and 2-bit packing (4 trits/byte) */
    int row_bytes = (cols + 3) / 4;
    size_t packedSize = (size_t)rows * (size_t)row_bytes;
    unsigned char* packedBuf = (unsigned char*)calloc(packedSize, 1);
    float* E = (float*)malloc(totalElements * sizeof(float));
    if (!packedBuf || !E) {
        if (W) free(W);
        if (packedBuf) free(packedBuf);
        if (E) free(E);
        return NONE_VAL;
    }

    int64_t zeroCount = 0;
    #pragma omp parallel for reduction(+:zeroCount)
    for (r = 0; r < rows; r++) {
        size_t rowOffset = (size_t)r * (size_t)cols;
        unsigned char* pRow = packedBuf + (size_t)r * (size_t)row_bytes;
        int64_t localZeros = 0;
        int b;
        for (b = 0; b < row_bytes; b++) {
            unsigned char byteVal = 0;
            int shift;
            for (shift = 0; shift < 4; shift++) {
                int c = b * 4 + shift;
                if (c < cols) {
                    size_t idx = rowOffset + c;
                    float val = W[idx];
                    float scaled = val * invGamma;
                    int q = (scaled > 0.5f) ? 1 : ((scaled < -0.5f) ? -1 : 0);
                    if (q == 0) localZeros++;
                    unsigned char code = (q == 1) ? 1 : ((q == -1) ? 2 : 0);
                    byteVal |= (unsigned char)(code << (shift * 2));
                    E[idx] = val - (float)q * gamma;
                }
            }
            pRow[b] = byteVal;
        }
        zeroCount += localZeros;
    }

    /* 4. Truncated SVD for rank-r LoRA residual adapter: E ≈ B * A */
    float* outB = (float*)malloc((size_t)rows * (size_t)rank * sizeof(float));
    float* outA = (float*)malloc((size_t)rank * (size_t)cols * sizeof(float));
    if (!outB || !outA) {
        free(W); free(E); free(packedBuf);
        if (outB) free(outB);
        if (outA) free(outA);
        return NONE_VAL;
    }

    rmdlTruncatedSvd(E, rows, cols, rank, outB, outA);

    /* 5. Construct return dictionary safely with GC protection */
    ObjDict* res = newDict();
    push(OBJ_VAL(res));

    dictSetByCString(res, "gamma", FLOAT_VAL((double)gamma));
    dictSetByCString(res, "sparsity", FLOAT_VAL((double)zeroCount * 100.0 / (double)totalElements));
    dictSetByCString(res, "rank", INT_VAL(rank));
    dictSetByCString(res, "rows", INT_VAL(rows));
    dictSetByCString(res, "cols", INT_VAL(cols));

    ObjString* packedStr = copyString((const char*)packedBuf, (int)packedSize);
    push(OBJ_VAL(packedStr));
    dictSetByCString(res, "packed", OBJ_VAL(packedStr));
    pop();

    ObjString* loraAStr = copyString((const char*)outA, (int)((size_t)rank * cols * sizeof(float)));
    push(OBJ_VAL(loraAStr));
    dictSetByCString(res, "lora_a", OBJ_VAL(loraAStr));
    pop();

    ObjString* loraBStr = copyString((const char*)outB, (int)((size_t)rows * rank * sizeof(float)));
    push(OBJ_VAL(loraBStr));
    dictSetByCString(res, "lora_b", OBJ_VAL(loraBStr));
    pop();

    pop(); /* pop res */

    free(W);
    free(E);
    free(packedBuf);
    free(outA);
    free(outB);

    return OBJ_VAL(res);
}

/**
 * simd.ternary_gemm_2bit(x, w, M, K, gamma=1.0) -> list[float]
 * High-performance CPU OpenMP / AVX2 ternary GEMM from 2-bit packed binary weights.
 */
static Value simdTernaryGemm2BitNative(int argCount, Value* args) {
    if (argCount < 4 || !IS_LIST(args[0]) || (!IS_STRING(args[1]) && !IS_LIST(args[1])) ||
        !IS_INT(args[2]) || !IS_INT(args[3])) {
        runtimeError("simd.ternary_gemm_2bit requires (x_list, w_bytes_or_list, M, K, [gamma]).");
        return OBJ_VAL(newList());
    }

    ObjList* xList = AS_LIST(args[0]);
    int M = (int)AS_INT(args[2]);
    int K = (int)AS_INT(args[3]);
    float gamma = (argCount >= 5 && IS_NUMBER(args[4])) ? (float)AS_NUMBER(args[4]) : 1.0f;

    if (xList->items.count < K || M <= 0 || K <= 0) {
        return OBJ_VAL(newListWithCapacity(M > 0 ? M : 0));
    }

    /* Unpack input vector x to contiguous C float array */
    float* h_x = (float*)malloc((size_t)K * sizeof(float));
    if (!h_x) return OBJ_VAL(newList());
    int j;
    for (j = 0; j < K; j++) {
        h_x[j] = (float)(IS_NUMBER(xList->items.values[j]) ? AS_NUMBER(xList->items.values[j]) : 0.0);
    }

    int row_bytes = (K + 3) / 4;
    size_t total_w_bytes = (size_t)M * (size_t)row_bytes;

    const unsigned char* pWeights = NULL;
    unsigned char* tempW = NULL;

    if (IS_STRING(args[1])) {
        ObjString* strW = AS_STRING(args[1]);
        if ((size_t)strW->length < total_w_bytes) {
            free(h_x);
            return OBJ_VAL(newListWithCapacity(M));
        }
        pWeights = (const unsigned char*)objStringChars(strW);
    } else {
        ObjList* listW = AS_LIST(args[1]);
        if ((size_t)listW->items.count < total_w_bytes) {
            free(h_x);
            return OBJ_VAL(newListWithCapacity(M));
        }
        tempW = (unsigned char*)malloc(total_w_bytes);
        if (!tempW) { free(h_x); return OBJ_VAL(newList()); }
        size_t idx;
        for (idx = 0; idx < total_w_bytes; idx++) {
            tempW[idx] = (unsigned char)(IS_INT(listW->items.values[idx]) ? (AS_INT(listW->items.values[idx]) & 0xFF) : 0);
        }
        pWeights = tempW;
    }

    float* h_out = (float*)malloc((size_t)M * sizeof(float));
    if (!h_out) {
        free(h_x);
        if (tempW) free(tempW);
        return OBJ_VAL(newList());
    }

    int i;
    #pragma omp parallel for
    for (i = 0; i < M; i++) {
        const unsigned char* pRow = pWeights + (size_t)i * (size_t)row_bytes;
        double sum = 0.0;
        int colIdx = 0;
        int b;
        for (b = 0; b < row_bytes && colIdx < K; b++) {
            unsigned char byteVal = pRow[b];
            int s;
            for (s = 0; s < 8 && colIdx < K; s += 2, colIdx++) {
                unsigned char code = (byteVal >> s) & 3;
                if (code == 1) sum += (double)h_x[colIdx];
                else if (code == 2) sum -= (double)h_x[colIdx];
            }
        }
        h_out[i] = (float)(sum * (double)gamma);
    }

    ObjList* res = newListWithCapacity(M);
    push(OBJ_VAL(res));
    for (i = 0; i < M; i++) {
        res->items.values[i] = FLOAT_VAL((double)h_out[i]);
    }
    pop();

    free(h_x);
    free(h_out);
    if (tempW) free(tempW);

    return OBJ_VAL(res);
}

/**
 * simd.bitlora_forward(x, packed_w, lora_a, lora_b, M, K, rank=16, gamma=1.0, scaling=1.0)
 * Evaluates fused base ternary GEMM + rank-r LoRA adapter:
 * y = ternary_gemm(x, W_T) * gamma + (x @ A^T) @ B^T * scaling
 */
static Value simdBitloraForwardNative(int argCount, Value* args) {
    if (argCount < 6 || !IS_LIST(args[0]) || !IS_STRING(args[1]) ||
        !IS_STRING(args[2]) || !IS_STRING(args[3]) || !IS_INT(args[4]) || !IS_INT(args[5])) {
        runtimeError("simd.bitlora_forward requires (x, packed_w, lora_a, lora_b, M, K, [rank], [gamma], [scaling]).");
        return OBJ_VAL(newList());
    }

    ObjList* xList = AS_LIST(args[0]);
    ObjString* strW = AS_STRING(args[1]);
    ObjString* strA = AS_STRING(args[2]);
    ObjString* strB = AS_STRING(args[3]);
    int M = (int)AS_INT(args[4]);
    int K = (int)AS_INT(args[5]);
    int rank = (argCount >= 7 && IS_INT(args[6])) ? (int)AS_INT(args[6]) : 16;
    float gamma = (argCount >= 8 && IS_NUMBER(args[7])) ? (float)AS_NUMBER(args[7]) : 1.0f;
    float scaling = (argCount >= 9 && IS_NUMBER(args[8])) ? (float)AS_NUMBER(args[8]) : 1.0f;

    if (xList->items.count < K || M <= 0 || K <= 0 || rank <= 0) {
        return OBJ_VAL(newListWithCapacity(M > 0 ? M : 0));
    }

    /* Verify buffer lengths */
    int row_bytes = (K + 3) / 4;
    if ((size_t)strW->length < (size_t)M * (size_t)row_bytes ||
        (size_t)strA->length < (size_t)rank * (size_t)K * sizeof(float) ||
        (size_t)strB->length < (size_t)M * (size_t)rank * sizeof(float)) {
        return OBJ_VAL(newListWithCapacity(M));
    }

    float* h_x = (float*)malloc((size_t)K * sizeof(float));
    float* h_out = (float*)malloc((size_t)M * sizeof(float));
    float* mid = (float*)malloc((size_t)rank * sizeof(float));
    if (!h_x || !h_out || !mid) {
        if (h_x) free(h_x);
        if (h_out) free(h_out);
        if (mid) free(mid);
        return OBJ_VAL(newList());
    }

    int j;
    for (j = 0; j < K; j++) {
        h_x[j] = (float)(IS_NUMBER(xList->items.values[j]) ? AS_NUMBER(xList->items.values[j]) : 0.0);
    }

    const unsigned char* pWeights = (const unsigned char*)objStringChars(strW);
    const float* A = (const float*)objStringChars(strA);
    const float* B = (const float*)objStringChars(strB);

    /* 1. LoRA intermediate projection: mid[k] = sum_j(A[k * K + j] * x[j]) */
    int k;
    #pragma omp parallel for
    for (k = 0; k < rank; k++) {
        double sum = 0.0;
        const float* aRow = A + (size_t)k * (size_t)K;
        int c;
        for (c = 0; c < K; c++) {
            sum += (double)aRow[c] * (double)h_x[c];
        }
        mid[k] = (float)sum;
    }

    /* 2. Combined base ternary GEMM + LoRA delta:
          out[i] = gamma * dot(W[i], x) + scaling * dot(B[i], mid) */
    int i;
    #pragma omp parallel for
    for (i = 0; i < M; i++) {
        /* Base ternary path */
        const unsigned char* pRow = pWeights + (size_t)i * (size_t)row_bytes;
        double baseSum = 0.0;
        int colIdx = 0;
        int b;
        for (b = 0; b < row_bytes && colIdx < K; b++) {
            unsigned char byteVal = pRow[b];
            int s;
            for (s = 0; s < 8 && colIdx < K; s += 2, colIdx++) {
                unsigned char code = (byteVal >> s) & 3;
                if (code == 1) baseSum += (double)h_x[colIdx];
                else if (code == 2) baseSum -= (double)h_x[colIdx];
            }
        }

        /* LoRA adapter path: sum_k(B[i * rank + k] * mid[k]) */
        double loraSum = 0.0;
        const float* bRow = B + (size_t)i * (size_t)rank;
        int rk;
        for (rk = 0; rk < rank; rk++) {
            loraSum += (double)bRow[rk] * (double)mid[rk];
        }

        h_out[i] = (float)(baseSum * (double)gamma + loraSum * (double)scaling);
    }

    ObjList* res = newListWithCapacity(M);
    push(OBJ_VAL(res));
    for (i = 0; i < M; i++) {
        res->items.values[i] = FLOAT_VAL((double)h_out[i]);
    }
    pop();

    free(h_x);
    free(h_out);
    free(mid);

    return OBJ_VAL(res);
}

void registerBuiltinStdlibBitlora(ObjModule* simdMod, ObjModule* cudaMod) {
    if (simdMod != NULL) {
        defineNativeInTable(&simdMod->globals, "quantize_bitlora", simdQuantizeBitloraNative, -1);
        defineNativeInTable(&simdMod->globals, "ternary_gemm_2bit", simdTernaryGemm2BitNative, -1);
        defineNativeInTable(&simdMod->globals, "bitlora_forward", simdBitloraForwardNative, -1);
    }

    if (cudaMod != NULL) {
        defineNativeInTable(&cudaMod->globals, "bitlora_forward", simdBitloraForwardNative, -1);
    }
}
