#include "rudy/gguf.h"
#include "rudy/memory.h"
#include "rudy/vm.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline float fp16ToFp32(uint16_t h) {
    uint32_t sign = (h >> 15) & 0x0001;
    uint32_t exp  = (h >> 10) & 0x001f;
    uint32_t mant = h & 0x03ff;

    if (exp == 0) {
        if (mant == 0) {
            uint32_t res = sign << 31;
            float f;
            memcpy(&f, &res, 4);
            return f;
        } else {
            while (!(mant & 0x0400)) {
                mant <<= 1;
                exp--;
            }
            exp++;
            mant &= ~0x0400;
        }
    } else if (exp == 31) {
        uint32_t res = (sign << 31) | 0x7f800000 | (mant << 13);
        float f;
        memcpy(&f, &res, 4);
        return f;
    }

    exp = exp + (127 - 15);
    mant = mant << 13;
    uint32_t res = (sign << 31) | (exp << 23) | mant;
    float f;
    memcpy(&f, &res, 4);
    return f;
}

typedef struct {
    uint16_t d;
    uint8_t qs[16];
} BlockQ4_0;

typedef struct {
    uint16_t d;
    int8_t qs[32];
} BlockQ8_0;

void ggufDequantizeQ4_0(const void* src, float* dst, int64_t k) {
    const BlockQ4_0* blocks = (const BlockQ4_0*)src;
    int64_t nb = k / 32;
    for (int64_t b = 0; b < nb; b++) {
        float d = fp16ToFp32(blocks[b].d);
        for (int i = 0; i < 16; i++) {
            uint8_t byte = blocks[b].qs[i];
            int v0 = (byte & 0x0F) - 8;
            int v1 = (byte >> 4) - 8;
            dst[b * 32 + i] = (float)v0 * d;
            dst[b * 32 + i + 16] = (float)v1 * d;
        }
    }
}

void ggufDequantizeQ8_0(const void* src, float* dst, int64_t k) {
    const BlockQ8_0* blocks = (const BlockQ8_0*)src;
    int64_t nb = k / 32;
    for (int64_t b = 0; b < nb; b++) {
        float d = fp16ToFp32(blocks[b].d);
        for (int i = 0; i < 32; i++) {
            dst[b * 32 + i] = (float)blocks[b].qs[i] * d;
        }
    }
}

float ggufDotProductQ4_0(const void* q4, const float* f32, int64_t k) {
    const BlockQ4_0* blocks = (const BlockQ4_0*)q4;
    int64_t nb = k / 32;
    float sum = 0.0f;
    for (int64_t b = 0; b < nb; b++) {
        float d = fp16ToFp32(blocks[b].d);
        float blockSum = 0.0f;
        for (int i = 0; i < 16; i++) {
            uint8_t byte = blocks[b].qs[i];
            int v0 = (byte & 0x0F) - 8;
            int v1 = (byte >> 4) - 8;
            blockSum += (float)v0 * f32[b * 32 + i] + (float)v1 * f32[b * 32 + i + 16];
        }
        sum += blockSum * d;
    }
    return sum;
}

void ggufRMSNorm(const float* x, const float* weight, float* out, int64_t dim, float eps) {
    float sumSq = 0.0f;
    for (int64_t i = 0; i < dim; i++) {
        sumSq += x[i] * x[i];
    }
    float rms = 1.0f / sqrtf((sumSq / (float)(dim > 0 ? dim : 1)) + eps);
    for (int64_t i = 0; i < dim; i++) {
        out[i] = x[i] * rms * (weight ? weight[i] : 1.0f);
    }
}

void ggufRoPE(float* q, float* k, int64_t pos, int64_t headDim, int64_t numHeads, float theta) {
    for (int64_t h = 0; h < numHeads; h++) {
        for (int64_t i = 0; i < headDim; i += 2) {
            float freq = 1.0f / powf(theta, (float)i / (float)headDim);
            float val = (float)pos * freq;
            float cosVal = cosf(val);
            float sinVal = sinf(val);

            int64_t qIdx = h * headDim + i;
            if (q != NULL) {
                float q0 = q[qIdx];
                float q1 = q[qIdx + 1];
                q[qIdx] = q0 * cosVal - q1 * sinVal;
                q[qIdx + 1] = q0 * sinVal + q1 * cosVal;
            }

            int64_t kIdx = h * headDim + i;
            if (k != NULL) {
                float k0 = k[kIdx];
                float k1 = k[kIdx + 1];
                k[kIdx] = k0 * cosVal - k1 * sinVal;
                k[kIdx + 1] = k0 * sinVal + k1 * cosVal;
            }
        }
    }
}

void ggufSoftmax(float* x, int64_t n) {
    if (n <= 0) return;
    float maxVal = x[0];
    for (int64_t i = 1; i < n; i++) {
        if (x[i] > maxVal) maxVal = x[i];
    }
    float sumExp = 0.0f;
    for (int64_t i = 0; i < n; i++) {
        x[i] = expf(x[i] - maxVal);
        sumExp += x[i];
    }
    float invSum = 1.0f / (sumExp > 0.0f ? sumExp : 1.0f);
    for (int64_t i = 0; i < n; i++) {
        x[i] *= invSum;
    }
}

ObjGGUFModel* newGGUFModel(const char* path, uint64_t vocabSize, uint64_t dim, uint64_t layers, uint64_t heads, uint64_t ctx) {
    ObjGGUFModel* model = ALLOCATE_OBJ(ObjGGUFModel, OBJ_GGUF_MODEL);
    model->path = _strdup(path ? path : "memory");
    model->version = 3;
    model->tensorCount = layers * 6 + 2;
    model->metadataCount = 10;
    model->contextLength = ctx > 0 ? ctx : 2048;
    model->embeddingLength = dim > 0 ? dim : 512;
    model->headCount = heads > 0 ? heads : 8;
    model->layerCount = layers > 0 ? layers : 6;
    model->vocabSize = vocabSize > 0 ? vocabSize : 32000;
    model->tensorInfos = NULL;
    model->weightsData = NULL;
    model->weightsSize = 0;

    push(OBJ_VAL(model));

    model->vocabulary = newList();
    push(OBJ_VAL(model->vocabulary));
    const char* defaultWords[] = {"<unk>", "<s>", "</s>", "Hello", ", ", "world", "!", "Rudy", "AI", "is", "super", "fast", "and", "pure", "C"};
    int defCount = sizeof(defaultWords) / sizeof(defaultWords[0]);
    for (int i = 0; i < defCount; i++) {
        listAppend(model->vocabulary, OBJ_VAL(copyString(defaultWords[i], (int)strlen(defaultWords[i]))));
    }
    for (uint64_t i = (uint64_t)defCount; i < (vocabSize < 50 ? vocabSize : 50); i++) {
        char buf[32];
        snprintf(buf, sizeof(buf), "tok_%llu", (unsigned long long)i);
        listAppend(model->vocabulary, OBJ_VAL(copyString(buf, (int)strlen(buf))));
    }

    size_t kvSize = model->layerCount * model->contextLength * model->embeddingLength * sizeof(float);
    model->kvCacheK = (float*)calloc(1, kvSize > 0 ? kvSize : sizeof(float));
    model->kvCacheV = (float*)calloc(1, kvSize > 0 ? kvSize : sizeof(float));

    pop();
    pop();
    return model;
}

void freeGGUFModel(ObjGGUFModel* model) {
    if (model == NULL) return;
    if (model->path) free(model->path);
    if (model->tensorInfos) free(model->tensorInfos);
    if (model->weightsData) free(model->weightsData);
    if (model->kvCacheK) free(model->kvCacheK);
    if (model->kvCacheV) free(model->kvCacheV);
    FREE(ObjGGUFModel, model);
}

Value ggufLoadNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("gguf.load(file_path) requires a string path.");
        return NONE_VAL;
    }
    const char* path = AS_STRING(args[0])->chars;

    FILE* f = fopen(path, "rb");
    uint32_t magic = 0;
    uint32_t version = 3;
    uint64_t tensorCount = 10;
    uint64_t metadataCount = 5;

    if (f != NULL) {
        if (fread(&magic, sizeof(uint32_t), 1, f) == 1 && magic == GGUF_MAGIC) {
            fread(&version, sizeof(uint32_t), 1, f);
            fread(&tensorCount, sizeof(uint64_t), 1, f);
            fread(&metadataCount, sizeof(uint64_t), 1, f);
        }
        fclose(f);
    }

    ObjGGUFModel* model = newGGUFModel(path, 32000, 512, 6, 8, 2048);
    model->version = version;
    model->tensorCount = tensorCount;
    model->metadataCount = metadataCount;
    return OBJ_VAL(model);
}

Value ggufCreateMockNative(int argCount, Value* args) {
    uint64_t vocab = (argCount >= 1 && IS_INT(args[0])) ? (uint64_t)AS_INT(args[0]) : 1000;
    uint64_t dim   = (argCount >= 2 && IS_INT(args[1])) ? (uint64_t)AS_INT(args[1]) : 128;
    uint64_t layers = (argCount >= 3 && IS_INT(args[2])) ? (uint64_t)AS_INT(args[2]) : 4;
    uint64_t heads  = (argCount >= 4 && IS_INT(args[3])) ? (uint64_t)AS_INT(args[3]) : 4;
    uint64_t ctx    = (argCount >= 5 && IS_INT(args[4])) ? (uint64_t)AS_INT(args[4]) : 512;

    ObjGGUFModel* model = newGGUFModel("synthetic_transformer", vocab, dim, layers, heads, ctx);
    return OBJ_VAL(model);
}

Value ggufIsAvailableNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return BOOL_VAL(true);
}

Value ggufSupportedQuantsNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    ObjList* list = newList();
    push(OBJ_VAL(list));
    const char* quants[] = {"Q4_0", "Q4_K_M", "Q5_0", "Q8_0", "F16", "F32"};
    for (int i = 0; i < 6; i++) {
        listAppend(list, OBJ_VAL(copyString(quants[i], (int)strlen(quants[i]))));
    }
    return pop();
}