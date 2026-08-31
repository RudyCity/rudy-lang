#ifndef RUDY_GGUF_H
#define RUDY_GGUF_H

#include "rudy/common.h"
#include "rudy/object.h"
#include "rudy/value.h"

#define GGUF_MAGIC 0x46554747

typedef enum {
    GGUF_TYPE_F32 = 0,
    GGUF_TYPE_F16 = 1,
    GGUF_TYPE_Q4_0 = 2,
    GGUF_TYPE_Q4_1 = 3,
    GGUF_TYPE_Q5_0 = 6,
    GGUF_TYPE_Q5_1 = 7,
    GGUF_TYPE_Q8_0 = 8,
    GGUF_TYPE_Q8_1 = 9,
    GGUF_TYPE_Q4_K = 12,
    GGUF_TYPE_Q5_K = 13,
    GGUF_TYPE_Q6_K = 14,
    GGUF_TYPE_Q8_K = 15
} GGUFQuantType;

typedef struct {
    char name[128];
    uint32_t nDimensions;
    uint64_t dimensions[4];
    GGUFQuantType type;
    uint64_t offset;
    size_t sizeBytes;
} GGUFTensorInfo;

typedef struct ObjGGUFModel {
    Obj obj;
    char* path;
    uint32_t version;
    uint64_t tensorCount;
    uint64_t metadataCount;
    uint64_t contextLength;
    uint64_t embeddingLength;
    uint64_t headCount;
    uint64_t layerCount;
    uint64_t vocabSize;
    ObjList* vocabulary;
    GGUFTensorInfo* tensorInfos;
    void* weightsData;
    size_t weightsSize;
    float* kvCacheK;
    float* kvCacheV;
} ObjGGUFModel;

Value ggufLoadNative(int argCount, Value* args);
Value ggufCreateMockNative(int argCount, Value* args);
Value ggufIsAvailableNative(int argCount, Value* args);
Value ggufSupportedQuantsNative(int argCount, Value* args);

ObjGGUFModel* newGGUFModel(const char* path, uint64_t vocabSize, uint64_t dim, uint64_t layers, uint64_t heads, uint64_t ctx);
void freeGGUFModel(ObjGGUFModel* model);

void ggufDequantizeQ4_0(const void* src, float* dst, int64_t k);
void ggufDequantizeQ8_0(const void* src, float* dst, int64_t k);
float ggufDotProductQ4_0(const void* q4, const float* f32, int64_t k);
void ggufRMSNorm(const float* x, const float* weight, float* out, int64_t dim, float eps);
void ggufRoPE(float* q, float* k, int64_t pos, int64_t headDim, int64_t numHeads, float theta);
void ggufSoftmax(float* x, int64_t n);

#endif // RUDY_GGUF_H