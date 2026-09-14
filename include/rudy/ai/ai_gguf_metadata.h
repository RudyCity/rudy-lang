#ifndef RUDY_AI_GGUF_METADATA_H
#define RUDY_AI_GGUF_METADATA_H

#include "rudy/common.h"
#include "rudy/ai/ai_rmdl_vocab.h"
#include <stdio.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/* GGUF Metadata Value Types */
#define GGUF_TYPE_UINT8   0
#define GGUF_TYPE_INT8    1
#define GGUF_TYPE_UINT16  2
#define GGUF_TYPE_INT16   3
#define GGUF_TYPE_UINT32  4
#define GGUF_TYPE_INT32   5
#define GGUF_TYPE_FLOAT32 6
#define GGUF_TYPE_BOOL    7
#define GGUF_TYPE_STRING  8
#define GGUF_TYPE_ARRAY   9
#define GGUF_TYPE_UINT64 10
#define GGUF_TYPE_INT64  11
#define GGUF_TYPE_FLOAT64 12

/* Basic GGUF KV writers */
void writeGgufStr(FILE* f, const char* s);
void writeGgufKvString(FILE* f, const char* key, const char* val);
void writeGgufKvU32(FILE* f, const char* key, uint32_t val);
void writeGgufKvU64(FILE* f, const char* key, uint64_t val);
void writeGgufKvF32(FILE* f, const char* key, float val);
void writeGgufKvI32Array(FILE* f, const char* key, const int32_t* vals, uint64_t count);
void writeGgufKvEmptyStringArray(FILE* f, const char* key);
void writeGgufKvF32ZerosArray(FILE* f, const char* key, uint64_t count);
void writeGgufKvVocabTokens(FILE* f, const char* key, const RmdlVocab* vocab, uint32_t vocabSize);
void writeGgufKvTokenTypeArray(FILE* f, const char* key, const RmdlVocab* vocab, uint32_t count);

/* Companion GGUF discovery and cloning */
bool findCompanionGgufPath(const char* rmdlPath, const char* metaBuf, const char* targetGgufPath, char* outPath, size_t outSz);
bool cloneCompanionMetadata(FILE* fComp, FILE* fOut, uint32_t overrideBlockCount, uint32_t alignment, uint64_t cMetaCount);

/* Standalone metadata generation */
void writeStandaloneGgufMetadata(FILE* fOut, const char* arch, const char* modelName,
                                 uint32_t blockCount, uint32_t contextLength, uint32_t embeddingDim,
                                 uint32_t headCount, uint32_t kvHeads, uint32_t headDim, uint32_t ropeDim,
                                 float ropeTheta, uint32_t ffnDim, uint32_t vocabSize, uint32_t alignment,
                                 const RmdlVocab* vocab, bool isQwen35);

#ifdef __cplusplus
}
#endif

#endif /* RUDY_AI_GGUF_METADATA_H */
