#ifndef RUDY_VECTORDB_H
#define RUDY_VECTORDB_H

#include "rudy/common.h"
#include "rudy/core/value.h"
#include <stddef.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

// =============================================================================
// Embedded In-Memory Vector Database with Cosine / Euclidean Similarity
// =============================================================================

typedef struct {
    char id[64];
    float* vector;
    Value metadata;
} VectorRecord;

typedef struct {
    char name[64];
    int dimension;
    char metric[16]; // "cosine", "euclidean", "dot"
    VectorRecord* records;
    int count;
    int capacity;
} VectorCollection;

void initVectorDbSubsystem(void);
void freeVectorDbSubsystem(void);

// Calculate similarity scores
float vectorCosineSimilarity(const float* a, const float* b, int dim);
float vectorEuclideanDistance(const float* a, const float* b, int dim);
float vectorDotProduct(const float* a, const float* b, int dim);

// Collection operations
VectorCollection* vectorCollectionNew(const char* name, int dimension, const char* metric);
void vectorCollectionFree(VectorCollection* col);
bool vectorCollectionInsert(VectorCollection* col, const char* id, const float* vector, Value metadata);
Value vectorCollectionSearch(VectorCollection* col, const float* query, int topK);
bool vectorCollectionSave(VectorCollection* col, const char* filePath);
VectorCollection* vectorCollectionLoad(const char* filePath);

// Factory function returning vectordb module dictionary
Value createVectorDbModule(void);

#ifdef __cplusplus
}
#endif

#endif // RUDY_VECTORDB_H
