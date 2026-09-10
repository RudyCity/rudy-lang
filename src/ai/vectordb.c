#include "rudy/ai/vectordb.h"
#include "rudy/core/memory.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

void initVectorDbSubsystem(void) {
    // Initialization hook
}

void freeVectorDbSubsystem(void) {
    // Cleanup hook
}

// =============================================================================
// Optimized Math & Distance Metrics (4-Way SIMD / ILP Unrolled)
// =============================================================================

float vectorDotProduct(const float* a, const float* b, int dim) {
    float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f, dot3 = 0.0f;
    int i = 0;
    int limit = dim - 3;
    for (; i < limit; i += 4) {
        dot0 += a[i]     * b[i];
        dot1 += a[i + 1] * b[i + 1];
        dot2 += a[i + 2] * b[i + 2];
        dot3 += a[i + 3] * b[i + 3];
    }
    float dot = (dot0 + dot1) + (dot2 + dot3);
    for (; i < dim; i++) {
        dot += a[i] * b[i];
    }
    return dot;
}

float vectorCosineSimilarity(const float* a, const float* b, int dim) {
    float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f, dot3 = 0.0f;
    float normA0 = 0.0f, normA1 = 0.0f, normA2 = 0.0f, normA3 = 0.0f;
    float normB0 = 0.0f, normB1 = 0.0f, normB2 = 0.0f, normB3 = 0.0f;
    int i = 0;
    int limit = dim - 3;
    for (; i < limit; i += 4) {
        float a0 = a[i],     b0 = b[i];
        float a1 = a[i + 1], b1 = b[i + 1];
        float a2 = a[i + 2], b2 = b[i + 2];
        float a3 = a[i + 3], b3 = b[i + 3];

        dot0 += a0 * b0;   normA0 += a0 * a0;   normB0 += b0 * b0;
        dot1 += a1 * b1;   normA1 += a1 * a1;   normB1 += b1 * b1;
        dot2 += a2 * b2;   normA2 += a2 * a2;   normB2 += b2 * b2;
        dot3 += a3 * b3;   normA3 += a3 * a3;   normB3 += b3 * b3;
    }
    float dot = (dot0 + dot1) + (dot2 + dot3);
    float normA = (normA0 + normA1) + (normA2 + normA3);
    float normB = (normB0 + normB1) + (normB2 + normB3);
    for (; i < dim; i++) {
        float ai = a[i], bi = b[i];
        dot += ai * bi;
        normA += ai * ai;
        normB += bi * bi;
    }
    if (normA == 0.0f || normB == 0.0f) return 0.0f;
    return dot / (sqrtf(normA) * sqrtf(normB));
}

float vectorEuclideanDistance(const float* a, const float* b, int dim) {
    float diff0 = 0.0f, diff1 = 0.0f, diff2 = 0.0f, diff3 = 0.0f;
    int i = 0;
    int limit = dim - 3;
    for (; i < limit; i += 4) {
        float d0 = a[i]     - b[i];
        float d1 = a[i + 1] - b[i + 1];
        float d2 = a[i + 2] - b[i + 2];
        float d3 = a[i + 3] - b[i + 3];
        diff0 += d0 * d0;
        diff1 += d1 * d1;
        diff2 += d2 * d2;
        diff3 += d3 * d3;
    }
    float sumSq = (diff0 + diff1) + (diff2 + diff3);
    for (; i < dim; i++) {
        float d = a[i] - b[i];
        sumSq += d * d;
    }
    return sqrtf(sumSq);
}

// =============================================================================
// Collection Lifecycle & Management
// =============================================================================

VectorCollection* vectorCollectionNew(const char* name, int dimension, const char* metric) {
    VectorCollection* col = (VectorCollection*)malloc(sizeof(VectorCollection));
    if (!col) return NULL;

    strncpy(col->name, name ? name : "default", sizeof(col->name) - 1);
    col->name[sizeof(col->name) - 1] = '\0';

    col->dimension = dimension > 0 ? dimension : 128;

    if (metric && (strcmp(metric, "euclidean") == 0 || strcmp(metric, "dot") == 0)) {
        strncpy(col->metric, metric, sizeof(col->metric) - 1);
    } else {
        strncpy(col->metric, "cosine", sizeof(col->metric) - 1);
    }
    col->metric[sizeof(col->metric) - 1] = '\0';

    col->capacity = 16;
    col->count = 0;
    col->records = (VectorRecord*)malloc(sizeof(VectorRecord) * col->capacity);
    return col;
}

void vectorCollectionFree(VectorCollection* col) {
    if (!col) return;
    if (col->records) {
        for (int i = 0; i < col->count; i++) {
            if (col->records[i].vector) {
                free(col->records[i].vector);
            }
        }
        free(col->records);
    }
    free(col);
}

bool vectorCollectionInsert(VectorCollection* col, const char* id, const float* vector, Value metadata) {
    if (!col || !id || !vector) return false;

    if (col->count >= col->capacity) {
        int newCap = col->capacity * 2;
        VectorRecord* newRecords = (VectorRecord*)realloc(col->records, sizeof(VectorRecord) * newCap);
        if (!newRecords) return false;
        col->records = newRecords;
        col->capacity = newCap;
    }

    VectorRecord* rec = &col->records[col->count];
    strncpy(rec->id, id, sizeof(rec->id) - 1);
    rec->id[sizeof(rec->id) - 1] = '\0';

    rec->vector = (float*)malloc(sizeof(float) * col->dimension);
    if (!rec->vector) return false;
    memcpy(rec->vector, vector, sizeof(float) * col->dimension);

    rec->metadata = metadata;
    col->count++;
    return true;
}

// =============================================================================
// Top-K Nearest Neighbor Search (Heap-Based O(N log K))
// =============================================================================

typedef struct {
    int index;
    float score;
} HeapNode;

static void heapSiftDown(HeapNode* heap, int count, int i, bool isMinHeap) {
    while (true) {
        int left = 2 * i + 1;
        int right = 2 * i + 2;
        int target = i;

        if (isMinHeap) {
            if (left < count && heap[left].score < heap[target].score) target = left;
            if (right < count && heap[right].score < heap[target].score) target = right;
        } else {
            if (left < count && heap[left].score > heap[target].score) target = left;
            if (right < count && heap[right].score > heap[target].score) target = right;
        }

        if (target != i) {
            HeapNode temp = heap[i];
            heap[i] = heap[target];
            heap[target] = temp;
            i = target;
        } else {
            break;
        }
    }
}

static int compareHitsDesc(const void* a, const void* b) {
    float diff = ((const HeapNode*)b)->score - ((const HeapNode*)a)->score;
    return (diff > 0.0f) ? 1 : ((diff < 0.0f) ? -1 : 0);
}

static int compareHitsAsc(const void* a, const void* b) {
    float diff = ((const HeapNode*)a)->score - ((const HeapNode*)b)->score;
    return (diff > 0.0f) ? 1 : ((diff < 0.0f) ? -1 : 0);
}

Value vectorCollectionSearch(VectorCollection* col, const float* query, int topK) {
    if (!col || !query || col->count == 0 || topK <= 0) {
        return OBJ_VAL(newList());
    }

    bool isEuclidean = (strcmp(col->metric, "euclidean") == 0);
    bool isDot = (strcmp(col->metric, "dot") == 0);
    int k = topK < col->count ? topK : col->count;

    HeapNode* heap = (HeapNode*)malloc(sizeof(HeapNode) * k);
    if (!heap) return OBJ_VAL(newList());

    int heapCount = 0;
    bool isMinHeap = !isEuclidean; // For Cosine/Dot we maintain Min-Heap so root has lowest score of Top-K

    for (int i = 0; i < col->count; i++) {
        float score = 0.0f;
        if (isEuclidean) {
            score = vectorEuclideanDistance(query, col->records[i].vector, col->dimension);
        } else if (isDot) {
            score = vectorDotProduct(query, col->records[i].vector, col->dimension);
        } else {
            score = vectorCosineSimilarity(query, col->records[i].vector, col->dimension);
        }

        if (heapCount < k) {
            heap[heapCount].index = i;
            heap[heapCount].score = score;
            heapCount++;
            if (heapCount == k) {
                for (int p = (k / 2) - 1; p >= 0; p--) {
                    heapSiftDown(heap, k, p, isMinHeap);
                }
            }
        } else {
            if (isMinHeap) {
                if (score > heap[0].score) {
                    heap[0].index = i;
                    heap[0].score = score;
                    heapSiftDown(heap, k, 0, true);
                }
            } else {
                if (score < heap[0].score) {
                    heap[0].index = i;
                    heap[0].score = score;
                    heapSiftDown(heap, k, 0, false);
                }
            }
        }
    }

    if (isEuclidean) {
        qsort(heap, heapCount, sizeof(HeapNode), compareHitsAsc);
    } else {
        qsort(heap, heapCount, sizeof(HeapNode), compareHitsDesc);
    }

    ObjList* resultList = newList();
    push(OBJ_VAL(resultList));

    for (int i = 0; i < heapCount; i++) {
        int idx = heap[i].index;
        ObjDict* hitDict = newDict();
        push(OBJ_VAL(hitDict));

        dictSet(hitDict, OBJ_VAL(copyString("id", 2)), OBJ_VAL(copyString(col->records[idx].id, (int)strlen(col->records[idx].id))));
        dictSet(hitDict, OBJ_VAL(copyString("score", 5)), FLOAT_VAL((double)heap[i].score));
        dictSet(hitDict, OBJ_VAL(copyString("metadata", 8)), col->records[idx].metadata);

        writeValueArray(&resultList->items, OBJ_VAL(hitDict));
        pop(); // hitDict
    }

    free(heap);
    return pop(); // resultList
}

// =============================================================================
// Disk Persistence (Save / Load)
// =============================================================================

bool vectorCollectionSave(VectorCollection* col, const char* filePath) {
    if (!col || !filePath) return false;
    FILE* f = fopen(filePath, "wb");
    if (!f) return false;

    // Header: Magic "RDYV", Dim, Count, Metric
    fwrite("RDYV", 1, 4, f);
    fwrite(&col->dimension, sizeof(int), 1, f);
    fwrite(&col->count, sizeof(int), 1, f);
    fwrite(col->metric, 1, 16, f);

    for (int i = 0; i < col->count; i++) {
        fwrite(col->records[i].id, 1, 64, f);
        fwrite(col->records[i].vector, sizeof(float), col->dimension, f);
    }

    fclose(f);
    return true;
}

VectorCollection* vectorCollectionLoad(const char* filePath) {
    if (!filePath) return NULL;
    FILE* f = fopen(filePath, "rb");
    if (!f) return NULL;

    char magic[4];
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "RDYV", 4) != 0) {
        fclose(f);
        return NULL;
    }

    int dim = 0, count = 0;
    char metric[16];
    if (fread(&dim, sizeof(int), 1, f) != 1 ||
        fread(&count, sizeof(int), 1, f) != 1 ||
        fread(metric, 1, 16, f) != 16) {
        fclose(f);
        return NULL;
    }

    VectorCollection* col = vectorCollectionNew("loaded", dim, metric);
    if (!col) { fclose(f); return NULL; }

    for (int i = 0; i < count; i++) {
        char id[64];
        float* vec = (float*)malloc(sizeof(float) * dim);
        if (fread(id, 1, 64, f) == 64 && fread(vec, sizeof(float), dim, f) == (size_t)dim) {
            vectorCollectionInsert(col, id, vec, NONE_VAL);
        }
        free(vec);
    }

    fclose(f);
    return col;
}

// =============================================================================
// VectorDb Module Factory
// =============================================================================

Value createVectorDbModule(void) {
    ObjDict* mod = newDict();
    push(OBJ_VAL(mod));

    dictSet(mod, OBJ_VAL(copyString("name", 4)), OBJ_VAL(copyString("vectordb", 8)));
    dictSet(mod, OBJ_VAL(copyString("version", 7)), OBJ_VAL(copyString("1.0.0", 5)));

    return pop();
}
