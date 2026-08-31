#include "rudy/vectordb.h"
#include "rudy/memory.h"
#include "rudy/object.h"
#include "rudy/value.h"
#include "rudy/vm.h"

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
// Math & Distance Metrics
// =============================================================================

float vectorDotProduct(const float* a, const float* b, int dim) {
    float dot = 0.0f;
    for (int i = 0; i < dim; i++) {
        dot += a[i] * b[i];
    }
    return dot;
}

float vectorCosineSimilarity(const float* a, const float* b, int dim) {
    float dot = 0.0f;
    float normA = 0.0f;
    float normB = 0.0f;
    for (int i = 0; i < dim; i++) {
        dot += a[i] * b[i];
        normA += a[i] * a[i];
        normB += b[i] * b[i];
    }
    if (normA == 0.0f || normB == 0.0f) return 0.0f;
    return dot / (sqrtf(normA) * sqrtf(normB));
}

float vectorEuclideanDistance(const float* a, const float* b, int dim) {
    float sumSq = 0.0f;
    for (int i = 0; i < dim; i++) {
        float diff = a[i] - b[i];
        sumSq += diff * diff;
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
// Top-K Nearest Neighbor Search
// =============================================================================

typedef struct {
    int index;
    float score;
} SearchHit;

static int compareHitsDesc(const void* a, const void* b) {
    float diff = ((const SearchHit*)b)->score - ((const SearchHit*)a)->score;
    return (diff > 0.0f) ? 1 : ((diff < 0.0f) ? -1 : 0);
}

static int compareHitsAsc(const void* a, const void* b) {
    float diff = ((const SearchHit*)a)->score - ((const SearchHit*)b)->score;
    return (diff > 0.0f) ? 1 : ((diff < 0.0f) ? -1 : 0);
}

Value vectorCollectionSearch(VectorCollection* col, const float* query, int topK) {
    if (!col || !query || col->count == 0 || topK <= 0) {
        return OBJ_VAL(newList());
    }

    bool isEuclidean = (strcmp(col->metric, "euclidean") == 0);
    bool isDot = (strcmp(col->metric, "dot") == 0);

    SearchHit* hits = (SearchHit*)malloc(sizeof(SearchHit) * col->count);
    if (!hits) return OBJ_VAL(newList());

    for (int i = 0; i < col->count; i++) {
        hits[i].index = i;
        if (isEuclidean) {
            hits[i].score = vectorEuclideanDistance(query, col->records[i].vector, col->dimension);
        } else if (isDot) {
            hits[i].score = vectorDotProduct(query, col->records[i].vector, col->dimension);
        } else {
            hits[i].score = vectorCosineSimilarity(query, col->records[i].vector, col->dimension);
        }
    }

    if (isEuclidean) {
        qsort(hits, col->count, sizeof(SearchHit), compareHitsAsc);
    } else {
        qsort(hits, col->count, sizeof(SearchHit), compareHitsDesc);
    }

    int resultCount = topK < col->count ? topK : col->count;
    ObjList* resultList = newList();
    push(OBJ_VAL(resultList));

    for (int i = 0; i < resultCount; i++) {
        int idx = hits[i].index;
        ObjDict* hitDict = newDict();
        push(OBJ_VAL(hitDict));

        dictSet(hitDict, OBJ_VAL(copyString("id", 2)), OBJ_VAL(copyString(col->records[idx].id, (int)strlen(col->records[idx].id))));
        dictSet(hitDict, OBJ_VAL(copyString("score", 5)), FLOAT_VAL((double)hits[i].score));
        dictSet(hitDict, OBJ_VAL(copyString("metadata", 8)), col->records[idx].metadata);

        writeValueArray(&resultList->items, OBJ_VAL(hitDict));
        pop(); // hitDict
    }

    free(hits);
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
