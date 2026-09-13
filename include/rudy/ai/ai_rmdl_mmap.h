#ifndef RUDY_AI_RMDL_MMAP_H
#define RUDY_AI_RMDL_MMAP_H

#include "rudy/common.h"
#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * 1. Cross-Platform Zero-Copy Memory Mapping (NVMe SSD / Direct I/O)
 * ============================================================================ */

typedef struct {
    char filepath[512];
    void* addr;
    size_t size;
#ifdef _WIN32
    void* hFile;
    void* hMapping;
#else
    int fd;
#endif
    bool isMmap;
} RmdlMmapFile;

RmdlMmapFile* rmdlMmapOpen(const char* filepath);
void rmdlMmapClose(RmdlMmapFile* mf);
void rmdlMmapPrefetch(RmdlMmapFile* mf, size_t offset, size_t length);
void rmdlMmapPrefetchRange(RmdlMmapFile* mf, size_t offset, size_t length);
bool rmdlMmapLockCore(RmdlMmapFile* mf, size_t offset, size_t length);

/* ============================================================================
 * 2. Active Neuron Dynamic LRU Cache ("LLM in a Flash" Window in RAM)
 * ============================================================================ */

typedef struct {
    int32_t layerIdx;
    int32_t blockIdx;
    uint32_t lastUsedToken;
    uint8_t* data;
    bool isValid;
} RmdlNeuronCacheEntry;

typedef struct {
    int32_t capacityBlocks;
    int32_t blockBytes;
    int32_t count;
    uint32_t currentToken;
    int64_t hits;
    int64_t misses;
    RmdlNeuronCacheEntry* entries;
    uint8_t* memoryPool;
} RmdlNeuronCache;

RmdlNeuronCache* rmdlNeuronCacheCreate(int32_t capacityBlocks, int32_t blockBytes);
void rmdlNeuronCacheFree(RmdlNeuronCache* cache);
const uint8_t* rmdlNeuronCacheGetOrInsert(RmdlNeuronCache* cache, int32_t layer, int32_t block, const void* srcData);
void rmdlNeuronCacheStats(const RmdlNeuronCache* cache, int64_t* outHits, int64_t* outMisses, double* outHitRate);

#ifdef __cplusplus
}
#endif

#endif /* RUDY_AI_RMDL_MMAP_H */
