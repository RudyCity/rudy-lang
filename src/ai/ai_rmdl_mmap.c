#include "rudy/ai/ai_rmdl_mmap.h"
#include "rudy/core/memory.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#endif

/* ============================================================================
 * 1. Cross-Platform Zero-Copy Memory Mapping
 * ============================================================================ */

/* Closer thunk: VmResourceCloser is void(*)(void*), rmdlMmapClose takes
 * RmdlMmapFile* (calling through the cast type is UB, UBSan-flagged). */
static void closeMmapResource(void* resource) {
    rmdlMmapClose((RmdlMmapFile*)resource);
}
RmdlMmapFile* rmdlMmapOpen(const char* filepath) {
    if (!filepath || strlen(filepath) == 0) return NULL;

    RmdlMmapFile* mf = (RmdlMmapFile*)malloc(sizeof(RmdlMmapFile));
    if (!mf) return NULL;
    memset(mf, 0, sizeof(RmdlMmapFile));
    strncpy(mf->filepath, filepath, sizeof(mf->filepath) - 1);

#ifdef _WIN32
    HANDLE hFile = CreateFileA(filepath, GENERIC_READ, FILE_SHARE_READ, NULL,
                               OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (hFile == INVALID_HANDLE_VALUE) {
        free(mf);
        return NULL;
    }

    LARGE_INTEGER fileSize;
    if (!GetFileSizeEx(hFile, &fileSize)) {
        CloseHandle(hFile);
        free(mf);
        return NULL;
    }
    mf->size = (size_t)fileSize.QuadPart;

    HANDLE hMapping = CreateFileMappingA(hFile, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!hMapping) {
        CloseHandle(hFile);
        free(mf);
        return NULL;
    }

    void* addr = MapViewOfFile(hMapping, FILE_MAP_READ, 0, 0, 0);
    if (!addr) {
        CloseHandle(hMapping);
        CloseHandle(hFile);
        free(mf);
        return NULL;
    }

    mf->hFile = (void*)hFile;
    mf->hMapping = (void*)hMapping;
    mf->addr = addr;
    mf->isMmap = true;
#else
    int fd = open(filepath, O_RDONLY);
    if (fd < 0) {
        free(mf);
        return NULL;
    }

    struct stat st;
    if (fstat(fd, &st) < 0) {
        close(fd);
        free(mf);
        return NULL;
    }
    mf->size = (size_t)st.st_size;

    void* addr = mmap(NULL, mf->size, PROT_READ, MAP_SHARED, fd, 0);
    if (addr == MAP_FAILED) {
        close(fd);
        free(mf);
        return NULL;
    }

    mf->fd = fd;
    mf->addr = addr;
    mf->isMmap = true;
#endif

    /* The handle owns an OS mapping the GC cannot see; register it with
     * the VM so a loader that dies without an explicit rmdlMmapClose
     * (model dict dropped at VM teardown) still gets unmapped by
     * freeVM() through the teardown registry. */
    trackVmResource(mf, closeMmapResource);
    return mf;
}

void rmdlMmapClose(RmdlMmapFile* mf) {
    if (!mf) return;
    /* Explicit close (torch.close_model, loader error paths): drop the
     * teardown-registry node so freeVM() will not close it a second time. */
    untrackVmResource(mf);

#ifdef _WIN32
    if (mf->addr) UnmapViewOfFile(mf->addr);
    if (mf->hMapping) CloseHandle((HANDLE)mf->hMapping);
    if (mf->hFile) CloseHandle((HANDLE)mf->hFile);
#else
    if (mf->addr && mf->addr != MAP_FAILED) munmap(mf->addr, mf->size);
    if (mf->fd >= 0) close(mf->fd);
#endif

    free(mf);
}

void rmdlMmapPrefetch(RmdlMmapFile* mf, size_t offset, size_t length) {
    if (!mf || !mf->addr || offset >= mf->size) return;
    size_t validLen = (offset + length <= mf->size) ? length : (mf->size - offset);
    if (validLen == 0) return;

#ifdef _WIN32
    WIN32_MEMORY_RANGE_ENTRY entry;
    entry.VirtualAddress = (uint8_t*)mf->addr + offset;
    entry.NumberOfBytes = validLen;
    /* PrefetchVirtualMemory is supported on Windows 8 / Server 2012 and later */
    PrefetchVirtualMemory(GetCurrentProcess(), 1, &entry, 0);
#else
#ifdef MADV_WILLNEED
    madvise((uint8_t*)mf->addr + offset, validLen, MADV_WILLNEED);
#endif
#endif
}

void rmdlMmapPrefetchRange(RmdlMmapFile* mf, size_t offset, size_t length) {
    rmdlMmapPrefetch(mf, offset, length);
}

bool rmdlMmapLockCore(RmdlMmapFile* mf, size_t offset, size_t length) {
    if (!mf || !mf->addr || offset >= mf->size) return false;
    size_t validLen = (offset + length <= mf->size) ? length : (mf->size - offset);
    if (validLen == 0) return false;

#ifdef _WIN32
    return VirtualLock((uint8_t*)mf->addr + offset, validLen) != 0;
#else
#if defined(_POSIX_MEMLOCK) || defined(MCL_CURRENT)
    return mlock((uint8_t*)mf->addr + offset, validLen) == 0;
#else
    return false;
#endif
#endif
}

/* ============================================================================
 * 2. Active Neuron Dynamic LRU Cache ("LLM in a Flash" Window in RAM)
 * ============================================================================ */

RmdlNeuronCache* rmdlNeuronCacheCreate(int32_t capacityBlocks, int32_t blockBytes) {
    if (capacityBlocks <= 0) capacityBlocks = 1024;
    if (blockBytes <= 0) blockBytes = 512;

    RmdlNeuronCache* cache = (RmdlNeuronCache*)malloc(sizeof(RmdlNeuronCache));
    if (!cache) return NULL;
    memset(cache, 0, sizeof(RmdlNeuronCache));

    cache->capacityBlocks = capacityBlocks;
    cache->blockBytes = blockBytes;
    cache->currentToken = 0;
    cache->hits = 0;
    cache->misses = 0;

    cache->entries = (RmdlNeuronCacheEntry*)malloc((size_t)capacityBlocks * sizeof(RmdlNeuronCacheEntry));
    cache->memoryPool = (uint8_t*)malloc((size_t)capacityBlocks * (size_t)blockBytes);

    if (!cache->entries || !cache->memoryPool) {
        if (cache->entries) free(cache->entries);
        if (cache->memoryPool) free(cache->memoryPool);
        free(cache);
        return NULL;
    }

    for (int32_t i = 0; i < capacityBlocks; i++) {
        cache->entries[i].layerIdx = -1;
        cache->entries[i].blockIdx = -1;
        cache->entries[i].lastUsedToken = 0;
        cache->entries[i].isValid = false;
        cache->entries[i].data = cache->memoryPool + (size_t)i * (size_t)blockBytes;
    }

    return cache;
}

void rmdlNeuronCacheFree(RmdlNeuronCache* cache) {
    if (!cache) return;
    if (cache->entries) free(cache->entries);
    if (cache->memoryPool) free(cache->memoryPool);
    free(cache);
}

const uint8_t* rmdlNeuronCacheGetOrInsert(RmdlNeuronCache* cache, int32_t layer, int32_t block, const void* srcData) {
    if (!cache || !srcData) return (const uint8_t*)srcData;

    cache->currentToken++;

    /* 1. Check for Cache Hit */
    for (int32_t i = 0; i < cache->capacityBlocks; i++) {
        if (cache->entries[i].isValid &&
            cache->entries[i].layerIdx == layer &&
            cache->entries[i].blockIdx == block) {
            cache->hits++;
            cache->entries[i].lastUsedToken = cache->currentToken;
            return cache->entries[i].data;
        }
    }

    /* 2. Cache Miss: Find LRU Victim Slot */
    cache->misses++;
    int32_t victimIdx = 0;
    uint32_t oldestToken = 0xFFFFFFFF;

    for (int32_t i = 0; i < cache->capacityBlocks; i++) {
        if (!cache->entries[i].isValid) {
            victimIdx = i;
            break;
        }
        if (cache->entries[i].lastUsedToken < oldestToken) {
            oldestToken = cache->entries[i].lastUsedToken;
            victimIdx = i;
        }
    }

    /* 3. Insert and stream active block data */
    RmdlNeuronCacheEntry* victim = &cache->entries[victimIdx];
    victim->layerIdx = layer;
    victim->blockIdx = block;
    victim->lastUsedToken = cache->currentToken;
    victim->isValid = true;
    memcpy(victim->data, srcData, (size_t)cache->blockBytes);

    return victim->data;
}

void rmdlNeuronCacheStats(const RmdlNeuronCache* cache, int64_t* outHits, int64_t* outMisses, double* outHitRate) {
    int64_t h = cache ? cache->hits : 0;
    int64_t m = cache ? cache->misses : 0;
    int64_t total = h + m;
    if (outHits) *outHits = h;
    if (outMisses) *outMisses = m;
    if (outHitRate) *outHitRate = (total > 0) ? (((double)h / (double)total) * 100.0) : 0.0;
}
