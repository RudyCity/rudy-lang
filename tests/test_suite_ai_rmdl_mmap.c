#include "test_suites.h"
#include "rudy/ai/ai_rmdl_mmap.h"
#include "rudy/ai/ai_rmdl_engine.h"
#include "rudy/ai/ai_model_format.h"
#include "rudy/ai/ai_rmdl_gemv.h"
#include "rudy/ai/ai_model_format.h"
#include "rudy/runtime/vm.h"
#include "rudy/core/memory.h"
#include "rudy/core/object.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>

void testAiRmdlMmapSuite(void) {
    printf("Running NVMe SSD Zero-Copy Mmap & Active Neuron LRU Cache Suite...\n");

    /* ========================================================================
     * 0. CUDA GPU-offload residency invariant (host buffer retained for CPU fallback)
     * ======================================================================== */
    {
        initVM();
        int64_t shape2[2] = { 64, 64 };
        // Fake Q4_0 tensor: 64*64 elems / 32 per block, 18 bytes per block
        size_t nBlocks = (size_t)(64 * 64) / 32;
        uint8_t* raw = (uint8_t*)calloc(nBlocks * 18 + 16, 1);
        assert(raw != NULL && "Host quant buffer must allocate");
        ObjTensor* t = newQuantizedTensor(2, shape2, RMDL_FLAG_Q4_0, 1.0f, raw, 1);
        push(OBJ_VAL(t));
        bool uploaded = rmdlTensorUploadToGpu(t);
        if (rmdlCudaIsAvailable()) {
            assert(uploaded && "Q4_0 tensor must upload when CUDA backend is present");
            assert(t->gpuDevice != NULL && "Device copy must be tracked separately");
            assert(t->gpuPointer == (void*)raw && "Host buffer must be retained for CPU fallback");
            assert(t->onGpu && "Tensor must be flagged GPU-resident");
        } else {
            assert(!uploaded && "Upload must fail cleanly without CUDA backend");
            assert(t->gpuDevice == NULL && "No device copy without CUDA backend");
            assert(t->onGpu == false && "Tensor must stay on CPU without CUDA backend");
        }
        pop(); // t
        freeVM();
        printf("  [PASS] GPU upload %s (CUDA %s)\n",
               uploaded ? "retained host buffer + device copy" : "cleanly skipped",
               rmdlCudaIsAvailable() ? "available" : "unavailable");
    }

    /* ========================================================================
     * 1. Neuron LRU Block Cache Verification
     * ======================================================================== */
    {
        // Create cache with capacity of 4 blocks (each 512 bytes)
        RmdlNeuronCache* cache = rmdlNeuronCacheCreate(4, 512);
        assert(cache != NULL && "Cache creation must succeed");
        assert(cache->capacityBlocks == 4 && "Cache capacity must be 4 blocks");
        assert(cache->blockBytes == 512 && "Block bytes must be 512");

        uint8_t d0[512], d1[512], d2[512], d3[512], d4[512];
        memset(d0, 0xAA, sizeof(d0));
        memset(d1, 0xBB, sizeof(d1));
        memset(d2, 0xCC, sizeof(d2));
        memset(d3, 0xDD, sizeof(d3));
        memset(d4, 0xEE, sizeof(d4));

        // Miss on empty cache, inserts block (0, 0)
        const uint8_t* p0 = rmdlNeuronCacheGetOrInsert(cache, 0, 0, d0);
        assert(p0 != NULL && p0[0] == 0xAA && "Inserted data must match");
        assert(cache->misses == 1 && cache->hits == 0);

        // Access block (0, 0) again - must be a cache hit
        const uint8_t* p0_hit = rmdlNeuronCacheGetOrInsert(cache, 0, 0, d0);
        assert(p0_hit == p0 && "Cache hit must return existing buffer");
        assert(cache->hits == 1 && cache->misses == 1);

        // Fill cache with blocks (0, 1), (0, 2), (0, 3) (total 4 entries filled)
        rmdlNeuronCacheGetOrInsert(cache, 0, 1, d1);
        rmdlNeuronCacheGetOrInsert(cache, 0, 2, d2);
        rmdlNeuronCacheGetOrInsert(cache, 0, 3, d3);
        assert(cache->misses == 4 && cache->hits == 1);

        // Touch block (0, 0) to make it most recently used (MRU)
        const uint8_t* p0_touch = rmdlNeuronCacheGetOrInsert(cache, 0, 0, d0);
        assert(p0_touch == p0 && cache->hits == 2);
        (void)p0; (void)p0_hit; (void)p0_touch;

        // Insert block (1, 0) - LRU victim was (0, 1), which gets evicted
        rmdlNeuronCacheGetOrInsert(cache, 1, 0, d4);
        assert(cache->misses == 5);

        // Access block (0, 0) - should still be a HIT
        rmdlNeuronCacheGetOrInsert(cache, 0, 0, d0);
        assert(cache->hits == 3);

        // Access evicted block (0, 1) - should be a MISS
        rmdlNeuronCacheGetOrInsert(cache, 0, 1, d1);
        assert(cache->misses == 6);

        // Verify statistics
        int64_t hits = 0, misses = 0;
        double hitRate = 0.0;
        rmdlNeuronCacheStats(cache, &hits, &misses, &hitRate);
        assert(hits == 3 && misses == 6 && hitRate > 0.0);
        printf("  [PASS] Active Neuron Dynamic LRU Cache: %lld hits, %lld misses (%.1f%% hit rate)\n",
               (long long)hits, (long long)misses, hitRate);

        rmdlNeuronCacheFree(cache);
    }

    /* ========================================================================
     * 2. Zero-Copy OS Memory Mapping (mmap / MapViewOfFile) File I/O
     * ======================================================================== */
    {
        const char* tmpFile = "build/test_mmap_scratch.bin";
        FILE* fp = fopen(tmpFile, "wb");
        assert(fp != NULL && "Scratch file creation must succeed");

        // Write 64 KB of known pattern
        uint8_t pattern[1024];
        for (int i = 0; i < 1024; i++) pattern[i] = (uint8_t)(i & 0xFF);
        for (int b = 0; b < 64; b++) {
            fwrite(pattern, 1, sizeof(pattern), fp);
        }
        fclose(fp);

        // Open with rmdlMmapOpen
        RmdlMmapFile* mf = rmdlMmapOpen(tmpFile);
        assert(mf != NULL && "rmdlMmapOpen must succeed on valid file");
        assert(mf->addr != NULL && "Mapped pointer must not be NULL");
        assert(mf->size == 64 * 1024 && "Mapped size must be 65536 bytes");

        // Verify data contents at various offsets
        assert(((const uint8_t*)mf->addr)[0] == 0 && "Byte 0 must match");
        assert(((const uint8_t*)mf->addr)[255] == 255 && "Byte 255 must match");
        assert(((const uint8_t*)mf->addr)[1024] == 0 && "Byte 1024 must match");
        assert(((const uint8_t*)mf->addr)[65535] == (65535 % 256) && "Last byte must match");

        // Test prefetch
        rmdlMmapPrefetch(mf, 0, 4096);
        rmdlMmapPrefetch(mf, 32768, 8192);

        // Close and unmap
        rmdlMmapClose(mf);

        // Test non-existent file handling
        RmdlMmapFile* mfNone = rmdlMmapOpen("build/non_existent_file_xyz123.bin");
        assert(mfNone == NULL && "rmdlMmapOpen must return NULL for non-existent file");
        (void)mfNone;

        remove(tmpFile);
        printf("  [PASS] Zero-Copy Memory Mapping: 64KB mapped, prefetched, validated, and unmapped cleanly\n");
    }

    /* ========================================================================
     * 3. End-to-End Mmap Model Loading & Validation
     * ======================================================================== */
    {
        const char* testModelPath = "build/minicpm5_2b_cerebellum.rmdl";
        FILE* ft = fopen(testModelPath, "rb");
        if (ft != NULL) {
            fclose(ft);
            initVM();
            printf("  Testing End-to-End Mmap Model Loading from '%s'...\n", testModelPath);

            Value loadedVal = rmdlLoadModelMmap(testModelPath);
            assert(IS_DICT(loadedVal) && "Model must load as Dict");
            push(loadedVal);
            ObjDict* mDict = AS_DICT(loadedVal);

            // Verify is_mmap property
            Value isMmapVal = NONE_VAL;
            bool found = dictGetByCString(mDict, "is_mmap", &isMmapVal);
            assert(found && IS_BOOL(isMmapVal) && AS_BOOL(isMmapVal) && "dict['is_mmap'] must be true");

            // Verify mmap handle exists in dict
            Value mmapFileVal = NONE_VAL;
            found = dictGetByCString(mDict, "_mmap_file", &mmapFileVal);
            assert(found && "dict['_mmap_file'] handle must be present");

            // Verify tensors loaded have non-null pointers
            Value weightsVal = NONE_VAL;
            if (dictGetByCString(mDict, "weights", &weightsVal) && IS_LIST(weightsVal)) {
                ObjList* wList = AS_LIST(weightsVal);
                assert(wList->items.count > 0 && "Weights list must not be empty");
                for (int i = 0; i < wList->items.count; i++) {
                    if (IS_TENSOR(wList->items.values[i])) {
                        ObjTensor* t = AS_TENSOR(wList->items.values[i]);
                        assert(t->data != NULL && "Tensor data pointer must be mapped and non-NULL");
                        (void)t;
                    }
                }
            }

            // Test Transformer Context creation with Mmap & Neuron Cache
            dictSetByCString(mDict, "nvme_cache", INT_VAL(64)); // 64 MB LRU Cache
            RmdlTransformerContext* ctx = rmdlTransformerCreate(mDict, 128);
            if (ctx != NULL) {
                assert(ctx->mmap_file != NULL && "Context must reference mmap file");
                assert(ctx->neuron_cache != NULL && "Context must initialize neuron cache with requested MB");
                printf("  [PASS] Transformer Context Initialized with Zero-Copy Mmap & %lld Block Neuron Cache\n",
                       (long long)ctx->neuron_cache->capacityBlocks);
                rmdlTransformerFree(ctx);
            }

            // Clean unmap
            rmdlUnmapModel(mDict);
            pop(); // loadedVal
            freeVM();
            printf("  [PASS] End-to-End Mmap Model Load, Context Execution, and Unmap\n");
        } else {
            printf("  [SKIP] '%s' not found for end-to-end mmap model test\n", testModelPath);
        }
    }

    printf("All NVMe SSD Zero-Copy Mmap & Active Neuron LRU Cache tests PASSED!\n");
}
