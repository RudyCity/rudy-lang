#include "test_suites.h"
#include "rudy/ai/ai_rmdl_topic_index.h"
#include "rudy/ai/ai_rmdl_engine.h"
#include "rudy/ai/ai_model_format.h"
#include "rudy/runtime/vm.h"
#include "rudy/core/memory.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <assert.h>

void testAiTopicIndexSuite(void) {
    printf("Running Semantic Topic Indexing & Category-Aware Sparse FFN Suite...\n");

    /* ========================================================================
     * 1. Topic Index Creation & Partition Geometry Verification
     * ======================================================================== */
    {
        int64_t hiddenDim = 896;
        int64_t intermediateDim = 4096;
        int numTopics = 8;
        float coreRatio = 0.25f;

        RmdlTopicIndex* idx = rmdlTopicIndexCreate(hiddenDim, intermediateDim, numTopics, coreRatio);
        assert(idx != NULL && "Topic index creation must succeed");
        assert(idx->magic == RMDL_TOPIC_INDEX_MAGIC && "Topic index magic must match");
        assert(idx->numTopics == 8 && "Must have 8 topics");
        assert(idx->hiddenDim == 896 && "Hidden dim must be 896");
        assert(idx->intermediateDim == 4096 && "Intermediate dim must be 4096");
        assert(idx->universalCount == 1024 && "25% core of 4096 must be 1024 universal neurons");
        assert(idx->topK == 2 && "Default top-k must be 2");

        // Verify categories have valid non-zero centroids and distinct neuron boundaries
        int64_t totalAccounted = idx->universalCount;
        for (int t = 0; t < numTopics; t++) {
            RmdlTopicCategory* cat = &idx->categories[t];
            assert(strlen(cat->name) > 0 && "Category name must not be empty");
            assert(cat->neuronCount > 0 && "Each category must have specialist neurons");
            assert(cat->startNeuron == totalAccounted && "Neuron start must be contiguous");
            totalAccounted += cat->neuronCount;

            // Centroid must be unit-length normalized
            float sumSq = 0.0f;
            for (int d = 0; d < RMDL_TOPIC_CENTROID_DIM; d++) {
                sumSq += cat->centroid[d] * cat->centroid[d];
            }
            float norm = sqrtf(sumSq);
            (void)norm;
            assert(fabsf(norm - 1.0f) < 1e-4f && "Centroid must be unit-length normalized");
        }
        assert(totalAccounted == intermediateDim && "Sum of neurons must equal intermediateDim");
        printf("  [PASS] Topic Index Creation & Partition Geometry (1024 universal, 8x384 specialist neurons)\n");

        /* Test 72 Fine-Grained Topic Categories */
        {
            int64_t hDim72 = 2048;
            int64_t interDim72 = 6144;
            RmdlTopicIndex* idx72 = rmdlTopicIndexCreate(hDim72, interDim72, 72, 0.25f);
            assert(idx72 != NULL && "72 topics index creation must succeed");
            assert(idx72->numTopics == 72 && "Must have 72 topics");
            assert(idx72->universalCount == 1536 && "25% core of 6144 must be 1536");
            int64_t acc72 = idx72->universalCount;
            for (int t = 0; t < 72; t++) {
                RmdlTopicCategory* c72 = &idx72->categories[t];
                assert(strlen(c72->name) > 0 && "Topic name must not be empty");
                assert(c72->neuronCount > 0 && "Each of 72 topics must have non-zero specialist neurons");
                assert(c72->startNeuron == acc72 && "Contiguous neuron start");
                acc72 += c72->neuronCount;
            }
            assert(acc72 == interDim72 && "Sum of 72 topics must equal intermediateDim");
            rmdlTopicIndexFree(idx72);
            printf("  [PASS] Fine-Grained 72-Category Topic Index Verified (1536 core, 72x64 specialist neurons)\n");
        }

        /* ========================================================================
         * 2. Semantic Routing & Sparsity Mask Generation
         * ======================================================================== */
        uint8_t* activeMask = (uint8_t*)malloc((size_t)intermediateDim);
        assert(activeMask != NULL);
        float hiddenState[896];
        for (int i = 0; i < 896; i++) hiddenState[i] = sinf((float)i * 0.05f);

        float topicScores[RMDL_MAX_TOPICS] = {0};
        rmdlTopicIndexRoute(idx, hiddenState, activeMask, topicScores);

        // Assert universal neurons are ALWAYS active
        for (int64_t i = 0; i < idx->universalCount; i++) {
            assert(activeMask[i] == 1 && "Universal core neurons must always be active");
        }

        // Count total active neurons across intermediateDim
        int64_t activeCount = 0;
        for (int64_t i = 0; i < intermediateDim; i++) {
            if (activeMask[i]) activeCount++;
        }

        // With core=1024 and topK=2 of 8 topics (each ~384 neurons), activeCount should be ~1792
        assert(activeCount > idx->universalCount && "Specialist neurons must be activated");
        assert(activeCount < intermediateDim && "Inactive specialists must be skipped");
        float savings = 100.0f * (1.0f - (float)activeCount / (float)intermediateDim);
        assert(savings >= 45.0f && "Must achieve at least 45% FLOPs savings");
        printf("  [PASS] Semantic Routing: Active %lld/%lld neurons (%.1f%% FLOPs saved)\n",
               (long long)activeCount, (long long)intermediateDim, savings);

        /* ========================================================================
         * 3. Sparse SwiGLU Activation Function Verification
         * ======================================================================== */
        float* gateBuf = (float*)malloc((size_t)intermediateDim * sizeof(float));
        float* upBuf = (float*)malloc((size_t)intermediateDim * sizeof(float));
        for (int64_t i = 0; i < intermediateDim; i++) {
            gateBuf[i] = 1.0f;
            upBuf[i] = 2.0f;
        }

        rmdlSparseSwiglu(gateBuf, upBuf, intermediateDim, activeMask, 1.0f, 0.0f);

        for (int64_t i = 0; i < intermediateDim; i++) {
            if (activeMask[i]) {
                // silu(1.0) * 2.0 ≈ 0.731058 * 2.0 ≈ 1.4621
                assert(gateBuf[i] > 1.4f && gateBuf[i] < 1.5f && "Active neuron must have valid SwiGLU output");
            } else {
                assert(gateBuf[i] == 0.0f && "Inactive neuron must be strictly 0.0f");
            }
        }
        printf("  [PASS] Category-Aware Sparse SwiGLU Kernel (Zero-compute on inactive neurons)\n");

        /* ========================================================================
         * 4. Binary Serialization & Deserialization Round-Trip Test
         * ======================================================================== */
        size_t bufCap = 1024 * 1024;
        uint8_t* serBuf = (uint8_t*)malloc(bufCap);
        size_t written = rmdlTopicIndexSerialize(idx, serBuf, bufCap);
        assert(written > 0 && "Serialization must produce valid payload");

        RmdlTopicIndex* restored = rmdlTopicIndexDeserialize(serBuf, written);
        assert(restored != NULL && "Deserialization must succeed");
        assert(restored->magic == idx->magic);
        assert(restored->numTopics == idx->numTopics);
        assert(restored->hiddenDim == idx->hiddenDim);
        assert(restored->intermediateDim == idx->intermediateDim);
        assert(restored->universalCount == idx->universalCount);
        for (int t = 0; t < idx->numTopics; t++) {
            assert(strcmp(restored->categories[t].name, idx->categories[t].name) == 0);
            assert(restored->categories[t].startNeuron == idx->categories[t].startNeuron);
            assert(restored->categories[t].neuronCount == idx->categories[t].neuronCount);
        }

        char summary[256];
        rmdlTopicIndexGetSummary(restored, summary, sizeof(summary));
        assert(strstr(summary, "Semantic Topics: 8") != NULL);
        printf("  [PASS] Binary Serialization & Deserialization Roundtrip (Restored Summary: %s)\n", summary);

        /* ========================================================================
         * 4b. Cerebellar Micro-Router Gating Network Verification
         * ======================================================================== */
        RmdlCerebellumGate* cb = rmdlCerebellumCreate(hiddenDim, intermediateDim, 16, 0.05f);
        assert(cb != NULL && "Cerebellum creation must succeed");
        assert(cb->rank == 16 && "Rank must be 16");
        assert(cb->numBlocks == (int32_t)(intermediateDim / 32) && "Blocks must be 128");
        assert(cb->hiddenDim == hiddenDim && "Hidden dim must match");
        assert(cb->threshold == 0.05f && "Threshold must match");

        uint8_t cbBlockMask[128] = {0};
        int64_t coreBlocks = idx->universalCount / 32;
        rmdlCerebellumPredict(cb, hiddenState, cbBlockMask, coreBlocks);

        for (int64_t b = 0; b < coreBlocks; b++) {
            assert(cbBlockMask[b] == 1 && "Core blocks must be active in cerebellum");
        }

        int activeBlocks = 0;
        for (int32_t b = 0; b < cb->numBlocks; b++) {
            if (cbBlockMask[b]) activeBlocks++;
        }
        assert(activeBlocks >= coreBlocks && "Active blocks must include core blocks");
        assert(activeBlocks < cb->numBlocks && "Cerebellum must enforce block sparsity");

        rmdlTopicIndexAttachCerebellum(idx, cb);
        assert(idx->cerebellum == cb && "Cerebellum must be attached");

        memset(activeMask, 0, (size_t)intermediateDim);
        rmdlTopicIndexRoute(idx, hiddenState, activeMask, topicScores);

        int64_t cbActiveNeurons = 0;
        for (int64_t i = 0; i < intermediateDim; i++) {
            if (activeMask[i]) cbActiveNeurons++;
        }
        assert(cbActiveNeurons == (int64_t)activeBlocks * 32 && "Active neurons must match active blocks * 32");

        char cbSummary[256];
        rmdlTopicIndexGetSummary(idx, cbSummary, sizeof(cbSummary));
        assert(strstr(cbSummary, "Cerebellum: ACTIVE") != NULL && "Summary must indicate active cerebellum");
        printf("  [PASS] Cerebellar Micro-Router Gating: %d/%d blocks active (Summary: %s)\n",
               activeBlocks, cb->numBlocks, cbSummary);

        // Cleanup
        free(gateBuf);
        free(upBuf);
        free(serBuf);
        free(activeMask);
        rmdlTopicIndexFree(restored);
        rmdlTopicIndexFree(idx);
    }

    /* ========================================================================
     * 5. End-to-End Model Load & Topic-Indexed Transformer Forward Pass
     * ======================================================================== */
    FILE* fTest = fopen("build/qwen25_topic_indexed.rmdl", "rb");
    if (fTest) {
        fclose(fTest);
        printf("  Testing End-to-End Model Load & Topic-Indexed Transformer Forward Pass...\n");
        initVM();
        printf("    [Step 1] Loading model file...\n");
        Value loaded = rmdlLoadModel("build/qwen25_topic_indexed.rmdl");
        assert(IS_DICT(loaded) && "Model must load as Dict");
        ObjDict* mDict = AS_DICT(loaded);
        push(loaded);
        printf("    [Step 2] Creating transformer context...\n");
        RmdlTransformerContext* ctx = rmdlTransformerCreate(mDict, 256);
        assert(ctx != NULL && "Transformer context must be created");
        assert(ctx->topic_index != NULL && "Topic index must be attached to context");
        assert(ctx->active_neuron_mask != NULL && "Active mask must be allocated");
        float* logits = (float*)calloc((size_t)ctx->vocab_size, sizeof(float));
        bool ok = rmdlTransformerForwardToken(ctx, 1, 0, logits);
        (void)ok;
        assert(ok && "Token forward pass must succeed");
        printf("  [PASS] End-to-End Topic-Indexed Transformer Forward Pass (logits[0]=%.4f)\n", logits[0]);
        free(logits);
        rmdlTransformerFree(ctx);
        pop();
        freeVM();
    }

    printf("All Semantic Topic Indexing & Category-Aware Sparse FFN tests PASSED!\n");
}
