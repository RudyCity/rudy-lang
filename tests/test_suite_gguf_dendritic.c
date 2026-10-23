#include "test_suites.h"
#include "rudy/ai/ai_gguf_converter.h"
#include "rudy/ai/ai_rmdl_engine.h"
#include "rudy/ai/ai_rmdl_topic_index.h"
#include "rudy/ai/ai_model_format.h"
#include "rudy/runtime/vm.h"
#include "rudy/core/memory.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <assert.h>

void testGgufDendriticSuite(void) {
    printf("Running GGUF Dendritic Micro-Neuron Conversion & Tri-Biological Architecture Suite...\n");

    /* ========================================================================
     * 1. Direct Dendritic SwiGLU Kernel Mathematical Verification
     * ======================================================================== */
    {
        const int64_t ffnDim = 8;
        float gateBuf[8] = { 1.0f, -0.5f, 2.0f, 0.0f, 0.5f, -1.0f, 1.5f, -2.0f };
        float upBuf[8]   = { 0.8f,  1.2f, 0.5f, 1.0f, 0.9f,  0.4f, 1.1f,  0.3f };
        float origGate[8];
        memcpy(origGate, gateBuf, sizeof(gateBuf));

        rmdlDendriticSwiglu(gateBuf, upBuf, ffnDim, 4);

        for (int64_t d = 0; d < ffnDim; d++) {
            float g = origGate[d];
            float silu_g = (g < -10.0f) ? 0.0f : ((g > 10.0f) ? g : (g / (1.0f + expf(-g))));
            float expectedZ = silu_g * upBuf[d];
            float expectedDendMod = 1.0f + 0.05f * tanhf(expectedZ);
            float expectedVal = expectedZ * expectedDendMod;

            assert(fabsf(gateBuf[d] - expectedVal) < 1e-5f && "Dendritic SwiGLU value must match formula");
            (void)expectedVal;
        }
        printf("  [PASS] Dendritic SwiGLU Plateau Activation Formula Verified (4 Branches)\n");

        /* Also verify 8-branch dendritic SwiGLU scaling */
        memcpy(gateBuf, origGate, sizeof(gateBuf));
        rmdlDendriticSwiglu(gateBuf, upBuf, ffnDim, 8);
        float expectedAlpha8 = 0.05f * (1.0f + 0.02f * logf(8.0f / 4.0f));
        for (int64_t d = 0; d < ffnDim; d++) {
            float g = origGate[d];
            float silu_g = (g < -10.0f) ? 0.0f : ((g > 10.0f) ? g : (g / (1.0f + expf(-g))));
            float expectedZ = silu_g * upBuf[d];
            float expectedDendMod = 1.0f + expectedAlpha8 * tanhf(expectedZ);
            float expectedVal = expectedZ * expectedDendMod;

            assert(fabsf(gateBuf[d] - expectedVal) < 1e-5f && "8-Branch Dendritic SwiGLU value must match formula");
            (void)expectedVal;
        }
        printf("  [PASS] Dendritic SwiGLU Plateau Activation Formula Verified (8 Branches)\n");

        /* Also verify 128-branch dendritic SwiGLU scaling */
        memcpy(gateBuf, origGate, sizeof(gateBuf));
        rmdlDendriticSwiglu(gateBuf, upBuf, ffnDim, 128);
        float expectedAlpha128 = 0.05f * (1.0f + 0.02f * logf(128.0f / 4.0f));
        for (int64_t d = 0; d < ffnDim; d++) {
            float g = origGate[d];
            float silu_g = (g < -10.0f) ? 0.0f : ((g > 10.0f) ? g : (g / (1.0f + expf(-g))));
            float expectedZ = silu_g * upBuf[d];
            float expectedDendMod = 1.0f + expectedAlpha128 * tanhf(expectedZ);
            float expectedVal = expectedZ * expectedDendMod;

            assert(fabsf(gateBuf[d] - expectedVal) < 1e-5f && "128-Branch Dendritic SwiGLU value must match formula");
            (void)expectedVal;
        }
        printf("  [PASS] Dendritic SwiGLU Plateau Activation Formula Verified (128 Branches)\n");

        /* Also verify 1000-branch dendritic SwiGLU scaling */
        memcpy(gateBuf, origGate, sizeof(gateBuf));
        rmdlDendriticSwiglu(gateBuf, upBuf, ffnDim, 1000);
        float expectedAlpha1000 = 0.05f * (1.0f + 0.02f * logf(1000.0f / 4.0f));
        for (int64_t d = 0; d < ffnDim; d++) {
            float g = origGate[d];
            float silu_g = (g < -10.0f) ? 0.0f : ((g > 10.0f) ? g : (g / (1.0f + expf(-g))));
            float expectedZ = silu_g * upBuf[d];
            float expectedDendMod = 1.0f + expectedAlpha1000 * tanhf(expectedZ);
            float expectedVal = expectedZ * expectedDendMod;

            assert(fabsf(gateBuf[d] - expectedVal) < 1e-5f && "1000-Branch Dendritic SwiGLU value must match formula");
            (void)expectedVal;
        }
        printf("  [PASS] Dendritic SwiGLU Plateau Activation Formula Verified (1000 Branches)\n");
    }

    /* ========================================================================
     * 2. Sparse Dendritic SwiGLU with Neuromodulation Gain Verification
     * ======================================================================== */
    {
        const int64_t ffnDim = 4;
        float gateBuf[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
        float upBuf[4]   = { 1.0f, 1.0f, 1.0f, 1.0f };
        uint8_t mask[4]  = { 1, 0, 1, 0 };
        float activeGain = 1.25f;
        float inactiveGain = 0.50f;

        rmdlSparseDendriticSwiglu(gateBuf, upBuf, ffnDim, mask, activeGain, inactiveGain, 2);

        float silu1 = 1.0f / (1.0f + expf(-1.0f));
        float z1 = silu1 * 1.0f;
        float alphaSparse = 0.15f * (1.0f + 0.05f * logf(2.0f / 4.0f));
        float mod1 = 1.0f + alphaSparse * tanhf(z1);
        float baseDend = z1 * mod1;

        assert(fabsf(gateBuf[0] - (baseDend * activeGain)) < 1e-5f && "Active neuron must have activeGain");
        assert(fabsf(gateBuf[1] - (baseDend * inactiveGain)) < 1e-5f && "Inactive neuron must have inactiveGain");
        assert(fabsf(gateBuf[2] - (baseDend * activeGain)) < 1e-5f && "Active neuron must have activeGain");
        assert(fabsf(gateBuf[3] - (baseDend * inactiveGain)) < 1e-5f && "Inactive neuron must have inactiveGain");
        (void)baseDend;
        printf("  [PASS] Sparse Dendritic SwiGLU with Active/Inactive Gain Verified\n");
    }

    /* ========================================================================
     * 3. End-to-End GGUF Conversion with Tri-Biological System
     * ======================================================================== */
    const char* testGguf = "build/qwen25_2layers_exported.gguf";
    const char* testOutRmdl = "build/test_qwen_tri_biological.rmdl";

    FILE* fIn = fopen(testGguf, "rb");
    if (fIn) {
        fclose(fIn);
        printf("  Testing End-to-End GGUF Conversion to Tri-Biological RMDL...\n");

        GgufConvertStats st;
        memset(&st, 0, sizeof(st));
        const char* precision = "int8;topic-index;cerebellum;dendritic;num-dendrites=4";

        bool okConv = convertGgufToRmdl(testGguf, testOutRmdl, precision, 2, &st);
        assert(okConv && "convertGgufToRmdl must succeed");
        assert(st.topicIndexed && "Stats must report topicIndexed = true");
        assert(st.dendritic && "Stats must report dendritic = true");
        assert(st.numDendrites == 4 && "Stats must report numDendrites = 4");
        (void)okConv;
        printf("  [PASS] GGUF Converted to RMDL with Dendritic & Topic-Index Flags (%u Tensors)\n", st.convertedTensors);

        /* ====================================================================
         * 4. Model Load & Tri-Biological Transformer Context Verification
         * ==================================================================== */
        initVM();
        Value loaded = rmdlLoadModel(testOutRmdl);
        assert(IS_DICT(loaded) && "Loaded model must be a Dict");
        ObjDict* mDict = AS_DICT(loaded);
        push(loaded);

        Value denVal, ndVal;
        bool hasDen = dictGetByCString(mDict, "dendritic", &denVal);
        bool hasNd  = dictGetByCString(mDict, "num_dendrites", &ndVal);
        assert(hasDen && "Model metadata must have 'dendritic'");
        assert(hasNd && "Model metadata must have 'num_dendrites'");
        (void)hasDen; (void)hasNd; (void)denVal; (void)ndVal;

        RmdlTransformerContext* ctx = rmdlTransformerCreate(mDict, 128);
        assert(ctx != NULL && "Transformer context creation must succeed");
        assert(ctx->has_dendritic == true && "Context must have has_dendritic = true");
        assert(ctx->num_dendrites == 4 && "Context must have num_dendrites = 4");
        assert(ctx->topic_index != NULL && "Context must have topic_index");
        assert(ctx->topic_index->cerebellum != NULL && "Topic index must have cerebellar micro-router");

        /* Execute forward token pass with Tri-Biological pipeline */
        float* logits = (float*)calloc((size_t)ctx->vocab_size, sizeof(float));
        assert(logits != NULL && "Logits buffer must allocate");

        bool okFwd = rmdlTransformerForwardToken(ctx, 1, 0, logits);
        assert(okFwd && "Tri-Biological forward token must succeed");
        assert(!isnan(logits[0]) && !isinf(logits[0]) && "Logits must not be NaN or Inf");
        (void)okFwd;
        printf("  [PASS] Tri-Biological Inference Verified (Logits[0]=%.4f, Dendrites=%d, Topics=%d)\n",
               logits[0], ctx->num_dendrites, ctx->topic_index->numTopics);

        free(logits);
        rmdlTransformerFree(ctx);
        pop();
        freeVM();
    } else {
        printf("  [SKIP] '%s' not present in build dir, skipping live GGUF conversion check.\n", testGguf);
    }

    printf("All GGUF Dendritic Micro-Neuron Conversion & Tri-Biological tests PASSED!\n");
}
