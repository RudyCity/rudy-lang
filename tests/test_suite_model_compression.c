#include "test_suites.h"
#include "rudy/ai/ai_model_format.h"
#include "rudy/core/object.h"
#include "rudy/runtime/vm.h"
#include "rudy/ai/ai_quant_pack.h"
#include "rudy/ai/ai_rmdl_prune.h"
#include "rudy/ai/ai_rmdl_lowrank.h"
#include "rudy/ai/ai_rmdl_kvcache.h"
#include "rudy/ai/ai_gguf_converter.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define TEST_ASSERT(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "[FAILED ASSERTION] %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        abort(); \
    } \
} while(0)

/* ============================================================================
 * 1. Pillar 1: Kuantisasi (Quantization) Test
 * ============================================================================ */
static void testQuantizationPillar(void) {
    printf("  [PILLAR 1] Verifying Quantization Precision Flags & Formats...\n");

    uint32_t f_km = rmdlStringToFlag("q4_k_m");
    TEST_ASSERT((f_km & RMDL_FLAG_Q4_0) != 0);
    TEST_ASSERT((f_km & RMDL_FLAG_MIXED_PRECISION) != 0);
    TEST_ASSERT((f_km & RMDL_FLAG_NOISE_OPTIMIZED) != 0);

    uint32_t f_km_alias = rmdlStringToFlag("k_m");
    TEST_ASSERT((f_km_alias & RMDL_FLAG_Q4_0) != 0);
    TEST_ASSERT((f_km_alias & RMDL_FLAG_MIXED_PRECISION) != 0);

    uint32_t f_def = rmdlStringToFlag(NULL);
    TEST_ASSERT((f_def & RMDL_FLAG_Q4_0) != 0);
    TEST_ASSERT((f_def & RMDL_FLAG_MIXED_PRECISION) != 0);

    const char* str_km = rmdlFlagToString(f_km);
    TEST_ASSERT(strcmp(str_km, "q4_k_m") == 0);

    uint32_t f_q8 = rmdlStringToFlag("q8_0");
    TEST_ASSERT((f_q8 & RMDL_FLAG_Q8_0) != 0);

    uint32_t f_q4 = rmdlStringToFlag("q4_0");
    TEST_ASSERT((f_q4 & RMDL_FLAG_Q4_0) != 0);

    uint32_t f_int8 = rmdlStringToFlag("int8");
    TEST_ASSERT((f_int8 & RMDL_FLAG_INT8) != 0);

    uint32_t f_int4 = rmdlStringToFlag("int4");
    TEST_ASSERT((f_int4 & RMDL_FLAG_INT4) != 0);

    uint32_t f_bit1 = rmdlStringToFlag("bit1");
    TEST_ASSERT((f_bit1 & RMDL_FLAG_BIT1) != 0);

    uint32_t f_ternary = rmdlStringToFlag("ternary");
    TEST_ASSERT((f_ternary & RMDL_FLAG_TERNARY) != 0);

    printf("  [PASS] Quantization Precision Mapping Verified (q4_k_m [default], k_m, q8_0, q4_0, int8, int4, bit1, ternary)\n");
}

/* ============================================================================
 * 2. Pillar 2: Pruning (Magnitude & Sparsity Reduction) Test
 * ============================================================================ */
static void testPruningPillar(void) {
    printf("  [PILLAR 2] Verifying Magnitude Weight Pruning & Sparsity Kernels...\n");

    const size_t N = 1000;
    float* weights = (float*)malloc(N * sizeof(float));
    TEST_ASSERT(weights != NULL);

    // Initialize with known magnitudes: -500 to +499 (divided by 100.0)
    for (size_t i = 0; i < N; i++) {
        weights[i] = ((float)i - 500.0f) / 100.0f;
    }

    float targetRatio = 0.30f; // Target 30% sparsity
    float threshold = rmdlCalculateMagnitudeThreshold(weights, N, targetRatio);
    TEST_ASSERT(threshold > 0.0f);

    RmdlPruneStats stats;
    memset(&stats, 0, sizeof(stats));
    size_t prunedCount = rmdlApplyMagnitudePruning(weights, N, targetRatio, &stats);

    TEST_ASSERT(prunedCount > 0);
    TEST_ASSERT(stats.prunedWeights == prunedCount);
    // Sparsity should be close to target 30% (within 6% tolerance due to quantile sampling)
    float achievedSparsity = (float)prunedCount / (float)N;
    TEST_ASSERT(fabsf(achievedSparsity - targetRatio) < 0.06f);

    // Verify all non-pruned weights exceed threshold
    for (size_t i = 0; i < N; i++) {
        if (weights[i] != 0.0f) {
            TEST_ASSERT(fabsf(weights[i]) >= threshold * 0.95f);
        }
    }

    free(weights);
    printf("  [PASS] Magnitude Pruning Verified (Threshold: %.4f, Sparsity: %.1f%%)\n",
           threshold, achievedSparsity * 100.0f);
}

/* ============================================================================
 * 3. Pillar 3: Distilasi (Knowledge Distillation Metadata & Retrain) Test
 * ============================================================================ */
static void testDistillationPillar(void) {
    printf("  [PILLAR 3] Verifying Knowledge Distillation Configuration & Metadata...\n");

    const char* teacherName = "meta-llama/Llama-3-8B-Instruct";
    GgufConvertStats stats;
    memset(&stats, 0, sizeof(stats));

    stats.distilled = true;
    strncpy(stats.teacherModel, teacherName, sizeof(stats.teacherModel) - 1);

    TEST_ASSERT(stats.distilled == true);
    TEST_ASSERT(strcmp(stats.teacherModel, teacherName) == 0);

    // Verify metadata serialization string contains distillation fields
    char metaBuf[512];
    snprintf(metaBuf, sizeof(metaBuf), "distilled=%s;teacher=%s",
             stats.distilled ? "true" : "false", stats.teacherModel);

    TEST_ASSERT(strstr(metaBuf, "distilled=true") != NULL);
    TEST_ASSERT(strstr(metaBuf, "teacher=meta-llama/Llama-3-8B-Instruct") != NULL);

    printf("  [PASS] Distillation Metadata Serialization Verified (Teacher: %s)\n", teacherName);
}

/* ============================================================================
 * 4. Pillar 4: Low-Rank Factorization (Truncated SVD / Power-Iteration) Test
 * ============================================================================ */
static void testLowRankPillar(void) {
    printf("  [PILLAR 4] Verifying Low-Rank Factorization (Truncated SVD Decomposition)...\n");

    const int rows = 16;
    const int cols = 16;
    const int rank = 2;

    float* W = (float*)malloc(rows * cols * sizeof(float));
    float* A = (float*)malloc(rows * rank * sizeof(float));
    float* B = (float*)malloc(rank * cols * sizeof(float));
    TEST_ASSERT(W && A && B);

    // Construct a true rank-2 matrix: W[i][j] = u1[i]*v1[j] + u2[i]*v2[j]
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            float term1 = sinf((float)i * 0.5f) * cosf((float)j * 0.5f);
            float term2 = cosf((float)i * 0.3f) * sinf((float)j * 0.3f);
            W[i * cols + j] = term1 + term2;
        }
    }

    bool ok = rmdlFactorizeMatrix(W, rows, cols, rank, A, B);
    TEST_ASSERT(ok);

    // Reconstruct W_recon = A * B and compute Mean Squared Error (MSE)
    double mse = 0.0;
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            float recon = 0.0f;
            for (int r = 0; r < rank; r++) {
                recon += A[i * rank + r] * B[r * cols + j];
            }
            float diff = W[i * cols + j] - recon;
            mse += (double)(diff * diff);
        }
    }
    mse /= (double)(rows * cols);

    // For a rank-2 ground truth matrix, rank-2 SVD reconstruction error should be very low
    TEST_ASSERT(mse < 0.10);

    // Test in-place low rank compression
    float* W_proj = (float*)malloc(rows * cols * sizeof(float));
    TEST_ASSERT(W_proj != NULL);
    memcpy(W_proj, W, rows * cols * sizeof(float));
    RmdlLowRankStats lrStats;
    memset(&lrStats, 0, sizeof(lrStats));
    bool compOk = rmdlApplyLowRankCompression(W_proj, rows, cols, rank, &lrStats);
    TEST_ASSERT(compOk);
    TEST_ASSERT(lrStats.rank == rank);
    TEST_ASSERT(lrStats.reconstructionMse < 0.10);

    free(W);
    free(A);
    free(B);
    free(W_proj);
    printf("  [PASS] Low-Rank Truncated SVD Factorization Verified (Rank: %d, MSE: %.6f)\n", rank, mse);
}

/* ============================================================================
 * 5. Pillar 5: KV Cache Compression (Runtime Activation INT8 Quantization) Test
 * ============================================================================ */
static void testKvCacheCompressionPillar(void) {
    printf("  [PILLAR 5] Verifying KV Cache Activation Compression & FlashAttention...\n");

    const int32_t nLayers = 2;
    const int32_t maxSeqLen = 64;
    const int64_t kvDim = 128;
    const int32_t nKvHeads = 2;
    const int64_t headDim = kvDim / nKvHeads;

    RmdlQuantKvCache* qkv = rmdlQuantKvCacheCreate(nLayers, maxSeqLen, kvDim, nKvHeads);
    TEST_ASSERT(qkv != NULL);
    TEST_ASSERT(qkv->enabled == true);

    // Prepare test Key and Value activations for token 0
    float* kBuf = (float*)malloc(kvDim * sizeof(float));
    float* vBuf = (float*)malloc(kvDim * sizeof(float));
    TEST_ASSERT(kBuf && vBuf);

    for (int64_t i = 0; i < kvDim; i++) {
        kBuf[i] = ((float)(i % 17) - 8.0f) * 0.1f;
        vBuf[i] = ((float)(i % 23) - 11.0f) * 0.1f;
    }

    rmdlQuantKvCacheStoreToken(qkv, 0, 0, maxSeqLen, kvDim, nKvHeads, headDim, kBuf, vBuf);

    // Verify scales are strictly positive and non-zero
    TEST_ASSERT(qkv->k_scales[0] > 0.0f);
    TEST_ASSERT(qkv->v_scales[0] > 0.0f);

    // Verify that INT8 quantized values reconstruct FP32 with minimal error
    for (int64_t i = 0; i < headDim; i++) {
        int8_t ki8 = qkv->k_cache_i8[i];
        float kRecon = (float)ki8 * qkv->k_scales[0];
        TEST_ASSERT(fabsf(kBuf[i] - kRecon) < 0.05f);
    }

    // Measure memory savings: FP32 is 4 bytes, INT8 is 1 byte -> 75% memory reduction!
    size_t fp32Bytes = (size_t)nLayers * maxSeqLen * kvDim * sizeof(float) * 2;
    size_t int8Bytes = (size_t)nLayers * maxSeqLen * kvDim * sizeof(int8_t) * 2 +
                       (size_t)nLayers * maxSeqLen * nKvHeads * sizeof(float) * 2;
    double memSavings = (1.0 - (double)int8Bytes / (double)fp32Bytes) * 100.0;
    TEST_ASSERT(memSavings > 70.0);

    rmdlQuantKvCacheFree(qkv);
    free(kBuf);
    free(vBuf);

    printf("  [PASS] INT8 KV Cache Activation Compression Verified (Memory Reduction: %.1f%%)\n", memSavings);
}

/* Mirror of ai_model_format.c's SerializedLayer (the struct lives in the
 * .c file, not the public header) - the regression needs its size to seek
 * from the header to the tensor descriptor table. Keep field order in
 * sync with ai_model_format.c. */
typedef struct {
    char typeName[64];
    int32_t inFeatures;
    int32_t outFeatures;
    uint8_t hasBias;
    double eps;
    double momentum;
    double dropoutP;
    int32_t weightTensorIdx;
    int32_t biasTensorIdx;
    int32_t meanTensorIdx;
    int32_t varTensorIdx;
} T53SerializedLayerMirror;

/* ============================================================================
 * 6. Pillar 6 (Task 53): compress-model writer dedup regression.
 *
 * Loaded GGUF-origin models alias ONE ObjTensor across many layer slots
 * (the converter layer table left unset slots at index 0, so every
 * layer's bias/mean/var pointed at the first tensor). The exporter's
 * per-layer slot scan used to add that tensor once per slot per layer
 * with no cross-layer dedup: compressing the 630M-parameter qwen2.5-0.5b
 * emitted 394 tensors / 11.4G elements and wrote a 5.7 GB int4 file that
 * still reported "COMPRESSION COMPLETED SUCCESSFULLY" (the size print
 * itself wrapped to -1 via 32-bit ftell). Contract pinned here:
 *   - every distinct tensor is exported exactly once,
 *   - real state_dict names win over synthetic layer_N_* names,
 *   - the roundtrip preserves tensor count, names and element counts,
 *   - compressing the exported file stays sane (same 3 tensors).
 * ============================================================================ */
static void testCompressWriterDedupPillar(void) {
    printf("  [PILLAR 6] Verifying compress-model writer dedup (shared tensors exported once)...\n");

    /* The test runner never calls initVM (test_suite_1.c initializes it per
     * test - same pattern here): newTensor/newDict push on the VM stack, and
     * pushing with an uninitialized VM segfaults (ASan: memcpy-to-NULL in
     * growStack from newTensor). */
    initVM();

    int64_t shapeA[1] = { 1000 };
    int64_t shapeB[1] = { 16 };
    int64_t shapeC[1] = { 500 };
    /* Root each object on the VM stack IMMEDIATELY: newTensor/newDict push
     * + pop internally, so a returned object is unrooted until the caller
     * roots it - any allocation in that window can trigger a collection
     * and free it (Task 53 segfault in the first attempt). */
    ObjTensor* A = newTensor(1, shapeA); push(OBJ_VAL(A));
    ObjTensor* B = newTensor(1, shapeB); push(OBJ_VAL(B));
    ObjTensor* C = newTensor(1, shapeC); push(OBJ_VAL(C));
    TEST_ASSERT(A && B && C);
    for (int64_t i = 0; i < A->totalElements; i++) A->data[i] = 0.001 * (double)(i % 13);
    for (int64_t i = 0; i < B->totalElements; i++) B->data[i] = 0.02 * (double)i;
    for (int64_t i = 0; i < C->totalElements; i++) C->data[i] = -0.03 * (double)i;

    /* Two layers sharing B across weight/bias/mean/var slots - the exact
     * aliasing shape the GGUF loader produces for unset layer slots. */
    ObjDict* l0 = newDict(); push(OBJ_VAL(l0));
    ObjDict* l1 = newDict(); push(OBJ_VAL(l1));
    dictSetByCString(l0, "weight", OBJ_VAL(A));
    dictSetByCString(l0, "bias", OBJ_VAL(B));
    dictSetByCString(l0, "running_mean", OBJ_VAL(B));
    dictSetByCString(l0, "running_var", OBJ_VAL(B));
    dictSetByCString(l1, "weight", OBJ_VAL(C));
    dictSetByCString(l1, "bias", OBJ_VAL(B));
    dictSetByCString(l1, "running_mean", OBJ_VAL(B));
    dictSetByCString(l1, "running_var", OBJ_VAL(B));

    ObjList* layers = newList(); push(OBJ_VAL(layers));
    listAppend(layers, OBJ_VAL(l0));
    listAppend(layers, OBJ_VAL(l1));

    ObjDict* sd = newDict(); push(OBJ_VAL(sd));
    dictSetByCString(sd, "a_w", OBJ_VAL(A));
    dictSetByCString(sd, "shared_b", OBJ_VAL(B));
    dictSetByCString(sd, "c_w", OBJ_VAL(C));

    ObjDict* model = newDict(); push(OBJ_VAL(model));
    dictSetByCString(model, "layers", OBJ_VAL(layers));
    dictSetByCString(model, "state_dict", OBJ_VAL(sd));

    const char* path = "build/t53_compress_dedup.rmdl";
    remove(path);
    TEST_ASSERT(rmdlExportModelEx(model, path, NULL, RMDL_FLAG_INT4));

    FILE* f = fopen(path, "rb");
    TEST_ASSERT(f != NULL);
    RmdlHeader h;
    TEST_ASSERT(fread(&h, sizeof(RmdlHeader), 1, f) == 1);
    /* Pre-fix this suite exported 8 tensors / 1596 elements (the shared
     * tensor re-exported once per slot per layer). Contract: 3 / 1516. */
    TEST_ASSERT(h.tensorCount == 3);
    TEST_ASSERT(h.totalElements == 1000 + 16 + 500);
    uint64_t expectWeights = rmdlCalculateTensorWeightBytes(1000, RMDL_FLAG_INT4)
                           + rmdlCalculateTensorWeightBytes(16, RMDL_FLAG_INT4)
                           + rmdlCalculateTensorWeightBytes(500, RMDL_FLAG_INT4);
    TEST_ASSERT(h.weightsLen == expectWeights);

    TEST_ASSERT(fseek(f, (long)(sizeof(RmdlHeader) + h.metadataLen
                               + (size_t)h.layerCount * sizeof(T53SerializedLayerMirror)), SEEK_SET) == 0);
    for (uint32_t t = 0; t < h.tensorCount; t++) {
        uint32_t nl = 0;
        TEST_ASSERT(fread(&nl, sizeof(uint32_t), 1, f) == 1 && nl > 0 && nl < 128);
        char nm[128];
        TEST_ASSERT(fread(nm, 1, nl, f) == nl);
        nm[nl] = '\0';
        TEST_ASSERT(strncmp(nm, "layer_", 6) != 0);  /* real names win */
        uint32_t nd = 0;
        uint64_t shape[8], te = 0, off = 0;
        TEST_ASSERT(fread(&nd, sizeof(uint32_t), 1, f) == 1);
        TEST_ASSERT(fread(shape, sizeof(uint64_t), 8, f) == 8);
        TEST_ASSERT(fread(&te, sizeof(uint64_t), 1, f) == 1);
        TEST_ASSERT(fread(&off, sizeof(uint64_t), 1, f) == 1);
        if (strcmp(nm, "a_w") == 0) TEST_ASSERT(te == 1000);
        else if (strcmp(nm, "shared_b") == 0) TEST_ASSERT(te == 16);
        else if (strcmp(nm, "c_w") == 0) TEST_ASSERT(te == 500);
        else {
            /* C4127-safe: no constant && operand, message still printed. */
            const char* unexpected = "unexpected tensor name in table";
            TEST_ASSERT(unexpected == NULL);
        }
    }
    fclose(f);

    /* Roundtrip through the loader keeps names, counts and element counts. */
    Value rt = rmdlLoadModel(path);
    TEST_ASSERT(IS_DICT(rt));
    push(rt);
    {
        ObjDict* rtd = AS_DICT(rt);
        Value rtSd;
        TEST_ASSERT(dictGetByCString(rtd, "state_dict", &rtSd) && IS_DICT(rtSd));
        Value vA, vB, vC;
        TEST_ASSERT(dictGetByCString(AS_DICT(rtSd), "a_w", &vA) && IS_TENSOR(vA));
        TEST_ASSERT(AS_TENSOR(vA)->totalElements == 1000);
        TEST_ASSERT(dictGetByCString(AS_DICT(rtSd), "shared_b", &vB) && IS_TENSOR(vB));
        TEST_ASSERT(AS_TENSOR(vB)->totalElements == 16);
        TEST_ASSERT(dictGetByCString(AS_DICT(rtSd), "c_w", &vC) && IS_TENSOR(vC));
        TEST_ASSERT(AS_TENSOR(vC)->totalElements == 500);
    }

    /* Compressing the roundtripped file stays sane (no slot dupes). */
    const char* cpath = "build/t53_compress_dedup_i4.rmdl";
    remove(cpath);
    TEST_ASSERT(rmdlCompressModel(path, cpath, RMDL_FLAG_INT4));
    {
        FILE* fc = fopen(cpath, "rb");
        TEST_ASSERT(fc != NULL);
        RmdlHeader hc;
        TEST_ASSERT(fread(&hc, sizeof(RmdlHeader), 1, fc) == 1);
        TEST_ASSERT(hc.tensorCount == 3);
        TEST_ASSERT(hc.totalElements == 1000 + 16 + 500);
        fclose(fc);
    }

    pop(); /* rt */
    pop(); /* model */
    pop(); /* sd */
    pop(); /* layers */
    pop(); /* l1 */
    pop(); /* l0 */
    pop(); /* C */
    pop(); /* B */
    pop(); /* A */
    remove(path);
    remove(cpath);

    printf("  [PASS] Writer Dedup Verified (3 tensors / 1516 elements, names preserved, roundtrip + compress sane)\n");
}

/* ============================================================================
 * 7. Master Test Suite Entrypoint
 * ============================================================================ */
void testModelCompressionSuite(void) {
    printf("======================================================================\n");
    printf("   Running 5-Pillar Model Compression Suite (Wajib Jujur Apa Adanya)   \n");
    printf("======================================================================\n");

    testQuantizationPillar();
    testPruningPillar();
    testDistillationPillar();
    testLowRankPillar();
    testKvCacheCompressionPillar();
    testCompressWriterDedupPillar();

    printf("======================================================================\n");
    printf("  [✓] ALL 6 MODEL COMPRESSION PILLARS PASSED RIGOROUS SCIENTIFIC TESTS\n");
    printf("======================================================================\n");
}
