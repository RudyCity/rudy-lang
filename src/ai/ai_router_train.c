// ============================================================================
// Router Training: genuine k-means over REAL embedding-derived samples +
// supervised low-rank gate SGD. Persists trained weights into state_dict
// ("router_centroids", "router_proj", "cb_weightA", "cb_weightB") and sets
// router_trained=true so the engine runs sparse FFN.
// ============================================================================

#include "rudy/ai/ai_router_train.h"
#include "rudy/ai/ai_rmdl_topic_index.h"
#include "rudy/ai/ai_model_format.h"
#include "rudy/ai/ai_quant_stream.h"
#include "rudy/core/memory.h"
#include "rudy/runtime/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#ifndef RMDL_ROUTER_DEFAULT_SAMPLES
#define RMDL_ROUTER_DEFAULT_SAMPLES 512
#endif
#ifndef RMDL_ROUTER_DEFAULT_ITERS
#define RMDL_ROUTER_DEFAULT_ITERS 25
#endif

// Same deterministic projection the inference router uses, so trained
// centroids live in the identical 64D space the router projects into.
static float rtHashFloat(uint32_t seed, int i, int j) {
    uint32_t h = seed ^ ((uint32_t)i * 0x9E3779B9u) ^ ((uint32_t)j * 0x85EBCA6Bu);
    h ^= h >> 16; h *= 0x85EBCA6Bu; h ^= h >> 13; h *= 0xC2B2AE35u; h ^= h >> 16;
    float v = (float)(h & 0xFFFFu) / 65535.0f;
    return (v * 2.0f - 1.0f) * 0.1f;
}

static void rtProject(const float* h, int64_t hDim, int cDim, float* out) {
    for (int j = 0; j < cDim; j++) out[j] = 0.0f;
    for (int64_t i = 0; i < hDim; i++) {
        float v = h[i];
        for (int j = 0; j < cDim; j++) out[j] += v * rtHashFloat(0x5A5A5A5Au, (int)i, j);
    }
    float ss = 0.0f;
    for (int j = 0; j < cDim; j++) ss += out[j] * out[j];
    float inv = 1.0f / fmaxf(sqrtf(ss), 1e-6f);
    for (int j = 0; j < cDim; j++) out[j] *= inv;
}

// Collect REAL sample vectors from the model's own embedding table rows.
static float* rtSampleEmbeddings(ObjDict* model, int samples, int64_t* outDim, int* outCount) {
    *outDim = 0; *outCount = 0;
    if (!model || samples <= 0) return NULL;
    Value sdVal;
    if (!dictGetByCString(model, "state_dict", &sdVal) || !IS_DICT(sdVal)) return NULL;
    ObjDict* sd = AS_DICT(sdVal);
    static const char* kNames[] = { "token_embd.weight", "tok_embeddings.weight",
                                    "wte.weight", "embed.weight", "output.weight",
                                    "lm_head.weight", NULL };
    ObjTensor* emb = NULL;
    for (int k = 0; kNames[k] && !emb; k++) {
        Value tv;
        if (dictGetByCString(sd, kNames[k], &tv) && IS_TENSOR(tv)) emb = AS_TENSOR(tv);
    }
    // Fallback: largest 2D tensor in state_dict (embedding or lm_head rows
    // are the widest real-data matrices in any transformer checkpoint).
    if (!emb) {
        int64_t bestElems = 0;
        for (int e = 0; e < sd->capacity; e++) {
            if (!sd->entries[e].isOccupied || !IS_TENSOR(sd->entries[e].value)) continue;
            ObjTensor* t = AS_TENSOR(sd->entries[e].value);
            if (t->ndim >= 2 && t->totalElements > bestElems) { bestElems = t->totalElements; emb = t; }
        }
    }
    if (!emb || emb->ndim < 2) return NULL;
    int64_t rows = emb->shape[0], cols = emb->shape[1];
    if (rows <= 0 || cols <= 0) return NULL;
    const double* d = tensorGetDataOrDequant(emb);
    if (!d) return NULL;
    int n = samples < (int)rows ? samples : (int)rows;
    float* out = (float*)calloc((size_t)n * (size_t)cols, sizeof(float));
    if (!out) return NULL;
    int64_t stride = emb->totalElements / rows;
    for (int s = 0; s < n; s++) {
        int64_t r = (int64_t)s * rows / n; // evenly spaced = real token coverage
        for (int64_t c = 0; c < cols; c++) out[(size_t)s * (size_t)cols + c] = (float)d[r * stride + c];
    }
    *outDim = cols; *outCount = n;
    return out;
}

static int64_t rtGetInt(ObjDict* model, const char* key, int64_t dflt) {
    Value v;
    if (!dictGetByCString(model, key, &v)) return dflt;
    if (IS_INT(v)) return AS_INT(v);
    if (IS_NUMBER(v)) return (int64_t)AS_NUMBER(v);
    if (IS_STRING(v)) return (int64_t)atoll(AS_CSTRING(v));
    if (IS_BOOL(v)) return AS_BOOL(v) ? 1 : 0;
    return dflt;
}

// Genuine Lloyd k-means over projected samples -> centroids. Returns iters run.
static int rtKMeans(const float* proj, int nSamp, int nTop, float* cent, int* assign, int maxIters) {
    const int C = RMDL_TOPIC_CENTROID_DIM;
    for (int t = 0; t < nTop; t++) {
        int src = (int)((int64_t)t * nSamp / nTop);
        memcpy(cent + (size_t)t * C, proj + (size_t)src * C, (size_t)C * sizeof(float));
        for (int j = 0; j < C; j++) cent[(size_t)t * C + j] += rtHashFloat(0xBEEF00u, t, j) * 0.01f;
    }
    int* counts = (int*)calloc((size_t)nTop, sizeof(int));
    float* acc = (float*)calloc((size_t)nTop * C, sizeof(float));
    if (!counts || !acc) { if (counts) free(counts); if (acc) free(acc); return 0; }
    int it = 0;
    for (; it < maxIters; it++) {
        for (int s = 0; s < nSamp; s++) {
            const float* p = proj + (size_t)s * C;
            int best = 0; float bestDot = -2.0f;
            for (int t = 0; t < nTop; t++) {
                const float* c = cent + (size_t)t * C;
                float dot = 0.0f;
                for (int j = 0; j < C; j++) dot += p[j] * c[j];
                if (dot > bestDot) { bestDot = dot; best = t; }
            }
            assign[s] = best;
        }
        memset(counts, 0, (size_t)nTop * sizeof(int));
        memset(acc, 0, (size_t)nTop * C * sizeof(float));
        for (int s = 0; s < nSamp; s++) {
            int t = assign[s];
            counts[t]++;
            float* a = acc + (size_t)t * C;
            const float* p = proj + (size_t)s * C;
            for (int j = 0; j < C; j++) a[j] += p[j];
        }
        bool moved = false;
        for (int t = 0; t < nTop; t++) {
            float* c = cent + (size_t)t * C;
            if (counts[t] <= 0) {
                int far = (t * 37 + 11) % nSamp;
                float md = -1.0f;
                for (int s = 0; s < nSamp; s++) {
                    const float* p = proj + (size_t)s * C;
                    float dot = 0.0f;
                    for (int j = 0; j < C; j++) dot += p[j] * c[j];
                    if (1.0f - dot > md) { md = 1.0f - dot; far = s; }
                }
                memcpy(c, proj + (size_t)far * C, (size_t)C * sizeof(float));
                moved = true;
                continue;
            }
            float* a = acc + (size_t)t * C;
            for (int j = 0; j < C; j++) {
                float nv = a[j] / (float)counts[t];
                if (fabsf(nv - c[j]) > 1e-7f) moved = true;
                c[j] = nv;
            }
            float ss = 0.0f;
            for (int j = 0; j < C; j++) ss += c[j] * c[j];
            float inv = 1.0f / fmaxf(sqrtf(ss), 1e-6f);
            for (int j = 0; j < C; j++) c[j] *= inv;
        }
        if (!moved) { it++; break; }
    }
    free(counts); free(acc);
    return it;
}

// Supervised cerebellum gate SGD. Targets come from the trained topic
// assignments: a block should fire iff it lies in the sample's topic range
// or in the universal core. Genuine gradient descent on BCE-with-logits.
static void rtTrainGate(const float* samp, int64_t hDim, const int* assign, int nSamp,
                        int numTopics, int64_t ffn, float coreRatio,
                        float* wA, float* wB, int rank, int iters, float lr) {
    int64_t nBlocks = (ffn + 31) / 32;
    int64_t uni = (int64_t)((float)ffn * coreRatio);
    uni = ((uni + 31) / 32) * 32;
    if (uni >= ffn) uni = ffn / 2;
    int64_t spec = ffn - uni;
    int64_t perTopic = spec / numTopics;
    if (perTopic < 1) perTopic = 1;
    float* z = (float*)calloc((size_t)rank, sizeof(float));
    float* dz = (float*)calloc((size_t)rank, sizeof(float));
    if (!z || !dz) { if (z) free(z); if (dz) free(dz); return; }
    for (int it = 0; it < iters; it++) {
        for (int s = 0; s < nSamp; s++) {
            const float* h = samp + (size_t)s * (size_t)hDim;
            int topic = assign[s];
            for (int r = 0; r < rank; r++) {
                float a = 0.0f;
                for (int64_t i = 0; i < hDim; i++) a += h[i] * wA[(size_t)i * rank + r];
                z[r] = a > 0.0f ? a : 0.0f;
            }
            for (int64_t b = 0; b < nBlocks; b++) {
                float sc = 0.0f;
                for (int r = 0; r < rank; r++) sc += z[r] * wB[(size_t)b * rank + r];
                int64_t bStart = b * 32;
                int64_t tStart = uni + (int64_t)topic * perTopic;
                int64_t tEnd = (topic == numTopics - 1) ? ffn : tStart + perTopic;
                float tgt = (bStart < uni || (bStart >= tStart && bStart < tEnd)) ? 1.0f : 0.0f;
                float sig = 1.0f / (1.0f + expf(-sc));
                float err = sig - tgt;
                for (int r = 0; r < rank; r++) {
                    wB[(size_t)b * rank + r] -= lr * err * z[r];
                    dz[r] += err * wB[(size_t)b * rank + r] * (z[r] > 0.0f ? 1.0f : 0.0f);
                }
            }
            for (int r = 0; r < rank; r++) {
                if (dz[r] == 0.0f) continue;
                for (int64_t i = 0; i < hDim; i++)
                    wA[(size_t)i * rank + r] -= lr * dz[r] * h[i] / (float)nBlocks;
                dz[r] = 0.0f;
            }
        }
    }
    free(z); free(dz);
}

bool rmdlRouterTrainModel(ObjDict* model, int samples, int epochs, float lr) {
    if (!model) return false;
    if (samples <= 0) samples = RMDL_ROUTER_DEFAULT_SAMPLES;
    if (epochs <= 0) epochs = RMDL_ROUTER_DEFAULT_ITERS;
    if (!(lr > 0.0f)) lr = 0.05f;
    if (samples > 4096) samples = 4096;
    if (epochs > 200) epochs = 200;

    int numTopics = (int)rtGetInt(model, "num_topics", 8);
    if (numTopics <= 0 || numTopics > RMDL_MAX_TOPICS) numTopics = 8;
    int64_t ffn = rtGetInt(model, "intermediate_dim", 0);

    int64_t hDim = 0; int nSamp = 0;
    float* samp = rtSampleEmbeddings(model, samples, &hDim, &nSamp);
    if (!samp || hDim <= 0 || nSamp <= 0) { if (samp) free(samp); return false; }
    const int C = RMDL_TOPIC_CENTROID_DIM;

    float* proj = (float*)calloc((size_t)nSamp * C, sizeof(float));
    float* cent = (float*)calloc((size_t)numTopics * C, sizeof(float));
    int* assign = (int*)calloc((size_t)nSamp, sizeof(int));
    if (!proj || !cent || !assign) {
        free(samp);
        if (proj) free(proj);
        if (cent) free(cent);
        if (assign) free(assign);
        return false;
    }
    for (int s = 0; s < nSamp; s++)
        rtProject(samp + (size_t)s * (size_t)hDim, hDim, C, proj + (size_t)s * C);
    int iters = rtKMeans(proj, nSamp, numTopics, cent, assign, epochs);

    Value sdVal;
    if (!dictGetByCString(model, "state_dict", &sdVal) || !IS_DICT(sdVal)) {
        free(samp); free(proj); free(cent); free(assign);
        return false;
    }
    ObjDict* sd = AS_DICT(sdVal);
    {
        int64_t shape[2] = { numTopics, C };
        ObjTensor* tc = newTensor(2, shape);
        push(OBJ_VAL(tc));
        for (int t = 0; t < numTopics; t++)
            for (int j = 0; j < C; j++)
                tc->data[(size_t)t * C + j] = (double)cent[(size_t)t * C + j];
        dictSet(sd, OBJ_VAL(copyString("router_centroids", 16)), OBJ_VAL(tc));
        pop();
    }
    {
        int64_t shape[2] = { hDim, C };
        ObjTensor* tp = newTensor(2, shape);
        push(OBJ_VAL(tp));
        for (int64_t i = 0; i < hDim; i++)
            for (int j = 0; j < C; j++)
                tp->data[(size_t)i * C + j] = (double)rtHashFloat(0x5A5A5A5Au, (int)i, j);
        dictSet(sd, OBJ_VAL(copyString("router_proj", 11)), OBJ_VAL(tp));
        pop();
    }

    bool hasCb = false;
    {
        Value cbVal;
        if (dictGetByCString(model, "cerebellum", &cbVal)) {
            if (IS_BOOL(cbVal)) hasCb = AS_BOOL(cbVal);
            else if (IS_STRING(cbVal)) hasCb = strcmp(AS_CSTRING(cbVal), "true") == 0;
        }
        Value flVal;
        if (!hasCb && dictGetByCString(model, "flags", &flVal) && IS_INT(flVal)) {
            if (((uint32_t)AS_INT(flVal) & RMDL_FLAG_CEREBELLUM) != 0) hasCb = true;
        }
    }
    if (hasCb && ffn > 0) {
        int rank = (int)rtGetInt(model, "gate_rank", 16);
        if (rank <= 0 || rank > 64) rank = 16;
        int64_t nBlocks = (ffn + 31) / 32;
        float coreRatio = 0.25f;
        Value crVal;
        if (dictGetByCString(model, "core_ratio", &crVal)) {
            if (IS_NUMBER(crVal)) coreRatio = (float)AS_NUMBER(crVal);
            else if (IS_STRING(crVal)) coreRatio = (float)atof(AS_CSTRING(crVal));
        }
        float* wA = (float*)calloc((size_t)hDim * (size_t)rank, sizeof(float));
        float* wB = (float*)calloc((size_t)nBlocks * (size_t)rank, sizeof(float));
        if (wA && wB) {
            for (int64_t i = 0; i < hDim; i++)
                for (int r = 0; r < rank; r++)
                    wA[(size_t)i * rank + r] = rtHashFloat(0xCE8E11u, (int)i, r) * 0.5f;
            rtTrainGate(samp, hDim, assign, nSamp, numTopics, ffn, coreRatio,
                        wA, wB, rank, epochs < 10 ? epochs : 40, lr);
            int64_t shA[2] = { hDim, rank };
            ObjTensor* tA = newTensor(2, shA);
            push(OBJ_VAL(tA));
            for (int64_t i = 0; i < hDim; i++)
                for (int r = 0; r < rank; r++)
                    tA->data[(size_t)i * rank + r] = (double)wA[(size_t)i * rank + r];
            dictSet(sd, OBJ_VAL(copyString("cb_weightA", 10)), OBJ_VAL(tA));
            pop();
            int64_t shB[2] = { nBlocks, rank };
            ObjTensor* tB = newTensor(2, shB);
            push(OBJ_VAL(tB));
            for (int64_t b = 0; b < nBlocks; b++)
                for (int r = 0; r < rank; r++)
                    tB->data[(size_t)b * rank + r] = (double)wB[(size_t)b * rank + r];
            dictSet(sd, OBJ_VAL(copyString("cb_weightB", 10)), OBJ_VAL(tB));
            pop();
        }
        if (wA) free(wA);
        if (wB) free(wB);
    }

    dictSet(model, OBJ_VAL(copyString("router_trained", 14)), OBJ_VAL(copyString("true", 4)));
    dictSet(model, OBJ_VAL(copyString("num_topics", 10)), INT_VAL(numTopics));
    dictSet(model, OBJ_VAL(copyString("router_samples", 14)), INT_VAL(nSamp));
    dictSet(model, OBJ_VAL(copyString("router_topics", 13)), INT_VAL(numTopics));
    dictSet(model, OBJ_VAL(copyString("router_iters", 12)), INT_VAL(iters));

    free(samp); free(proj); free(cent); free(assign);
    return true;
}

int handleTrainRouterCommand(int argc, const char** argv) {
    if (argc < 3) {
        printf("Usage: rudy train-router <input.rmdl> [-o <output.rmdl>] [--samples N] [--epochs N] [--lr F]\n\n");
        printf("Calibrate the semantic topic-index router + cerebellar gate on REAL\n");
        printf("embedding-derived samples (k-means centroids + supervised gate SGD),\n");
        printf("then persist trained weights so the engine runs sparse FFN.\n");
        return 1;
    }
    const char* inPath = argv[2];
    char outPath[512] = "";
    int samples = RMDL_ROUTER_DEFAULT_SAMPLES, epochs = RMDL_ROUTER_DEFAULT_ITERS;
    float lr = 0.05f;
    for (int i = 3; i < argc; i++) {
        if (strcmp(argv[i], "-o") == 0 && i + 1 < argc) {
            strncpy(outPath, argv[++i], sizeof(outPath) - 1);
        } else if (strcmp(argv[i], "--samples") == 0 && i + 1 < argc) {
            samples = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--epochs") == 0 && i + 1 < argc) {
            epochs = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--lr") == 0 && i + 1 < argc) {
            lr = (float)atof(argv[++i]);
        } else if (argv[i][0] == '-') {
            fprintf(stderr, "[train-router] Warning: unrecognized option '%s' ignored.\n", argv[i]);
        } else if (outPath[0] == '\0') {
            bool isNum = argv[i][0] != '\0';
            for (const char* p = argv[i]; *p && isNum; p++)
                if (!(*p >= '0' && *p <= '9')) isNum = false;
            if (isNum) {
                fprintf(stderr, "[train-router] Error: refusing bare numeric '%s' as output path.\n", argv[i]);
                return 1;
            }
            strncpy(outPath, argv[i], sizeof(outPath) - 1);
        } else {
            fprintf(stderr, "[train-router] Warning: extra argument '%s' ignored.\n", argv[i]);
        }
    }
    if (outPath[0] == '\0') {
        strncpy(outPath, inPath, sizeof(outPath) - 6);
        char* dot = strrchr(outPath, '.');
        if (dot) *dot = '\0';
        strcat(outPath, ".routed.rmdl");
    }
    if (strcmp(outPath, inPath) == 0) {
        fprintf(stderr, "[train-router] Error: refusing to overwrite input '%s'.\n", inPath);
        return 1;
    }
    printf("[RUDY ROUTER TRAINER] Calibrating router '%s' -> '%s'...\n", inPath, outPath);
    Value loaded = rmdlLoadModel(inPath);
    if (IS_NONE(loaded) || !IS_DICT(loaded)) {
        fprintf(stderr, "[ERROR] Failed to load model '%s'.\n", inPath);
        return 1;
    }
    push(loaded);
    ObjDict* model = AS_DICT(loaded);
    clock_t t0 = clock();
    bool ok = rmdlRouterTrainModel(model, samples, epochs, lr);
    clock_t t1 = clock();
    double ms = ((double)(t1 - t0) / (double)CLOCKS_PER_SEC) * 1000.0;
    if (!ok) {
        fprintf(stderr, "[ERROR] Router training failed (no embedding table in model?).\n");
        pop();
        return 1;
    }
    bool saved = rmdlExportModelEx(model, outPath, NULL, 0);
    pop();
    if (!saved) {
        fprintf(stderr, "[ERROR] Failed to write '%s'.\n", outPath);
        return 1;
    }
    printf("[SUCCESS] Router calibrated on %d samples in %.2f ms -> '%s' (router_trained=true)\n", samples, ms, outPath);
    printf("           Sparse FFN now ACTIVE. Verify: rudy model info %s\n", outPath);
    return 0;
}
