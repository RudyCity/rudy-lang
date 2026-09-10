#include "rudy/ai/ai_lora_svd.h"
#include "rudy/ai/ai_rmdl_lora.h"
#include "rudy/ai/ai_model_format.h"
#include "rudy/ai/ai_quant_stream.h"
#include "rudy/core/object.h"
#include "rudy/core/table.h"
#include "rudy/core/memory.h"
#include "rudy/runtime/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#ifdef _OPENMP
#include <omp.h>
#endif

/* Low-level Randomized Truncated SVD via Power Iteration in ANSI C11 */
void rmdlTruncatedSvd(const float* E, int m, int n, int r, float* outB, float* outA) {
    if (!E || !outB || !outA || m <= 0 || n <= 0 || r <= 0) return;
    if (r > m) r = m;
    if (r > n) r = n;

    /* 1. Generate Gaussian/Uniform test matrix Omega [n x r] */
    float* Omega = (float*)malloc((size_t)n * (size_t)r * sizeof(float));
    float* Y = (float*)malloc((size_t)m * (size_t)r * sizeof(float));
    float* Z = (float*)malloc((size_t)n * (size_t)r * sizeof(float));
    if (!Omega || !Y || !Z) {
        if (Omega) free(Omega);
        if (Y) free(Y);
        if (Z) free(Z);
        return;
    }

    uint32_t seed = 1337;
    for (int i = 0; i < n * r; i++) {
        seed = seed * 1664525u + 1013904223u;
        float u1 = (float)(seed & 0xFFFF) / 65536.0f + 1e-7f;
        seed = seed * 1664525u + 1013904223u;
        float u2 = (float)(seed & 0xFFFF) / 65536.0f;
        Omega[i] = sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2);
    }

    /* 2. Sample matrix Y = E * Omega [m x r] */
    int i, j, k;
    #pragma omp parallel for private(j, k)
    for (i = 0; i < m; i++) {
        const float* eRow = E + (size_t)i * (size_t)n;
        for (k = 0; k < r; k++) {
            double sum = 0.0;
            for (j = 0; j < n; j++) {
                sum += (double)eRow[j] * (double)Omega[j * r + k];
            }
            Y[i * r + k] = (float)sum;
        }
    }

    /* Column normalization before power iteration prevents dynamic range overflow */
    for (k = 0; k < r; k++) {
        double colNormSq = 0.0;
        for (i = 0; i < m; i++) colNormSq += (double)Y[i * r + k] * (double)Y[i * r + k];
        float invNorm = (colNormSq > 1e-12) ? (float)(1.0 / sqrt(colNormSq)) : 0.0f;
        for (i = 0; i < m; i++) Y[i * r + k] *= invNorm;
    }

    /* 3. Subspace Power Iteration: Z = E^T * Y [n x r], then Y = E * Z [m x r] */
    #pragma omp parallel for private(k, i)
    for (j = 0; j < n; j++) {
        for (k = 0; k < r; k++) {
            double sum = 0.0;
            for (i = 0; i < m; i++) {
                sum += (double)E[(size_t)i * (size_t)n + j] * (double)Y[i * r + k];
            }
            Z[j * r + k] = (float)sum;
        }
    }

    for (k = 0; k < r; k++) {
        double colNormSq = 0.0;
        for (j = 0; j < n; j++) colNormSq += (double)Z[j * r + k] * (double)Z[j * r + k];
        float invNorm = (colNormSq > 1e-12) ? (float)(1.0 / sqrt(colNormSq)) : 0.0f;
        for (j = 0; j < n; j++) Z[j * r + k] *= invNorm;
    }

    #pragma omp parallel for private(k, j)
    for (i = 0; i < m; i++) {
        const float* eRow = E + (size_t)i * (size_t)n;
        for (k = 0; k < r; k++) {
            double sum = 0.0;
            for (j = 0; j < n; j++) {
                sum += (double)eRow[j] * (double)Z[j * r + k];
            }
            Y[i * r + k] = (float)sum;
        }
    }

    /* 4. Modified Gram-Schmidt Orthonormalization: Y -> Q [m x r] */
    for (k = 0; k < r; k++) {
        for (j = 0; j < k; j++) {
            double dot = 0.0;
            for (i = 0; i < m; i++) {
                dot += (double)Y[i * r + j] * (double)Y[i * r + k];
            }
            for (i = 0; i < m; i++) {
                Y[i * r + k] -= (float)dot * Y[i * r + j];
            }
        }
        double normSq = 0.0;
        for (i = 0; i < m; i++) {
            normSq += (double)Y[i * r + k] * (double)Y[i * r + k];
        }
        float invNorm = (normSq > 1e-12) ? (float)(1.0 / sqrt(normSq)) : 0.0f;
        for (i = 0; i < m; i++) {
            Y[i * r + k] *= invNorm;
        }
    }

    /* 5. Set B = Q [m x r] */
    for (i = 0; i < m; i++) {
        for (k = 0; k < r; k++) {
            outB[i * r + k] = Y[i * r + k];
        }
    }

    /* 6. Form A = Q^T * E [r x n] */
    #pragma omp parallel for private(j, i)
    for (k = 0; k < r; k++) {
        for (j = 0; j < n; j++) {
            double sum = 0.0;
            for (i = 0; i < m; i++) {
                sum += (double)Y[i * r + k] * (double)E[(size_t)i * (size_t)n + j];
            }
            outA[k * n + j] = (float)sum;
        }
    }

    free(Omega);
    free(Y);
    free(Z);
}

static ObjTensor* getTensorFromDict(ObjDict* stateDict, const char* name) {
    if (!stateDict || !name) return NULL;
    Value val;
    if (dictGetByCString(stateDict, name, &val) && IS_TENSOR(val)) {
        return AS_TENSOR(val);
    }
    return NULL;
}

static bool extractProjectionSvd(ObjTensor* tTeach, ObjTensor* tStud,
                                 RmdlLoraProjection* proj, int rank,
                                 double* inOutRmseBefore, double* inOutRmseAfter) {
    if (!tTeach || !tStud || !proj || rank <= 0) return false;
    if (tTeach->ndim < 2 || tStud->ndim < 2) return false;

    /* In RMDL/GGUF format: shape[0] is in_features (cols), shape[1] is out_features (rows) */
    int inDim = (int)tTeach->shape[0];
    int outDim = (int)tTeach->shape[1];
    size_t total = (size_t)outDim * (size_t)inDim;
    if (total == 0) return false;

    const double* dTeach = tensorGetDataOrDequant(tTeach);
    if (!dTeach) return false;

    float* tBuf = (float*)malloc(total * sizeof(float));
    if (!tBuf) return false;
    for (size_t i = 0; i < total; i++) tBuf[i] = (float)dTeach[i];

    const double* dStud = tensorGetDataOrDequant(tStud);
    if (!dStud) { free(tBuf); return false; }

    float* E = (float*)malloc(total * sizeof(float));
    if (!E) { free(tBuf); return false; }

    double sumSqDiff = 0.0;
    for (size_t i = 0; i < total; i++) {
        float diff = tBuf[i] - (float)dStud[i];
        if (isnan(diff) || isinf(diff)) diff = 0.0f;
        E[i] = diff;
        sumSqDiff += (double)diff * (double)diff;
    }
    double rmseBefore = sqrt(sumSqDiff / (double)total);

    /* Allocate LoRA projection matrices (scale=1.0 since BA directly decomposes residual E) */
    rmdlLoraInitProjection(proj, inDim, outDim, rank, 1.0f);

    /* Compute Low-Rank SVD: E [m x n] ≈ B [m x r] * A [r x n] */
    rmdlTruncatedSvd(E, outDim, inDim, rank, proj->b, proj->a);

    /* Compute Residual RMSE After SVD adaptation: E_res = E - B * A */
    double sumSqAfter = 0.0;
    for (int i = 0; i < outDim; i++) {
        for (int j = 0; j < inDim; j++) {
            double approx = 0.0;
            for (int k = 0; k < rank; k++) {
                approx += (double)proj->b[i * rank + k] * (double)proj->a[k * inDim + j];
            }
            double residual = (double)E[(size_t)i * (size_t)inDim + j] - approx;
            if (isnan(residual) || isinf(residual)) residual = 0.0;
            sumSqAfter += residual * residual;
        }
    }
    double rmseAfter = sqrt(sumSqAfter / (double)total);

    if (inOutRmseBefore) *inOutRmseBefore += rmseBefore;
    if (inOutRmseAfter) *inOutRmseAfter += rmseAfter;

    free(tBuf);
    free(E);
    return true;
}

bool rmdlExtractLoraSvd(const char* studentPath,
                        const char* teacherPath,
                        const char* outLoraPath,
                        int rank,
                        RmdlLoraSvdStats* stats) {
    if (!studentPath || !teacherPath || !outLoraPath) return false;
    if (rank <= 0) rank = 4;

    clock_t t0 = clock();
    printf("[SVD Extractor] Loading Student Model: '%s'...\n", studentPath);
    Value studVal = rmdlLoadModel(studentPath);
    if (IS_NONE(studVal) || !IS_DICT(studVal)) {
        fprintf(stderr, "[SVD Extractor] Error: Failed to load student model '%s'\n", studentPath);
        return false;
    }
    push(studVal);
    ObjDict* studDict = AS_DICT(studVal);

    printf("[SVD Extractor] Loading Teacher Model: '%s'...\n", teacherPath);
    Value teachVal = rmdlLoadModel(teacherPath);
    if (IS_NONE(teachVal) || !IS_DICT(teachVal)) {
        fprintf(stderr, "[SVD Extractor] Error: Failed to load teacher model '%s'\n", teacherPath);
        pop(); // studVal
        return false;
    }
    push(teachVal);
    ObjDict* teachDict = AS_DICT(teachVal);

    ObjDict* studState = NULL;
    ObjDict* teachState = NULL;
    Value sdVal;
    if (dictGetByCString(studDict, "state_dict", &sdVal) && IS_DICT(sdVal)) studState = AS_DICT(sdVal);
    else if (dictGetByCString(studDict, "tensors", &sdVal) && IS_DICT(sdVal)) studState = AS_DICT(sdVal);

    if (dictGetByCString(teachDict, "state_dict", &sdVal) && IS_DICT(sdVal)) teachState = AS_DICT(sdVal);
    else if (dictGetByCString(teachDict, "tensors", &sdVal) && IS_DICT(sdVal)) teachState = AS_DICT(sdVal);

    if (!studState || !teachState) {
        fprintf(stderr, "[SVD Extractor] Error: Missing state_dict in models\n");
        pop(); pop();
        return false;
    }

    int nLayers = 32;
    Value vL;
    if (dictGetByCString(studDict, "layers", &vL) && IS_INT(vL)) nLayers = (int)AS_INT(vL);
    if (nLayers > RMDL_LORA_MAX_LAYERS) nLayers = RMDL_LORA_MAX_LAYERS;

    RmdlLoraAdapter* adapter = rmdlLoraCreate(nLayers, rank, (float)rank);
    if (!adapter) {
        pop(); pop();
        return false;
    }

    printf("[SVD Extractor] Extracting Truncated SVD Residuals (Rank=%d, Alpha=%.1f, Layers=%d)...\n",
           rank, (float)rank, nLayers);

    double totalRmseBefore = 0.0;
    double totalRmseAfter = 0.0;
    int projectionsProcessed = 0;

    const char* projNames[9] = {
        "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_qkv.weight",
        "attn_output.weight", "ssm_out.weight",
        "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"
    };

    for (int l = 0; l < nLayers; l++) {
        RmdlLoraLayer* ll = &adapter->layers[l];
        RmdlLoraProjection* projs[9] = {
            &ll->q_proj, &ll->k_proj, &ll->v_proj, &ll->qkv_proj,
            &ll->out_proj, &ll->ssm_out,
            &ll->gate_proj, &ll->up_proj, &ll->down_proj
        };

        for (int p = 0; p < 9; p++) {
            char tName[128];
            snprintf(tName, sizeof(tName), "blk.%d.%s", l, projNames[p]);
            ObjTensor* tT = getTensorFromDict(teachState, tName);
            ObjTensor* tS = getTensorFromDict(studState, tName);

            if (tT && tS) {
                if (extractProjectionSvd(tT, tS, projs[p], rank, &totalRmseBefore, &totalRmseAfter)) {
                    projectionsProcessed++;
                }
            }
        }
        if ((l + 1) % 4 == 0 || l == nLayers - 1) {
            printf("  -> Processed %2d/%2d layers (%d projections factored)...\n",
                   l + 1, nLayers, projectionsProcessed);
        }
    }

    printf("[SVD Extractor] Saving SVD Residual Adapter to '%s'...\n", outLoraPath);
    bool saved = rmdlLoraSave(adapter, outLoraPath);

    double dur = ((double)(clock() - t0) / CLOCKS_PER_SEC) * 1000.0;
    if (stats) {
        strncpy(stats->studentPath, studentPath, sizeof(stats->studentPath) - 1);
        strncpy(stats->teacherPath, teacherPath, sizeof(stats->teacherPath) - 1);
        strncpy(stats->outputPath, outLoraPath, sizeof(stats->outputPath) - 1);
        stats->rank = rank;
        stats->layersProcessed = nLayers;
        stats->residualRmseBefore = projectionsProcessed > 0 ? (totalRmseBefore / projectionsProcessed) : 0.0;
        stats->residualRmseAfter = projectionsProcessed > 0 ? (totalRmseAfter / projectionsProcessed) : 0.0;
        stats->durationMs = dur;
    }

    printf("[SVD Extractor] COMPLETED SUCCESSFULLY:\n");
    printf("  * Total Projections Factored : %d\n", projectionsProcessed);
    printf("  * Avg Error RMSE Before SVD  : %.5f\n", projectionsProcessed > 0 ? (totalRmseBefore / projectionsProcessed) : 0.0);
    printf("  * Avg Error RMSE After SVD   : %.5f\n", projectionsProcessed > 0 ? (totalRmseAfter / projectionsProcessed) : 0.0);
    printf("  * Duration                   : %.2f ms (%.2f s)\n", dur, dur / 1000.0);

    rmdlLoraFree(adapter);
    pop(); // teachVal
    pop(); // studVal
    return saved;
}

Value torchLoraExtractSvdNative(int argCount, Value* args) {
    if (argCount < 3 || !IS_STRING(args[0]) || !IS_STRING(args[1]) || !IS_STRING(args[2])) {
        runtimeError("torch.lora.extract_svd(studentPath, teacherPath, outputPath, [options]) expects 3 string paths");
        return NONE_VAL;
    }
    const char* sPath = AS_CSTRING(args[0]);
    const char* tPath = AS_CSTRING(args[1]);
    const char* oPath = AS_CSTRING(args[2]);

    int rank = 4;
    if (argCount >= 4 && IS_DICT(args[3])) {
        ObjDict* opt = AS_DICT(args[3]);
        Value v;
        if (dictGetByCString(opt, "rank", &v) && IS_INT(v)) rank = (int)AS_INT(v);
    }

    RmdlLoraSvdStats stats;
    memset(&stats, 0, sizeof(stats));
    bool ok = rmdlExtractLoraSvd(sPath, tPath, oPath, rank, &stats);
    if (!ok) return BOOL_VAL(false);

    ObjDict* res = newDict();
    push(OBJ_VAL(res));
    dictSetByCString(res, "success", BOOL_VAL(true));
    dictSetByCString(res, "rank", INT_VAL(stats.rank));
    dictSetByCString(res, "layers", INT_VAL(stats.layersProcessed));
    dictSetByCString(res, "rmse_before", FLOAT_VAL(stats.residualRmseBefore));
    dictSetByCString(res, "rmse_after", FLOAT_VAL(stats.residualRmseAfter));
    dictSetByCString(res, "duration_ms", FLOAT_VAL(stats.durationMs));
    pop();
    return OBJ_VAL(res);
}
