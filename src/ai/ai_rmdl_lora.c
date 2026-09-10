#include "rudy/ai/ai_rmdl_lora.h"
#include "rudy/ai/ai_lora_svd.h"
#include "rudy/ai/ai_lora_train.h"
#include "rudy/ai/ai_model_format.h"
#include "rudy/ai/ai_rmdl_block_quant.h"
#include "rudy/ai/ai_rmdl_gemv.h"
#include "rudy/core/memory.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"
#include "rudy/core/table.h"
#include "rudy/core/object.h"
#include "rudy/stdlib/builtin.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define RLOR_MAGIC "RLOR"
#define RLOR_VERSION 1

/* ============================================================================
 * 1. Lifecycle & Memory Management
 * ============================================================================ */

void rmdlLoraInitProjection(RmdlLoraProjection* proj, int32_t in_dim, int32_t out_dim, int32_t rank, float scale) {
    if (!proj) return;
    proj->in_dim = in_dim;
    proj->out_dim = out_dim;
    proj->rank = rank;
    proj->scale = scale;
    if (in_dim > 0 && rank > 0) {
        proj->a = (float*)calloc((size_t)rank * (size_t)in_dim, sizeof(float));
    } else {
        proj->a = NULL;
    }
    if (out_dim > 0 && rank > 0) {
        proj->b = (float*)calloc((size_t)out_dim * (size_t)rank, sizeof(float));
    } else {
        proj->b = NULL;
    }
}

void rmdlLoraFreeProjection(RmdlLoraProjection* proj) {
    if (!proj) return;
    if (proj->a) { free(proj->a); proj->a = NULL; }
    if (proj->b) { free(proj->b); proj->b = NULL; }
    proj->in_dim = 0;
    proj->out_dim = 0;
    proj->rank = 0;
    proj->scale = 0.0f;
}

static void freeLoraLayer(RmdlLoraLayer* layer) {
    if (!layer) return;
    rmdlLoraFreeProjection(&layer->q_proj);
    rmdlLoraFreeProjection(&layer->k_proj);
    rmdlLoraFreeProjection(&layer->v_proj);
    rmdlLoraFreeProjection(&layer->qkv_proj);
    rmdlLoraFreeProjection(&layer->out_proj);
    rmdlLoraFreeProjection(&layer->ssm_out);
    rmdlLoraFreeProjection(&layer->gate_proj);
    rmdlLoraFreeProjection(&layer->up_proj);
    rmdlLoraFreeProjection(&layer->down_proj);
}

RmdlLoraAdapter* rmdlLoraCreate(int32_t nLayers, int32_t defaultRank, float alpha) {
    if (nLayers <= 0) nLayers = 32;
    if (nLayers > RMDL_LORA_MAX_LAYERS) nLayers = RMDL_LORA_MAX_LAYERS;
    if (defaultRank <= 0) defaultRank = 16;
    if (alpha <= 0.0f) alpha = (float)defaultRank;

    RmdlLoraAdapter* adapter = (RmdlLoraAdapter*)calloc(1, sizeof(RmdlLoraAdapter));
    if (!adapter) return NULL;

    snprintf(adapter->name, sizeof(adapter->name), "Rudy_LoRA_r%d_a%.0f", defaultRank, alpha);
    adapter->rank = defaultRank;
    adapter->alpha = alpha;
    adapter->n_layers = nLayers;
    return adapter;
}

void rmdlLoraFree(RmdlLoraAdapter* adapter) {
    if (!adapter) return;
    for (int32_t i = 0; i < adapter->n_layers; i++) {
        freeLoraLayer(&adapter->layers[i]);
    }
    free(adapter);
}

/* ============================================================================
 * 2. High-Performance Evaluation Kernel
 *    Adds alpha/rank * B * (A * in) to out (in-place accumulation)
 * ============================================================================ */

void rmdlLoraApply(const RmdlLoraProjection* proj, const float* in, float* out) {
    if (!proj || !proj->a || !proj->b || proj->rank <= 0 || !in || !out) return;

    int32_t rank = proj->rank;
    int32_t in_dim = proj->in_dim;
    int32_t out_dim = proj->out_dim;
    float scale = proj->scale;
    if (fabsf(scale) < 1e-12f) return;

    /* Intermediate vector v = A * in [rank elements] */
    float stack_v[128];
    float* v = (rank <= 128) ? stack_v : (float*)malloc((size_t)rank * sizeof(float));
    if (!v) return;

    /* Step 1: Down-projection v_k = sum_j A[k, j] * in[j] */
    for (int32_t k = 0; k < rank; k++) {
        const float* rowA = proj->a + (size_t)k * (size_t)in_dim;
        float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
        int32_t j = 0;
        for (; j + 3 < in_dim; j += 4) {
            sum0 += rowA[j + 0] * in[j + 0];
            sum1 += rowA[j + 1] * in[j + 1];
            sum2 += rowA[j + 2] * in[j + 2];
            sum3 += rowA[j + 3] * in[j + 3];
        }
        float dot = (sum0 + sum1) + (sum2 + sum3);
        for (; j < in_dim; j++) {
            dot += rowA[j] * in[j];
        }
        v[k] = dot;
    }

    /* Step 2: Up-projection out_i += scale * sum_k B[i, k] * v[k] */
    for (int32_t i = 0; i < out_dim; i++) {
        const float* rowB = proj->b + (size_t)i * (size_t)rank;
        float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
        int32_t k = 0;
        for (; k + 3 < rank; k += 4) {
            sum0 += rowB[k + 0] * v[k + 0];
            sum1 += rowB[k + 1] * v[k + 1];
            sum2 += rowB[k + 2] * v[k + 2];
            sum3 += rowB[k + 3] * v[k + 3];
        }
        float acc = (sum0 + sum1) + (sum2 + sum3);
        for (; k < rank; k++) {
            acc += rowB[k] * v[k];
        }
        out[i] += scale * acc;
    }

    if (v != stack_v) free(v);
}

/* ============================================================================
 * 3. Serialization (.lora Binary Format)
 * ============================================================================ */

static bool saveProjBin(FILE* f, const RmdlLoraProjection* p) {
    uint8_t has = (p && p->a && p->b && p->rank > 0) ? 1 : 0;
    if (fwrite(&has, 1, 1, f) != 1) return false;
    if (!has) return true;
    if (fwrite(&p->in_dim, sizeof(int32_t), 1, f) != 1) return false;
    if (fwrite(&p->out_dim, sizeof(int32_t), 1, f) != 1) return false;
    if (fwrite(&p->rank, sizeof(int32_t), 1, f) != 1) return false;
    if (fwrite(&p->scale, sizeof(float), 1, f) != 1) return false;

    size_t aSize = (size_t)p->rank * (size_t)p->in_dim;
    size_t bSize = (size_t)p->out_dim * (size_t)p->rank;
    if (fwrite(p->a, sizeof(float), aSize, f) != aSize) return false;
    if (fwrite(p->b, sizeof(float), bSize, f) != bSize) return false;
    return true;
}

static bool loadProjBin(FILE* f, RmdlLoraProjection* p) {
    uint8_t has = 0;
    if (fread(&has, 1, 1, f) != 1) return false;
    if (!has) return true;
    int32_t in_dim = 0, out_dim = 0, rank = 0;
    float scale = 0.0f;
    if (fread(&in_dim, sizeof(int32_t), 1, f) != 1) return false;
    if (fread(&out_dim, sizeof(int32_t), 1, f) != 1) return false;
    if (fread(&rank, sizeof(int32_t), 1, f) != 1) return false;
    if (fread(&scale, sizeof(float), 1, f) != 1) return false;

    rmdlLoraInitProjection(p, in_dim, out_dim, rank, scale);
    size_t aSize = (size_t)rank * (size_t)in_dim;
    size_t bSize = (size_t)out_dim * (size_t)rank;
    if (fread(p->a, sizeof(float), aSize, f) != aSize) return false;
    if (fread(p->b, sizeof(float), bSize, f) != bSize) return false;
    return true;
}

bool rmdlLoraSave(const RmdlLoraAdapter* adapter, const char* path) {
    if (!adapter || !path) return false;
    FILE* f = fopen(path, "wb");
    if (!f) return false;

    char magic[4] = { 'R', 'L', 'O', 'R' };
    uint32_t ver = RLOR_VERSION;
    if (fwrite(magic, 4, 1, f) != 1) { fclose(f); return false; }
    if (fwrite(&ver, sizeof(uint32_t), 1, f) != 1) { fclose(f); return false; }
    if (fwrite(adapter->name, 128, 1, f) != 1) { fclose(f); return false; }
    if (fwrite(&adapter->n_layers, sizeof(int32_t), 1, f) != 1) { fclose(f); return false; }
    if (fwrite(&adapter->rank, sizeof(int32_t), 1, f) != 1) { fclose(f); return false; }
    if (fwrite(&adapter->alpha, sizeof(float), 1, f) != 1) { fclose(f); return false; }

    for (int32_t l = 0; l < adapter->n_layers; l++) {
        const RmdlLoraLayer* lay = &adapter->layers[l];
        saveProjBin(f, &lay->q_proj);
        saveProjBin(f, &lay->k_proj);
        saveProjBin(f, &lay->v_proj);
        saveProjBin(f, &lay->qkv_proj);
        saveProjBin(f, &lay->out_proj);
        saveProjBin(f, &lay->ssm_out);
        saveProjBin(f, &lay->gate_proj);
        saveProjBin(f, &lay->up_proj);
        saveProjBin(f, &lay->down_proj);
    }
    fclose(f);
    return true;
}

/* ============================================================================
 * 4. Deserialization (.lora Binary & .rmdl Adapter Loading)
 * ============================================================================ */

static RmdlLoraAdapter* loadLoraBinary(FILE* f) {
    uint32_t ver = 0;
    if (fread(&ver, sizeof(uint32_t), 1, f) != 1) return NULL;
    char name[128];
    if (fread(name, 128, 1, f) != 1) return NULL;
    int32_t n_layers = 0, rank = 0;
    float alpha = 16.0f;
    if (fread(&n_layers, sizeof(int32_t), 1, f) != 1) return NULL;
    if (fread(&rank, sizeof(int32_t), 1, f) != 1) return NULL;
    if (fread(&alpha, sizeof(float), 1, f) != 1) return NULL;

    RmdlLoraAdapter* adapter = rmdlLoraCreate(n_layers, rank, alpha);
    if (!adapter) return NULL;
    strncpy(adapter->name, name, sizeof(adapter->name) - 1);

    for (int32_t l = 0; l < n_layers; l++) {
        RmdlLoraLayer* lay = &adapter->layers[l];
        loadProjBin(f, &lay->q_proj);
        loadProjBin(f, &lay->k_proj);
        loadProjBin(f, &lay->v_proj);
        loadProjBin(f, &lay->qkv_proj);
        loadProjBin(f, &lay->out_proj);
        loadProjBin(f, &lay->ssm_out);
        loadProjBin(f, &lay->gate_proj);
        loadProjBin(f, &lay->up_proj);
        loadProjBin(f, &lay->down_proj);
    }
    return adapter;
}

static RmdlLoraProjection* resolveProjSlot(RmdlLoraLayer* lay, const char* name) {
    if (!lay || !name) return NULL;
    if (strstr(name, "attn_qkv") || strstr(name, "qkv_proj")) return &lay->qkv_proj;
    if (strstr(name, "attn_q") || strstr(name, "q_proj")) return &lay->q_proj;
    if (strstr(name, "attn_k") || strstr(name, "k_proj")) return &lay->k_proj;
    if (strstr(name, "attn_v") || strstr(name, "v_proj")) return &lay->v_proj;
    if (strstr(name, "attn_output") || strstr(name, "attn_out") || strstr(name, "out_proj") || strstr(name, "o_proj")) return &lay->out_proj;
    if (strstr(name, "ssm_out")) return &lay->ssm_out;
    if (strstr(name, "ffn_gate") || strstr(name, "gate_proj")) return &lay->gate_proj;
    if (strstr(name, "ffn_up") || strstr(name, "up_proj")) return &lay->up_proj;
    if (strstr(name, "ffn_down") || strstr(name, "down_proj")) return &lay->down_proj;
    return NULL;
}

static RmdlLoraAdapter* loadLoraFromRmdlDict(ObjDict* mDict) {
    Value tensorsVal;
    if (!dictGetByCString(mDict, "tensors", &tensorsVal) || !IS_DICT(tensorsVal)) {
        return NULL;
    }
    ObjDict* tDict = AS_DICT(tensorsVal);

    float alpha = 16.0f;
    Value aVal;
    if (dictGetByCString(mDict, "lora_alpha", &aVal) && (IS_NUMBER(aVal) || IS_INT(aVal))) {
        alpha = (float)AS_NUMBER(aVal);
    }

    RmdlLoraAdapter* adapter = rmdlLoraCreate(32, 16, alpha);
    if (!adapter) return NULL;

    for (int i = 0; i < tDict->capacity; i++) {
        DictEntry* e = &tDict->entries[i];
        if (!e->isOccupied || e->isTombstone || !IS_STRING(e->key) || !IS_TENSOR(e->value)) continue;

        const char* tName = AS_CSTRING(e->key);
        ObjTensor* wt = AS_TENSOR(e->value);

        int layerIdx = -1;
        if (strstr(tName, "blk.")) sscanf(tName, "blk.%d.", &layerIdx);
        else if (strstr(tName, "layers.")) sscanf(tName, "layers.%d.", &layerIdx);
        if (layerIdx < 0 || layerIdx >= adapter->n_layers) continue;

        RmdlLoraLayer* lay = &adapter->layers[layerIdx];
        RmdlLoraProjection* proj = resolveProjSlot(lay, tName);
        if (!proj) continue;

        bool isA = (strstr(tName, "lora_a") || strstr(tName, "lora_A") || strstr(tName, "loraA"));
        bool isB = (strstr(tName, "lora_b") || strstr(tName, "lora_B") || strstr(tName, "loraB"));

        if (isA && wt->ndim == 2) {
            int32_t rank = (int32_t)wt->shape[0];
            int32_t in_dim = (int32_t)wt->shape[1];
            if (proj->rank <= 0) proj->rank = rank;
            proj->in_dim = in_dim;
            proj->scale = (proj->rank > 0) ? (alpha / (float)proj->rank) : 1.0f;
            if (proj->a) free(proj->a);
            proj->a = (float*)malloc((size_t)wt->totalElements * sizeof(float));
            if (proj->a) {
                dequantize1DToFloat(wt, proj->a, wt->totalElements);
            }
        } else if (isB && wt->ndim == 2) {
            int32_t out_dim = (int32_t)wt->shape[0];
            int32_t rank = (int32_t)wt->shape[1];
            if (proj->rank <= 0) proj->rank = rank;
            proj->out_dim = out_dim;
            proj->scale = (proj->rank > 0) ? (alpha / (float)proj->rank) : 1.0f;
            if (proj->b) free(proj->b);
            proj->b = (float*)malloc((size_t)wt->totalElements * sizeof(float));
            if (proj->b) {
                dequantize1DToFloat(wt, proj->b, wt->totalElements);
            }
        }
    }
    return adapter;
}

RmdlLoraAdapter* rmdlLoraLoad(const char* path) {
    if (!path) return NULL;
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;

    char magic[4] = {0};
    if (fread(magic, 1, 4, f) != 4) {
        fclose(f);
        return NULL;
    }

    if (memcmp(magic, RLOR_MAGIC, 4) == 0) {
        RmdlLoraAdapter* ad = loadLoraBinary(f);
        fclose(f);
        return ad;
    }
    fclose(f);

    if (memcmp(magic, RMDL_MAGIC, 4) == 0) {
        Value loaded = rmdlLoadModel(path);
        if (IS_DICT(loaded)) {
            return loadLoraFromRmdlDict(AS_DICT(loaded));
        }
    }
    return NULL;
}

/* ============================================================================
 * 5. Native Rudy Language Bindings (torch.lora)
 * ============================================================================ */

Value torchLoraLoadNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("torch.lora.load(path) requires a filepath string.");
        return NONE_VAL;
    }
    const char* path = AS_CSTRING(args[0]);
    RmdlLoraAdapter* ad = rmdlLoraLoad(path);
    if (!ad) {
        runtimeError("Failed to load LoRA adapter from '%s'.", path);
        return NONE_VAL;
    }
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("name", 4)), OBJ_VAL(copyString(ad->name, (int)strlen(ad->name))));
    dictSet(d, OBJ_VAL(copyString("rank", 4)), INT_VAL(ad->rank));
    dictSet(d, OBJ_VAL(copyString("alpha", 5)), NUMBER_VAL(ad->alpha));
    dictSet(d, OBJ_VAL(copyString("layers", 6)), INT_VAL(ad->n_layers));
    dictSet(d, OBJ_VAL(copyString("filepath", 8)), args[0]);
    pop();
    rmdlLoraFree(ad);
    return OBJ_VAL(d);
}

void registerAiLoraModules(ObjModule* torchMod) {
    ObjModule* loraMod = getOrCreateModule("torch.lora");
    defineNativeInTable(&loraMod->globals, "load", torchLoraLoadNative, 1);
    defineNativeInTable(&loraMod->globals, "extract_svd", torchLoraExtractSvdNative, 3);
    defineNativeInTable(&loraMod->globals, "train", torchLoraTrainNative, 2);
    tableSet(&torchMod->globals, copyString("lora", 4), OBJ_VAL(loraMod));
}
