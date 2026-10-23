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
#include "rudy/ai/ai_gguf_metadata.h"
#include "rudy/ai/gguf.h"
#include "rudy/ai/ai_quant_pack.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <sys/types.h>
#include <sys/stat.h>
#else
#include <sys/stat.h>
#endif
#include <math.h>

#ifdef _WIN32
#include <windows.h>
#include <direct.h>
#define MKDIR(dir) _mkdir(dir)
#define FSEEK64 _fseeki64
#define FTELL64 _ftelli64
#else
#include <sys/stat.h>
#define MKDIR(dir) mkdir(dir, 0777)
#define FSEEK64 fseeko
#define FTELL64 ftello
#endif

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
 * 2b. Direct Matrix Fusion Kernel: W += scale * (B * A)
 * ============================================================================ */

bool rmdlLoraFuseTensor(float* w, int inDim, int outDim, const char* tensorName, const RmdlLoraAdapter* adapter, float userScaling) {
    if (!w || !tensorName || !adapter || adapter->n_layers <= 0 || inDim <= 0 || outDim <= 0) return false;

    // Detect layer index
    int layerIdx = -1;
    const char* lptr = strstr(tensorName, "blk.");
    if (lptr) {
        sscanf(lptr, "blk.%d.", &layerIdx);
    } else if ((lptr = strstr(tensorName, "layers.")) != NULL) {
        sscanf(lptr, "layers.%d.", &layerIdx);
    } else if ((lptr = strstr(tensorName, "layer_")) != NULL) {
        sscanf(lptr, "layer_%d", &layerIdx);
    }

    if (layerIdx < 0 || layerIdx >= adapter->n_layers) return false;
    const RmdlLoraLayer* ll = &adapter->layers[layerIdx];
    const RmdlLoraProjection* proj = NULL;

    if (strstr(tensorName, "attn_q") || strstr(tensorName, "q_proj") || strstr(tensorName, "wq")) {
        proj = &ll->q_proj;
    } else if (strstr(tensorName, "attn_k") || strstr(tensorName, "k_proj") || strstr(tensorName, "wk")) {
        proj = &ll->k_proj;
    } else if (strstr(tensorName, "attn_v") || strstr(tensorName, "v_proj") || strstr(tensorName, "wv")) {
        proj = &ll->v_proj;
    } else if (strstr(tensorName, "attn_output") || strstr(tensorName, "o_proj") || strstr(tensorName, "out_proj") || strstr(tensorName, "wo")) {
        proj = &ll->out_proj;
    } else if (strstr(tensorName, "ffn_gate") || strstr(tensorName, "gate_proj") || strstr(tensorName, "w1")) {
        proj = &ll->gate_proj;
    } else if (strstr(tensorName, "ffn_up") || strstr(tensorName, "up_proj") || strstr(tensorName, "w3")) {
        proj = &ll->up_proj;
    } else if (strstr(tensorName, "ffn_down") || strstr(tensorName, "down_proj") || strstr(tensorName, "w2")) {
        proj = &ll->down_proj;
    } else if (strstr(tensorName, "weight")) {
        if (ll->q_proj.rank > 0) proj = &ll->q_proj;
    }

    if (!proj || !proj->a || !proj->b || proj->rank <= 0) return false;
    int actualIn = proj->in_dim;
    int actualOut = proj->out_dim;
    if (!((inDim == actualIn && outDim == actualOut) || (inDim == actualOut && outDim == actualIn))) {
        if ((size_t)inDim * (size_t)outDim != (size_t)actualIn * (size_t)actualOut) return false;
    }

    int rank = proj->rank;
    float scale = proj->scale * userScaling;

    for (int i = 0; i < actualOut; i++) {
        const float* bRow = proj->b + (size_t)i * (size_t)rank;
        float* wRow = w + (size_t)i * (size_t)actualIn;
        for (int k = 0; k < rank; k++) {
            float bk = bRow[k] * scale;
            const float* aRow = proj->a + (size_t)k * (size_t)actualIn;
            for (int j = 0; j < actualIn; j++) {
                wRow[j] += bk * aRow[j];
            }
        }
    }
    return true;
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

typedef struct {
    char name[128];
    uint64_t ne[2];
    uint64_t size_bytes;
    const float* data;
    uint64_t offset;
} GgufLoraTensorEntry;

static void addLoraTensorPair(GgufLoraTensorEntry* entries, size_t* count, size_t maxCount,
                              const char* baseName, const RmdlLoraProjection* p) {
    if (!p || p->rank <= 0 || p->in_dim <= 0 || p->out_dim <= 0 || !p->a || !p->b) return;
    if (*count + 2 > maxCount) return;

    // Tensor A: shape (ne[0] = in_dim, ne[1] = rank)
    GgufLoraTensorEntry* ta = &entries[(*count)++];
    snprintf(ta->name, sizeof(ta->name), "%s.lora_a", baseName);
    ta->ne[0] = (uint64_t)p->in_dim;
    ta->ne[1] = (uint64_t)p->rank;
    ta->size_bytes = (uint64_t)p->in_dim * (uint64_t)p->rank * sizeof(float);
    ta->data = p->a;
    ta->offset = 0;

    // Tensor B: shape (ne[0] = rank, ne[1] = out_dim)
    GgufLoraTensorEntry* tb = &entries[(*count)++];
    snprintf(tb->name, sizeof(tb->name), "%s.lora_b", baseName);
    tb->ne[0] = (uint64_t)p->rank;
    tb->ne[1] = (uint64_t)p->out_dim;
    tb->size_bytes = (uint64_t)p->rank * (uint64_t)p->out_dim * sizeof(float);
    tb->data = p->b;
    tb->offset = 0;
}

bool rmdlLoraSaveGguf(const RmdlLoraAdapter* adapter, const char* path, const char* arch) {
    if (!adapter || !path) return false;
    const char* mArch = (arch && arch[0] != '\0') ? arch : "llama";

    FILE* f = fopen(path, "wb");
    if (!f) return false;

    size_t maxTensors = (size_t)adapter->n_layers * 18;
    if (maxTensors == 0) maxTensors = 18;
    GgufLoraTensorEntry* entries = (GgufLoraTensorEntry*)calloc(maxTensors, sizeof(GgufLoraTensorEntry));
    if (!entries) {
        fclose(f);
        return false;
    }

    size_t tensorCount = 0;
    char bName[128];
    for (int32_t l = 0; l < adapter->n_layers; l++) {
        const RmdlLoraLayer* lay = &adapter->layers[l];
        snprintf(bName, sizeof(bName), "blk.%d.attn_q.weight", l);
        addLoraTensorPair(entries, &tensorCount, maxTensors, bName, &lay->q_proj);

        snprintf(bName, sizeof(bName), "blk.%d.attn_k.weight", l);
        addLoraTensorPair(entries, &tensorCount, maxTensors, bName, &lay->k_proj);

        snprintf(bName, sizeof(bName), "blk.%d.attn_v.weight", l);
        addLoraTensorPair(entries, &tensorCount, maxTensors, bName, &lay->v_proj);

        snprintf(bName, sizeof(bName), "blk.%d.attn_output.weight", l);
        addLoraTensorPair(entries, &tensorCount, maxTensors, bName, &lay->out_proj);

        snprintf(bName, sizeof(bName), "blk.%d.ffn_gate.weight", l);
        addLoraTensorPair(entries, &tensorCount, maxTensors, bName, &lay->gate_proj);

        snprintf(bName, sizeof(bName), "blk.%d.ffn_up.weight", l);
        addLoraTensorPair(entries, &tensorCount, maxTensors, bName, &lay->up_proj);

        snprintf(bName, sizeof(bName), "blk.%d.ffn_down.weight", l);
        addLoraTensorPair(entries, &tensorCount, maxTensors, bName, &lay->down_proj);
    }

    // 1. GGUF Header
    char magic[4] = {'G', 'G', 'U', 'F'};
    uint32_t ver = 3;
    uint64_t nTensors = (uint64_t)tensorCount;
    uint64_t nKv = 4;

    fwrite(magic, 1, 4, f);
    fwrite(&ver, sizeof(uint32_t), 1, f);
    fwrite(&nTensors, sizeof(uint64_t), 1, f);
    fwrite(&nKv, sizeof(uint64_t), 1, f);

    // 2. Metadata KV pairs
    writeGgufKvString(f, "general.type", "adapter");
    writeGgufKvString(f, "general.architecture", mArch);
    writeGgufKvString(f, "adapter.type", "lora");
    writeGgufKvF32(f, "adapter.lora.alpha", adapter->alpha > 0.0f ? adapter->alpha : 8.0f);

    // 3. Tensor Info section
    uint64_t currentOffset = 0;
    for (size_t i = 0; i < tensorCount; i++) {
        entries[i].offset = currentOffset;
        currentOffset += entries[i].size_bytes;

        writeGgufStr(f, entries[i].name);
        uint32_t ndims = 2;
        fwrite(&ndims, sizeof(uint32_t), 1, f);
        fwrite(entries[i].ne, sizeof(uint64_t), 2, f);
        uint32_t type = 0; // GGUF_TYPE_F32 (GGML_TYPE_F32)
        fwrite(&type, sizeof(uint32_t), 1, f);
        fwrite(&entries[i].offset, sizeof(uint64_t), 1, f);
    }

    // 4. Alignment padding to 32 bytes
    long long headerEnd = FTELL64(f);
    long long pad = (32 - (headerEnd % 32)) % 32;
    if (pad > 0) {
        uint8_t zeros[32] = {0};
        fwrite(zeros, 1, (size_t)pad, f);
    }

    // 5. Binary tensor data
    for (size_t i = 0; i < tensorCount; i++) {
        fwrite(entries[i].data, 1, (size_t)entries[i].size_bytes, f);
    }

    free(entries);
    fclose(f);
    return true;
}

/* ============================================================================
 * 4. Deserialization (.lora Binary, GGUF & .rmdl Adapter Loading)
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

static RmdlLoraAdapter* loadLoraGguf(FILE* f) {
    uint32_t ver = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (fread(&ver, sizeof(uint32_t), 1, f) != 1) return NULL;
    if (fread(&n_tensors, sizeof(uint64_t), 1, f) != 1) return NULL;
    if (fread(&n_kv, sizeof(uint64_t), 1, f) != 1) return NULL;

    float alpha = 8.0f;
    for (uint64_t k = 0; k < n_kv; k++) {
        uint64_t klen = 0;
        if (fread(&klen, sizeof(uint64_t), 1, f) != 1) return NULL;
        char key[128];
        size_t toRead = (klen < 127) ? (size_t)klen : 127;
        if (fread(key, 1, toRead, f) != toRead) return NULL;
        key[toRead] = '\0';
        if (klen > toRead) FSEEK64(f, (int64_t)(klen - toRead), SEEK_CUR);

        uint32_t vtype = 0;
        if (fread(&vtype, sizeof(uint32_t), 1, f) != 1) return NULL;

        if (vtype == 6) { // f32
            float fval = 0.0f;
            if (fread(&fval, sizeof(float), 1, f) != 1) return NULL;
            if (strcmp(key, "adapter.lora.alpha") == 0) alpha = fval;
        } else if (vtype == 8) { // string
            uint64_t slen = 0;
            if (fread(&slen, sizeof(uint64_t), 1, f) != 1) return NULL;
            FSEEK64(f, (int64_t)slen, SEEK_CUR);
        } else if (vtype == 4 || vtype == 5) {
            FSEEK64(f, 4, SEEK_CUR);
        } else if (vtype == 10 || vtype == 11) {
            FSEEK64(f, 8, SEEK_CUR);
        } else {
            FSEEK64(f, 4, SEEK_CUR);
        }
    }

    typedef struct {
        char name[128];
        uint32_t ndims;
        uint64_t dims[4];
        uint32_t type;
        uint64_t offset;
    } TempTensorInfo;

    TempTensorInfo* tinfo = (TempTensorInfo*)malloc((size_t)n_tensors * sizeof(TempTensorInfo));
    if (!tinfo) return NULL;

    int maxLayer = 0;
    int maxRank = 4;

    for (uint64_t t = 0; t < n_tensors; t++) {
        uint64_t nlen = 0;
        if (fread(&nlen, sizeof(uint64_t), 1, f) != 1) { free(tinfo); return NULL; }
        size_t toRead = (nlen < 127) ? (size_t)nlen : 127;
        if (fread(tinfo[t].name, 1, toRead, f) != toRead) { free(tinfo); return NULL; }
        tinfo[t].name[toRead] = '\0';
        if (nlen > toRead) FSEEK64(f, (int64_t)(nlen - toRead), SEEK_CUR);

        uint32_t ndims = 0;
        if (fread(&ndims, sizeof(uint32_t), 1, f) != 1) { free(tinfo); return NULL; }
        tinfo[t].ndims = ndims;
        for (uint32_t d = 0; d < ndims && d < 4; d++) {
            if (fread(&tinfo[t].dims[d], sizeof(uint64_t), 1, f) != 1) { free(tinfo); return NULL; }
        }
        for (uint32_t d = 4; d < ndims; d++) {
            uint64_t dummy = 0;
            if (fread(&dummy, sizeof(uint64_t), 1, f) != 1) { free(tinfo); return NULL; }
        }

        uint32_t ttype = 0;
        uint64_t toff = 0;
        if (fread(&ttype, sizeof(uint32_t), 1, f) != 1 || fread(&toff, sizeof(uint64_t), 1, f) != 1) {
            free(tinfo); return NULL;
        }
        tinfo[t].type = ttype;
        tinfo[t].offset = toff;

        int lIdx = 0;
        if (sscanf(tinfo[t].name, "blk.%d.", &lIdx) == 1) {
            if (lIdx > maxLayer) maxLayer = lIdx;
        }
        if (strstr(tinfo[t].name, ".lora_a") && ndims >= 2) {
            if ((int)tinfo[t].dims[1] > maxRank) maxRank = (int)tinfo[t].dims[1];
        }
    }

    int nLayers = maxLayer + 1;
    if (nLayers <= 0) nLayers = 32;
    RmdlLoraAdapter* adapter = rmdlLoraCreate(nLayers, maxRank, alpha);
    if (!adapter) { free(tinfo); return NULL; }

    long long hEnd = FTELL64(f);
    long long pad = (32 - (hEnd % 32)) % 32;
    int64_t dataOffset = (int64_t)(hEnd + pad);

    for (uint64_t t = 0; t < n_tensors; t++) {
        int lIdx = 0;
        if (sscanf(tinfo[t].name, "blk.%d.", &lIdx) != 1 || lIdx >= nLayers) continue;
        RmdlLoraLayer* lay = &adapter->layers[lIdx];

        RmdlLoraProjection* p = resolveProjSlot(lay, tinfo[t].name);
        if (!p) continue;

        bool isA = (strstr(tinfo[t].name, ".lora_a") != NULL);
        bool isB = (strstr(tinfo[t].name, ".lora_b") != NULL);
        if (!isA && !isB) continue;

        if (isA) {
            int inDim = (int)tinfo[t].dims[0];
            int r = (int)tinfo[t].dims[1];
            if (!p->a) {
                rmdlLoraInitProjection(p, inDim, p->out_dim > 0 ? p->out_dim : inDim, r, alpha / (float)r);
            }
            FSEEK64(f, dataOffset + (int64_t)tinfo[t].offset, SEEK_SET);
            size_t nElems = (size_t)inDim * (size_t)r;
            if (p->a) {
                size_t readCount = fread(p->a, sizeof(float), nElems, f);
                (void)readCount;
            }
        } else if (isB) {
            int r = (int)tinfo[t].dims[0];
            int outDim = (int)tinfo[t].dims[1];
            if (!p->b) {
                rmdlLoraInitProjection(p, p->in_dim > 0 ? p->in_dim : outDim, outDim, r, alpha / (float)r);
            }
            FSEEK64(f, dataOffset + (int64_t)tinfo[t].offset, SEEK_SET);
            size_t nElems = (size_t)r * (size_t)outDim;
            if (p->b) {
                size_t readCount = fread(p->b, sizeof(float), nElems, f);
                (void)readCount;
            }
        }
    }

    free(tinfo);
    return adapter;
}

/* ============================================================================
 * Hugging Face PEFT & Apple MLX LoRA Interoperability
 * ============================================================================ */

typedef struct {
    char name[160];
    uint64_t shape[2];
    const float* data;
    size_t numElements;
    uint64_t offset;
} PeftTensorEntry;

static void addPeftTensorPair(PeftTensorEntry* entries, size_t* count, size_t maxCount,
                              int layer, const char* modName, const RmdlLoraProjection* p) {
    if (!p || p->rank <= 0 || p->in_dim <= 0 || p->out_dim <= 0 || !p->a || !p->b) return;
    if (*count + 2 > maxCount) return;

    // lora_A: [rank, in_dim]
    PeftTensorEntry* ta = &entries[(*count)++];
    snprintf(ta->name, sizeof(ta->name), "base_model.model.model.layers.%d.%s.lora_A.weight", layer, modName);
    ta->shape[0] = (uint64_t)p->rank;
    ta->shape[1] = (uint64_t)p->in_dim;
    ta->data = p->a;
    ta->numElements = (size_t)p->rank * (size_t)p->in_dim;
    ta->offset = 0;

    // lora_B: [out_dim, rank]
    PeftTensorEntry* tb = &entries[(*count)++];
    snprintf(tb->name, sizeof(tb->name), "base_model.model.model.layers.%d.%s.lora_B.weight", layer, modName);
    tb->shape[0] = (uint64_t)p->out_dim;
    tb->shape[1] = (uint64_t)p->rank;
    tb->data = p->b;
    tb->numElements = (size_t)p->out_dim * (size_t)p->rank;
    tb->offset = 0;
}

bool rmdlLoraExportPeft(const RmdlLoraAdapter* adapter, const char* outDir, const char* baseModelName) {
    if (!adapter || !outDir) return false;
    MKDIR(outDir);

    const char* baseModel = (baseModelName && baseModelName[0]) ? baseModelName : "rudy-base-model";

    char cfgPath[512];
    snprintf(cfgPath, sizeof(cfgPath), "%s/adapter_config.json", outDir);
    FILE* fCfg = fopen(cfgPath, "w");
    if (!fCfg) return false;

    fprintf(fCfg, "{\n"
                  "  \"base_model_name_or_path\": \"%s\",\n"
                  "  \"bias\": \"none\",\n"
                  "  \"fan_in_fan_out\": false,\n"
                  "  \"init_lora_weights\": true,\n"
                  "  \"lora_alpha\": %.1f,\n"
                  "  \"lora_dropout\": 0.0,\n"
                  "  \"modules_to_save\": null,\n"
                  "  \"peft_type\": \"LORA\",\n"
                  "  \"r\": %d,\n"
                  "  \"target_modules\": [\n"
                  "    \"q_proj\",\n"
                  "    \"k_proj\",\n"
                  "    \"v_proj\",\n"
                  "    \"o_proj\",\n"
                  "    \"gate_proj\",\n"
                  "    \"up_proj\",\n"
                  "    \"down_proj\"\n"
                  "  ],\n"
                  "  \"task_type\": \"CAUSAL_LM\"\n"
                  "}\n",
                  baseModel, adapter->alpha > 0 ? adapter->alpha : (float)adapter->rank, adapter->rank);
    fclose(fCfg);

    size_t maxTensors = (size_t)adapter->n_layers * 16;
    if (maxTensors == 0) maxTensors = 16;
    PeftTensorEntry* entries = (PeftTensorEntry*)calloc(maxTensors, sizeof(PeftTensorEntry));
    if (!entries) return false;

    size_t tensorCount = 0;
    for (int32_t l = 0; l < adapter->n_layers; l++) {
        const RmdlLoraLayer* lay = &adapter->layers[l];
        addPeftTensorPair(entries, &tensorCount, maxTensors, l, "self_attn.q_proj", &lay->q_proj);
        addPeftTensorPair(entries, &tensorCount, maxTensors, l, "self_attn.k_proj", &lay->k_proj);
        addPeftTensorPair(entries, &tensorCount, maxTensors, l, "self_attn.v_proj", &lay->v_proj);
        addPeftTensorPair(entries, &tensorCount, maxTensors, l, "self_attn.o_proj", &lay->out_proj);
        addPeftTensorPair(entries, &tensorCount, maxTensors, l, "mlp.gate_proj", &lay->gate_proj);
        addPeftTensorPair(entries, &tensorCount, maxTensors, l, "mlp.up_proj", &lay->up_proj);
        addPeftTensorPair(entries, &tensorCount, maxTensors, l, "mlp.down_proj", &lay->down_proj);
    }

    size_t jsonCap = 8192;
    char* jsonBuf = (char*)malloc(jsonCap);
    if (!jsonBuf) { free(entries); return false; }
    strcpy(jsonBuf, "{\"__metadata__\":{\"format\":\"pt\"}");
    size_t jsonLen = strlen(jsonBuf);

    uint64_t currentOffset = 0;
    for (size_t i = 0; i < tensorCount; i++) {
        entries[i].offset = currentOffset;
        uint64_t tBytes = entries[i].numElements * sizeof(float);
        uint64_t offEnd = currentOffset + tBytes;

        char entry[512];
        snprintf(entry, sizeof(entry), ",\"%s\":{\"dtype\":\"F32\",\"shape\":[%llu,%llu],\"data_offsets\":[%llu,%llu]}",
                 entries[i].name,
                 (unsigned long long)entries[i].shape[0], (unsigned long long)entries[i].shape[1],
                 (unsigned long long)currentOffset, (unsigned long long)offEnd);
        currentOffset = offEnd;

        size_t elen = strlen(entry);
        if (jsonLen + elen + 2 >= jsonCap) {
            jsonCap = (jsonCap + elen + 8192) * 2;
            char* nb = (char*)realloc(jsonBuf, jsonCap);
            if (!nb) { free(jsonBuf); free(entries); return false; }
            jsonBuf = nb;
        }
        strcat(jsonBuf, entry);
        jsonLen += elen;
    }
    strcat(jsonBuf, "}");
    jsonLen = strlen(jsonBuf);

    char safePath[512];
    snprintf(safePath, sizeof(safePath), "%s/adapter_model.safetensors", outDir);
    FILE* fSafe = fopen(safePath, "wb");
    if (!fSafe) { free(jsonBuf); free(entries); return false; }

    uint64_t headerLen = (uint64_t)jsonLen;
    fwrite(&headerLen, sizeof(uint64_t), 1, fSafe);
    fwrite(jsonBuf, 1, jsonLen, fSafe);
    free(jsonBuf);

    for (size_t i = 0; i < tensorCount; i++) {
        fwrite(entries[i].data, sizeof(float), entries[i].numElements, fSafe);
    }
    fclose(fSafe);
    free(entries);
    return true;
}

RmdlLoraAdapter* rmdlLoraImportPeft(const char* inDirOrPath) {
    if (!inDirOrPath) return NULL;
    char safeFile[512] = {0};
    char cfgFile[512] = {0};

    /* fopen() on a directory SUCCEEDS on POSIX, so require a regular file first. */
    bool inIsRegular = false;
#ifdef _WIN32
    struct _stat stInfo;
    if (_stat(inDirOrPath, &stInfo) == 0) inIsRegular = (stInfo.st_mode & _S_IFREG) != 0;
#else
    struct stat stInfo;
    if (stat(inDirOrPath, &stInfo) == 0) inIsRegular = S_ISREG(stInfo.st_mode);
#endif
    FILE* testF = inIsRegular ? fopen(inDirOrPath, "rb") : NULL;
    if (testF) {
        fclose(testF);
        strncpy(safeFile, inDirOrPath, sizeof(safeFile) - 1);
        const char* lastSlash = strrchr(inDirOrPath, '/');
        if (!lastSlash) lastSlash = strrchr(inDirOrPath, '\\');
        if (lastSlash) {
            size_t dlen = (size_t)(lastSlash - inDirOrPath);
            char dir[512];
            strncpy(dir, inDirOrPath, dlen);
            dir[dlen] = '\0';
            snprintf(cfgFile, sizeof(cfgFile), "%s/adapter_config.json", dir);
        } else {
            snprintf(cfgFile, sizeof(cfgFile), "adapter_config.json");
        }
    } else {
        snprintf(safeFile, sizeof(safeFile), "%s/adapter_model.safetensors", inDirOrPath);
        testF = fopen(safeFile, "rb");
        if (!testF) {
            snprintf(safeFile, sizeof(safeFile), "%s/adapters.safetensors", inDirOrPath);
            testF = fopen(safeFile, "rb");
        }
        if (!testF) {
            snprintf(safeFile, sizeof(safeFile), "%s/model.safetensors", inDirOrPath);
            testF = fopen(safeFile, "rb");
        }
        if (!testF) return NULL;
        fclose(testF);
        snprintf(cfgFile, sizeof(cfgFile), "%s/adapter_config.json", inDirOrPath);
    }

    float alpha = 16.0f;
    int cfgRank = 16;
    FILE* fC = fopen(cfgFile, "r");
    if (fC) {
        char cBuf[2048] = {0};
        size_t n = fread(cBuf, 1, sizeof(cBuf) - 1, fC);
        cBuf[n] = '\0';
        fclose(fC);
        const char* pA = strstr(cBuf, "\"lora_alpha\"");
        if (pA) {
            const char* colon = strchr(pA, ':');
            if (colon) alpha = (float)atof(colon + 1);
        }
        const char* pR = strstr(cBuf, "\"r\"");
        if (pR) {
            const char* colon = strchr(pR, ':');
            if (colon) cfgRank = atoi(colon + 1);
        }
    }

    FILE* fIn = fopen(safeFile, "rb");
    if (!fIn) return NULL;

    uint64_t headerLen = 0;
    if (fread(&headerLen, sizeof(uint64_t), 1, fIn) != 1 || headerLen == 0 || headerLen > 50 * 1024 * 1024) {
        fclose(fIn);
        return NULL;
    }

    char* header = (char*)malloc((size_t)headerLen + 1);
    if (!header) { fclose(fIn); return NULL; }
    if (fread(header, 1, (size_t)headerLen, fIn) != (size_t)headerLen) {
        free(header);
        fclose(fIn);
        return NULL;
    }
    header[headerLen] = '\0';
    uint64_t dataOffsetBase = 8 + headerLen;

    int maxLayer = 0;
    const char* cur = header;
    while ((cur = strstr(cur, "layers.")) != NULL) {
        int lIdx = -1;
        sscanf(cur + 7, "%d", &lIdx);
        if (lIdx > maxLayer) maxLayer = lIdx;
        cur += 7;
    }

    RmdlLoraAdapter* adapter = rmdlLoraCreate(maxLayer + 1, cfgRank, alpha);
    if (!adapter) {
        free(header);
        fclose(fIn);
        return NULL;
    }

    cur = header;
    while ((cur = strchr(cur, '\"')) != NULL) {
        cur++;
        const char* nameStart = cur;
        const char* nameEnd = strchr(nameStart, '\"');
        if (!nameEnd) break;
        size_t nlen = (size_t)(nameEnd - nameStart);
        if (nlen == 0 || nlen >= 160) { cur = nameEnd + 1; continue; }

        char tName[160];
        memcpy(tName, nameStart, nlen);
        tName[nlen] = '\0';
        cur = nameEnd + 1;

        if (strcmp(tName, "__metadata__") == 0) continue;

        const char* pShape = strstr(cur, "\"shape\"");
        const char* pOffsets = strstr(cur, "\"data_offsets\"");
        const char* pDtype = strstr(cur, "\"dtype\"");
        const char* nextEntry = strstr(cur, "},\"");
        if (pShape && nextEntry && pShape > nextEntry) pShape = NULL;
        if (pOffsets && nextEntry && pOffsets > nextEntry) pOffsets = NULL;

        if (!pShape || !pOffsets) continue;

        bool isF16 = (pDtype && strstr(pDtype, "\"F16\"") && (!nextEntry || pDtype < nextEntry));
        bool isBF16 = (pDtype && strstr(pDtype, "\"BF16\"") && (!nextEntry || pDtype < nextEntry));

        uint64_t d0 = 0, d1 = 0;
        const char* ob = strchr(pShape, '[');
        if (ob) sscanf(ob + 1, "%llu,%llu", (unsigned long long*)&d0, (unsigned long long*)&d1);

        uint64_t offStart = 0, offEnd = 0;
        ob = strchr(pOffsets, '[');
        if (ob) sscanf(ob + 1, "%llu,%llu", (unsigned long long*)&offStart, (unsigned long long*)&offEnd);

        int layerIdx = -1;
        const char* pl = strstr(tName, "layers.");
        if (pl) sscanf(pl + 7, "%d", &layerIdx);
        if (layerIdx < 0 || layerIdx >= adapter->n_layers) continue;

        RmdlLoraLayer* lay = &adapter->layers[layerIdx];
        RmdlLoraProjection* proj = resolveProjSlot(lay, tName);
        if (!proj) continue;

        bool isA = (strstr(tName, "lora_A") || strstr(tName, "lora_a") || strstr(tName, "loraA"));
        bool isB = (strstr(tName, "lora_B") || strstr(tName, "lora_b") || strstr(tName, "loraB"));

        if (isA && d0 > 0 && d1 > 0) {
            int r = (int)d0;
            int inDim = (int)d1;
            if (proj->rank <= 0 || !proj->a) {
                rmdlLoraInitProjection(proj, inDim, proj->out_dim > 0 ? proj->out_dim : inDim, r, alpha / (float)r);
            }
            FSEEK64(fIn, (int64_t)(dataOffsetBase + offStart), SEEK_SET);
            size_t total = (size_t)r * inDim;
            if (isF16 || isBF16) {
                uint16_t* tmp = (uint16_t*)malloc(total * sizeof(uint16_t));
                if (tmp) {
                    size_t aTmpGot = fread(tmp, sizeof(uint16_t), total, fIn);
                    if (aTmpGot < total) memset(tmp + aTmpGot, 0, (total - aTmpGot) * sizeof(uint16_t));
                    for (size_t k = 0; k < total; k++) {
                        proj->a[k] = isBF16 ? rmdlBf16ToFloat(tmp[k]) : rmdlFp16ToFloat(tmp[k]);
                    }
                    free(tmp);
                }
            } else {
                size_t aGot = fread(proj->a, sizeof(float), total, fIn);
                if (aGot < total) memset(proj->a + aGot, 0, (total - aGot) * sizeof(float));
            }
        } else if (isB && d0 > 0 && d1 > 0) {
            int outDim = (int)d0;
            int r = (int)d1;
            if (proj->rank <= 0 || !proj->b) {
                rmdlLoraInitProjection(proj, proj->in_dim > 0 ? proj->in_dim : outDim, outDim, r, alpha / (float)r);
            }
            FSEEK64(fIn, (int64_t)(dataOffsetBase + offStart), SEEK_SET);
            size_t total = (size_t)outDim * r;
            if (isF16 || isBF16) {
                uint16_t* tmp = (uint16_t*)malloc(total * sizeof(uint16_t));
                if (tmp) {
                    size_t bTmpGot = fread(tmp, sizeof(uint16_t), total, fIn);
                    if (bTmpGot < total) memset(tmp + bTmpGot, 0, (total - bTmpGot) * sizeof(uint16_t));
                    for (size_t k = 0; k < total; k++) {
                        proj->b[k] = isBF16 ? rmdlBf16ToFloat(tmp[k]) : rmdlFp16ToFloat(tmp[k]);
                    }
                    free(tmp);
                }
            } else {
                size_t bGot = fread(proj->b, sizeof(float), total, fIn);
                if (bGot < total) memset(proj->b + bGot, 0, (total - bGot) * sizeof(float));
            }
        }
    }

    free(header);
    fclose(fIn);
    return adapter;
}

RmdlLoraAdapter* rmdlLoraLoad(const char* path) {
    if (!path) return NULL;
    FILE* f = fopen(path, "rb");
    if (!f) {
        return rmdlLoraImportPeft(path);
    }

    char magic[4] = {0};
    if (fread(magic, 1, 4, f) != 4) {
        fclose(f);
        return rmdlLoraImportPeft(path);
    }

    if (memcmp(magic, RLOR_MAGIC, 4) == 0) {
        RmdlLoraAdapter* ad = loadLoraBinary(f);
        fclose(f);
        return ad;
    }

    if (memcmp(magic, "GGUF", 4) == 0) {
        RmdlLoraAdapter* ad = loadLoraGguf(f);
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

    return rmdlLoraImportPeft(path);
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
