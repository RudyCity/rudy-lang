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

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifdef _WIN32
#include <windows.h>
#define FSEEK64 _fseeki64
#define FTELL64 _ftelli64
#else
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
