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
#include "rudy/core/safe_arith.h"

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
 * 0. Bounded-reader helpers for adapter files
 *
 * Adapter geometry (.lora headers, PEFT shape entries, GGUF tensor descriptors)
 * sizes heap buffers and drives every matmul loop, and layer indices are parsed
 * out of tensor names. Every one of those numbers is checked here BEFORE it
 * reaches a product, an allocation, an fseek or an array subscript: a forged
 * adapter has to be refused, not truncated.
 * ============================================================================ */

#define RMDL_LORA_MAX_DIM     (1 << 24) /* 16M: past any real hidden size */
#define RMDL_LORA_MAX_RANK    4096      /* real ranks are 4..256 */
#define RMDL_LORA_MAX_TENSORS 65536ULL  /* bounds the GGUF descriptor table */

/* Total size of `f`, or -1 when the length is not available. The read cursor is
 * restored on every path so callers keep their position. */
static int64_t loraStreamSize(FILE* f) {
    int64_t pos = FTELL64(f);
    if (pos < 0) return -1;
    if (FSEEK64(f, 0, SEEK_END) != 0) return -1;
    int64_t end = FTELL64(f);
    if (FSEEK64(f, pos, SEEK_SET) != 0) return -1;
    return end;
}

/* Bytes still ahead of `f`, or -1 when the length is not available. */
static int64_t loraRemainingBytes(FILE* f) {
    int64_t pos = FTELL64(f);
    if (pos < 0) return -1;
    int64_t end = loraStreamSize(f);
    if (end < 0 || end < pos) return -1;
    return end - pos;
}

/* Advance over `count * elem` bytes without wrapping the byte count. `false`
 * means the skip cannot be represented, so the section cannot be stepped over. */
static bool loraSkip(FILE* f, uint64_t count, uint64_t elem) {
    uint64_t bytes = 0;
    if (!rudy_ck_mul_u64(count, elem, &bytes)) return false;
    if (bytes > (uint64_t)INT64_MAX) return false;
    return FSEEK64(f, (int64_t)bytes, SEEK_CUR) == 0;
}

/* Validate one 2-D adapter matrix. Each dim must be positive and inside its
 * cap, and the element product must not wrap. When the container also declares
 * an element count (`haveDeclared`), the two must agree: callers size the
 * buffer from one of them and walk the other. */
static bool loraMatrixShape(uint64_t d0, uint64_t d1, int32_t cap0, int32_t cap1,
                            uint64_t declared, bool haveDeclared,
                            int32_t* out0, int32_t* out1, size_t* elems) {
    if (d0 == 0 || d1 == 0) return false;
    if (d0 > (uint64_t)cap0 || d1 > (uint64_t)cap1) return false;
    uint64_t prod = 0;
    if (!rudy_ck_mul_u64(d0, d1, &prod)) return false;
    if (haveDeclared && prod != declared) return false;
    if (prod > (uint64_t)(SIZE_MAX / sizeof(float))) return false;
    if (out0) *out0 = (int32_t)d0;
    if (out1) *out1 = (int32_t)d1;
    if (elems) *elems = (size_t)prod;
    return true;
}

/* Both matrices of a projection, plus the exact payload bytes that follow the
 * projection header in a .lora file (A then B, float32). */
static bool loraProjShape(int64_t in_dim, int64_t out_dim, int64_t rank,
                          size_t* aElems, size_t* bElems, size_t* payloadBytes) {
    if (in_dim <= 0 || out_dim <= 0 || rank <= 0) return false;
    if (in_dim > RMDL_LORA_MAX_DIM || out_dim > RMDL_LORA_MAX_DIM ||
        rank > RMDL_LORA_MAX_RANK) return false;
    size_t a = 0, b = 0, total = 0, bytes = 0;
    if (!rudy_ck_mul((size_t)rank, (size_t)in_dim, &a)) return false;
    if (!rudy_ck_mul((size_t)out_dim, (size_t)rank, &b)) return false;
    if (!rudy_ck_add(a, b, &total)) return false;
    if (!rudy_ck_mul(total, sizeof(float), &bytes)) return false;
    if (aElems) *aElems = a;
    if (bElems) *bElems = b;
    if (payloadBytes) *payloadBytes = bytes;
    return true;
}

/* Parse the layer index that follows `prefix` in a tensor name. Returns false
 * when the name carries no index at all; the parsed value is returned as int64
 * so callers can both range-check it and report it. Hand-parsed on purpose:
 * sscanf("%d") overflows the int on a forged name, and a negative index then
 * indexes layers[-1], in front of the array. */
static bool loraParseLayerIndex(const char* name, const char* prefix, int64_t* outIdx) {
    if (!name || !prefix || !outIdx) return false;
    const char* p = strstr(name, prefix);
    if (!p) return false;
    p += strlen(prefix);
    if (*p < '0' || *p > '9') return false;
    int64_t v = 0;
    while (*p >= '0' && *p <= '9') {
        if (v > (INT64_MAX - 9) / 10) return false;
        v = v * 10 + (int64_t)(*p - '0');
        p++;
    }
    *outIdx = v;
    return true;
}

/* Resolve a tensor name to a layer that actually exists in `adapter`. */
static bool loraResolveLayer(const char* name, const RmdlLoraAdapter* adapter,
                             int32_t* outLayer) {
    if (!adapter || !outLayer) return false;
    int64_t idx = 0;
    if (!loraParseLayerIndex(name, "blk.", &idx) &&
        !loraParseLayerIndex(name, "layers.", &idx) &&
        !loraParseLayerIndex(name, "layer_", &idx)) {
        return false;
    }
    if (idx < 0 || idx >= RMDL_LORA_MAX_LAYERS || idx >= adapter->n_layers) return false;
    *outLayer = (int32_t)idx;
    return true;
}

/* A scale of 0/negative/NaN/Inf would silently poison every fused weight. */
static float loraSaneAlpha(float alpha) {
    if (!isfinite(alpha) || alpha <= 0.0f) return 16.0f;
    return alpha;
}

/* ============================================================================
 * 1. Lifecycle & Memory Management
 * ============================================================================ */

void rmdlLoraInitProjection(RmdlLoraProjection* proj, int32_t in_dim, int32_t out_dim, int32_t rank, float scale) {
    if (!proj) return;
    proj->scale = scale;

    /* Central allocation point for adapter matrices. Callers feed this either
     * model dimensions or dimensions read straight out of an adapter file, so
     * implausible or unrepresentable shapes are refused here (projection left
     * empty) instead of calloc'ing a wrapped size that a matmul loop then walks
     * off the end of. */
    size_t aElems = 0, bElems = 0;
    if (!loraProjShape(in_dim, out_dim, rank, &aElems, &bElems, NULL)) {
        proj->in_dim = 0;
        proj->out_dim = 0;
        proj->rank = 0;
        proj->a = NULL;
        proj->b = NULL;
        return;
    }

    proj->in_dim = in_dim;
    proj->out_dim = out_dim;
    proj->rank = rank;
    proj->a = (float*)calloc(aElems, sizeof(float));
    proj->b = (float*)calloc(bElems, sizeof(float));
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

static void loraApplyUnbounded(const RmdlLoraProjection* proj, const float* in, float* out) {
    if (!proj || !proj->a || !proj->b || proj->rank <= 0 || !in || !out) return;

    int32_t rank = proj->rank;
    int32_t in_dim = proj->in_dim;
    int32_t out_dim = proj->out_dim;
    float scale = proj->scale;
    if (fabsf(scale) < 1e-12f) return;

    /* Last-decision-point guard: other translation units build projections by
     * hand, so re-check the geometry here before it sizes the scratch vector
     * and strides the reads over a/b. */
    if (!loraProjShape(in_dim, out_dim, rank, NULL, NULL, NULL)) return;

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

/* Adapter geometry comes from a downloaded file, while the engine's activation
 * buffers are sized by the base model. Applying a projection wider than its
 * target would read/write past that buffer, so the bounded entry point refuses
 * the whole projection. A per-token warning would flood stderr, hence once. */
static void loraWarnCapacityOnce(void) {
    static int warned = 0;
    if (warned) return;
    warned = 1;
    fprintf(stderr, "[RMDL LoRA] Adapter projection exceeds the target activation buffer; projection skipped\n");
}

void rmdlLoraApply(const RmdlLoraProjection* proj, const float* in, float* out) {
    loraApplyUnbounded(proj, in, out);
}

void rmdlLoraApplyBounded(const RmdlLoraProjection* proj, const float* in, float* out,
                          int64_t inCapacity, int64_t outCapacity) {
    if (!proj || !proj->a || !proj->b || !in || !out) return;
    if (proj->rank <= 0 || proj->in_dim <= 0 || proj->out_dim <= 0) return;
    /* Zero capacity cannot hold anything: treat it as a mismatch, not as
     * "unbounded", so a caller that forgot to pass sizes fails closed. */
    if (inCapacity <= 0 || outCapacity <= 0 ||
        (int64_t)proj->in_dim > inCapacity || (int64_t)proj->out_dim > outCapacity) {
        loraWarnCapacityOnce();
        return;
    }
    loraApplyUnbounded(proj, in, out);
}

/* ============================================================================
 * 2b. Direct Matrix Fusion Kernel: W += scale * (B * A)
 * ============================================================================ */

bool rmdlLoraFuseTensor(float* w, int inDim, int outDim, const char* tensorName, const RmdlLoraAdapter* adapter, float userScaling) {
    if (!w || !tensorName || !adapter || adapter->n_layers <= 0 || inDim <= 0 || outDim <= 0) return false;

    // Detect layer index (validated against layers[RMDL_LORA_MAX_LAYERS])
    int32_t layerIdx = -1;
    if (!loraResolveLayer(tensorName, adapter, &layerIdx)) return false;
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
    if (!loraProjShape(actualIn, actualOut, proj->rank, NULL, NULL, NULL)) return false;

    /* The weight buffer is w[inDim * outDim]; refuse unless it is the same
     * matrix (either orientation) or the same element count, with the products
     * overflow-checked so the agreement test itself cannot wrap. */
    bool dimsMatch = (inDim == actualIn && outDim == actualOut) ||
                     (inDim == actualOut && outDim == actualIn);
    if (!dimsMatch) {
        size_t wElems = 0, pElems = 0;
        if (!rudy_ck_mul((size_t)inDim, (size_t)outDim, &wElems)) return false;
        if (!rudy_ck_mul((size_t)actualIn, (size_t)actualOut, &pElems)) return false;
        if (wElems != pElems) return false;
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

    size_t aSize = 0, bSize = 0;
    if (!loraProjShape(p->in_dim, p->out_dim, p->rank, &aSize, &bSize, NULL)) return false;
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

    /* The four fields above are the file's own claims and they size the two
     * buffers and the payload read that follows. Reject implausible dims and
     * any payload that the rest of the file cannot back BEFORE allocating, so a
     * forged projection cannot wrap a product or read past EOF. */
    size_t aSize = 0, bSize = 0, payloadBytes = 0;
    if (!loraProjShape(in_dim, out_dim, rank, &aSize, &bSize, &payloadBytes)) {
        fprintf(stderr,
                "[LoRA] Error: .lora projection declares invalid dims "
                "(in_dim=%d, out_dim=%d, rank=%d)\n", in_dim, out_dim, rank);
        return false;
    }
    int64_t remaining = loraRemainingBytes(f);
    if (remaining >= 0 && (uint64_t)remaining < payloadBytes) {
        fprintf(stderr,
                "[LoRA] Error: .lora projection payload is truncated "
                "(needs %llu bytes, %lld available)\n",
                (unsigned long long)payloadBytes, (long long)remaining);
        return false;
    }

    rmdlLoraInitProjection(p, in_dim, out_dim, rank, scale);
    if (!p->a || !p->b) {
        fprintf(stderr, "[LoRA] Error: cannot allocate .lora projection matrices "
                        "(in_dim=%d, out_dim=%d, rank=%d)\n", in_dim, out_dim, rank);
        return false;
    }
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

    /* Payload bytes are written into the GGUF tensor-info section, so they go
     * through the same checked element products as the readers. */
    size_t aElems = 0, bElems = 0, aBytes = 0, bBytes = 0;
    if (!loraProjShape(p->in_dim, p->out_dim, p->rank, &aElems, &bElems, NULL)) return;
    if (!rudy_ck_mul(aElems, sizeof(float), &aBytes)) return;
    if (!rudy_ck_mul(bElems, sizeof(float), &bBytes)) return;

    // Tensor A: shape (ne[0] = in_dim, ne[1] = rank)
    GgufLoraTensorEntry* ta = &entries[(*count)++];
    snprintf(ta->name, sizeof(ta->name), "%s.lora_a", baseName);
    ta->ne[0] = (uint64_t)p->in_dim;
    ta->ne[1] = (uint64_t)p->rank;
    ta->size_bytes = (uint64_t)aBytes;
    ta->data = p->a;
    ta->offset = 0;

    // Tensor B: shape (ne[0] = rank, ne[1] = out_dim)
    GgufLoraTensorEntry* tb = &entries[(*count)++];
    snprintf(tb->name, sizeof(tb->name), "%s.lora_b", baseName);
    tb->ne[0] = (uint64_t)p->rank;
    tb->ne[1] = (uint64_t)p->out_dim;
    tb->size_bytes = (uint64_t)bBytes;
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
        if (entries[i].size_bytes > UINT64_MAX - currentOffset) {
            fprintf(stderr, "[LoRA] Error: GGUF adapter payload offsets overflow\n");
            free(entries);
            fclose(f);
            return false;
        }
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

    /* n_layers indexes the fixed layers[RMDL_LORA_MAX_LAYERS] array: use the
     * file's value only after range-checking it, never as a loop bound. A
     * corrupt .lora is rejected whole rather than half-loaded. */
    if (n_layers <= 0 || n_layers > RMDL_LORA_MAX_LAYERS) {
        fprintf(stderr, "[LoRA] Error: .lora header declares %d layers (supported: 1..%d)\n",
                n_layers, RMDL_LORA_MAX_LAYERS);
        return NULL;
    }
    if (rank <= 0 || rank > RMDL_LORA_MAX_RANK) {
        fprintf(stderr, "[LoRA] Error: .lora header declares rank %d (supported: 1..%d)\n",
                rank, RMDL_LORA_MAX_RANK);
        return NULL;
    }
    if (!isfinite(alpha)) {
        fprintf(stderr, "[LoRA] Warning: .lora header declares a non-finite alpha; using 16.0\n");
    }
    alpha = loraSaneAlpha(alpha);

    RmdlLoraAdapter* adapter = rmdlLoraCreate(n_layers, rank, alpha);
    if (!adapter) return NULL;
    strncpy(adapter->name, name, sizeof(adapter->name) - 1);

    for (int32_t l = 0; l < adapter->n_layers; l++) {
        RmdlLoraLayer* lay = &adapter->layers[l];
        if (!loadProjBin(f, &lay->q_proj) ||
            !loadProjBin(f, &lay->k_proj) ||
            !loadProjBin(f, &lay->v_proj) ||
            !loadProjBin(f, &lay->qkv_proj) ||
            !loadProjBin(f, &lay->out_proj) ||
            !loadProjBin(f, &lay->ssm_out) ||
            !loadProjBin(f, &lay->gate_proj) ||
            !loadProjBin(f, &lay->up_proj) ||
            !loadProjBin(f, &lay->down_proj)) {
            fprintf(stderr, "[LoRA] Error: .lora adapter is truncated or corrupt in layer %d\n", l);
            rmdlLoraFree(adapter);
            return NULL;
        }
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
    alpha = loraSaneAlpha(alpha);

    RmdlLoraAdapter* adapter = rmdlLoraCreate(32, 16, alpha);
    if (!adapter) return NULL;

    for (int i = 0; i < tDict->capacity; i++) {
        DictEntry* e = &tDict->entries[i];
        if (!e->isOccupied || e->isTombstone || !IS_STRING(e->key) || !IS_TENSOR(e->value)) continue;

        const char* tName = AS_CSTRING(e->key);
        ObjTensor* wt = AS_TENSOR(e->value);

        int32_t layerIdx = -1;
        if (!loraResolveLayer(tName, adapter, &layerIdx)) continue;

        RmdlLoraLayer* lay = &adapter->layers[layerIdx];
        RmdlLoraProjection* proj = resolveProjSlot(lay, tName);
        if (!proj) continue;

        bool isA = (strstr(tName, "lora_a") || strstr(tName, "lora_A") || strstr(tName, "loraA"));
        bool isB = (strstr(tName, "lora_b") || strstr(tName, "lora_B") || strstr(tName, "loraB"));

        /* The tensor shape is the single source of truth for an in-memory
         * adapter: both dims must be positive and within cap, and their product
         * must equal totalElements, which is what sizes the buffer that the
         * dequantizer and every matmul then walk. `shape[]` is int64, so a
         * forged value must be rejected before the int32 truncation below. */
        if (isA && wt->ndim == 2) {
            int32_t rank = 0, in_dim = 0;
            size_t elems = 0;
            if (wt->shape[0] <= 0 || wt->shape[1] <= 0 || wt->totalElements <= 0 ||
                !loraMatrixShape((uint64_t)wt->shape[0], (uint64_t)wt->shape[1],
                                 RMDL_LORA_MAX_RANK, RMDL_LORA_MAX_DIM,
                                 (uint64_t)wt->totalElements, true,
                                 &rank, &in_dim, &elems)) {
                fprintf(stderr, "[LoRA] Error: adapter tensor '%s' has an invalid lora_A shape\n", tName);
                continue;
            }
            if ((proj->rank > 0 && proj->rank != rank) ||
                (proj->in_dim > 0 && proj->in_dim != in_dim)) {
                fprintf(stderr, "[LoRA] Error: adapter tensor '%s' disagrees with its pair "
                                "(rank %d, in_dim %d)\n", tName, rank, in_dim);
                continue;
            }
            float* buf = (float*)malloc(elems * sizeof(float));
            if (!buf) {
                fprintf(stderr, "[LoRA] Error: cannot allocate lora_A '%s' (%llu elements)\n",
                        tName, (unsigned long long)elems);
                continue;
            }
            if (proj->a) free(proj->a);
            proj->a = buf;
            proj->rank = rank;
            proj->in_dim = in_dim;
            proj->scale = alpha / (float)proj->rank;
            dequantize1DToFloat(wt, proj->a, (int64_t)elems);
        } else if (isB && wt->ndim == 2) {
            int32_t out_dim = 0, rank = 0;
            size_t elems = 0;
            if (wt->shape[0] <= 0 || wt->shape[1] <= 0 || wt->totalElements <= 0 ||
                !loraMatrixShape((uint64_t)wt->shape[0], (uint64_t)wt->shape[1],
                                 RMDL_LORA_MAX_DIM, RMDL_LORA_MAX_RANK,
                                 (uint64_t)wt->totalElements, true,
                                 &out_dim, &rank, &elems)) {
                fprintf(stderr, "[LoRA] Error: adapter tensor '%s' has an invalid lora_B shape\n", tName);
                continue;
            }
            if ((proj->rank > 0 && proj->rank != rank) ||
                (proj->out_dim > 0 && proj->out_dim != out_dim)) {
                fprintf(stderr, "[LoRA] Error: adapter tensor '%s' disagrees with its pair "
                                "(rank %d, out_dim %d)\n", tName, rank, out_dim);
                continue;
            }
            float* buf = (float*)malloc(elems * sizeof(float));
            if (!buf) {
                fprintf(stderr, "[LoRA] Error: cannot allocate lora_B '%s' (%llu elements)\n",
                        tName, (unsigned long long)elems);
                continue;
            }
            if (proj->b) free(proj->b);
            proj->b = buf;
            proj->rank = rank;
            proj->out_dim = out_dim;
            proj->scale = alpha / (float)proj->rank;
            dequantize1DToFloat(wt, proj->b, (int64_t)elems);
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
        if (klen > toRead && !loraSkip(f, klen - toRead, 1)) return NULL;

        uint32_t vtype = 0;
        if (fread(&vtype, sizeof(uint32_t), 1, f) != 1) return NULL;

        if (vtype == 6) { // f32
            float fval = 0.0f;
            if (fread(&fval, sizeof(float), 1, f) != 1) return NULL;
            if (strcmp(key, "adapter.lora.alpha") == 0) alpha = fval;
        } else if (vtype == 8) { // string
            uint64_t slen = 0;
            if (fread(&slen, sizeof(uint64_t), 1, f) != 1) return NULL;
            if (!loraSkip(f, slen, 1)) return NULL;
        } else if (vtype == 4 || vtype == 5) {
            if (!loraSkip(f, 1, 4)) return NULL;
        } else if (vtype == 10 || vtype == 11) {
            if (!loraSkip(f, 1, 8)) return NULL;
        } else {
            if (!loraSkip(f, 1, 4)) return NULL;
        }
    }
    alpha = loraSaneAlpha(alpha);

    typedef struct {
        char name[128];
        uint32_t ndims;
        uint64_t dims[4];
        uint32_t type;
        uint64_t offset;
    } TempTensorInfo;

    /* n_tensors sizes the descriptor table and bounds the loop that fills it.
     * Reject a count this file cannot possibly back, or one whose table size
     * would wrap, BEFORE the multiplication. */
    int64_t fileSize = loraStreamSize(f);
    size_t tinfoBytes = 0;
    if (n_tensors == 0 || n_tensors > RMDL_LORA_MAX_TENSORS ||
        (fileSize > 0 && !rudy_count_ok(n_tensors, (size_t)fileSize, 24)) ||
        !rudy_ck_mul((size_t)n_tensors, sizeof(TempTensorInfo), &tinfoBytes)) {
        fprintf(stderr,
                "[LoRA] Error: implausible GGUF adapter header "
                "(tensor_count=%llu, file_size=%lld)\n",
                (unsigned long long)n_tensors, (long long)fileSize);
        return NULL;
    }
    /* calloc, not malloc: dims[] is only filled up to the declared rank, and a
     * rank<2 record must read as "no shape" rather than stack garbage. */
    TempTensorInfo* tinfo = (TempTensorInfo*)rudy_ck_calloc((size_t)n_tensors, sizeof(TempTensorInfo));
    if (!tinfo) return NULL;

    int64_t maxLayer = 0;
    int32_t maxRank = 4;

    for (uint64_t t = 0; t < n_tensors; t++) {
        uint64_t nlen = 0;
        if (fread(&nlen, sizeof(uint64_t), 1, f) != 1) { free(tinfo); return NULL; }
        size_t toRead = (nlen < 127) ? (size_t)nlen : 127;
        if (fread(tinfo[t].name, 1, toRead, f) != toRead) { free(tinfo); return NULL; }
        tinfo[t].name[toRead] = '\0';
        if (nlen > toRead && !loraSkip(f, nlen - toRead, 1)) { free(tinfo); return NULL; }

        uint32_t ndims = 0;
        if (fread(&ndims, sizeof(uint32_t), 1, f) != 1) { free(tinfo); return NULL; }
        /* GGML_MAX_DIMS is 4; anything above that is a forged header, and the
         * dims[4] array below could not hold it anyway. */
        if (ndims > 8) {
            fprintf(stderr, "[LoRA] Error: GGUF adapter tensor '%s' declares %u dimensions\n",
                    tinfo[t].name, ndims);
            free(tinfo);
            return NULL;
        }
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

        int64_t lIdx = 0;
        if (loraParseLayerIndex(tinfo[t].name, "blk.", &lIdx)) {
            if (lIdx >= RMDL_LORA_MAX_LAYERS) {
                fprintf(stderr,
                        "[LoRA] Error: GGUF adapter tensor '%s' references layer %lld "
                        "(supported: 0..%d)\n",
                        tinfo[t].name, (long long)lIdx, RMDL_LORA_MAX_LAYERS - 1);
                free(tinfo);
                return NULL;
            }
            if (lIdx > maxLayer) maxLayer = lIdx;
        }
        if (strstr(tinfo[t].name, ".lora_a") && ndims >= 2) {
            if (tinfo[t].dims[1] > (uint64_t)RMDL_LORA_MAX_RANK) {
                fprintf(stderr, "[LoRA] Error: GGUF adapter tensor '%s' declares rank %llu "
                                "(supported: 1..%d)\n",
                        tinfo[t].name, (unsigned long long)tinfo[t].dims[1], RMDL_LORA_MAX_RANK);
                free(tinfo);
                return NULL;
            }
            if ((int32_t)tinfo[t].dims[1] > maxRank) maxRank = (int32_t)tinfo[t].dims[1];
        }
    }

    int32_t nLayers = (int32_t)maxLayer + 1;
    if (nLayers <= 0) nLayers = 32;
    RmdlLoraAdapter* adapter = rmdlLoraCreate(nLayers, maxRank, alpha);
    if (!adapter) { free(tinfo); return NULL; }

    /* Tensor payloads start after the descriptor section, 32-byte aligned. */
    long long hEnd = FTELL64(f);
    if (hEnd < 0) { free(tinfo); rmdlLoraFree(adapter); return NULL; }
    long long pad = (32 - (hEnd % 32)) % 32;
    int64_t dataOffset = (int64_t)(hEnd + pad);
    if (fileSize > 0 && dataOffset > fileSize) {
        fprintf(stderr, "[LoRA] Error: GGUF adapter tensor section starts past end of file\n");
        free(tinfo);
        rmdlLoraFree(adapter);
        return NULL;
    }

    for (uint64_t t = 0; t < n_tensors; t++) {
        int64_t lIdx64 = -1;
        if (!loraParseLayerIndex(tinfo[t].name, "blk.", &lIdx64)) continue;
        if (lIdx64 < 0 || lIdx64 >= adapter->n_layers || lIdx64 >= RMDL_LORA_MAX_LAYERS) continue;
        int32_t lIdx = (int32_t)lIdx64;
        RmdlLoraLayer* lay = &adapter->layers[lIdx];

        RmdlLoraProjection* p = resolveProjSlot(lay, tinfo[t].name);
        if (!p) continue;

        bool isA = (strstr(tinfo[t].name, ".lora_a") != NULL);
        bool isB = (strstr(tinfo[t].name, ".lora_b") != NULL);
        if (!isA && !isB) continue;
        if (tinfo[t].ndims < 2) {
            fprintf(stderr, "[LoRA] Error: GGUF adapter tensor '%s' has rank %u, expected 2\n",
                    tinfo[t].name, tinfo[t].ndims);
            free(tinfo);
            rmdlLoraFree(adapter);
            return NULL;
        }

        /* Descriptor dims are uint64 and were unvalidated before this point:
         * bound each against the role the name claims (A is [in_dim, rank],
         * B is [rank, out_dim]) so they fit int32 and cannot wrap the element
         * count that sizes the buffer. */
        int32_t cap0 = isA ? RMDL_LORA_MAX_DIM : RMDL_LORA_MAX_RANK;
        int32_t cap1 = isA ? RMDL_LORA_MAX_RANK : RMDL_LORA_MAX_DIM;
        int32_t d0 = 0, d1 = 0;
        size_t nElems = 0;
        if (!loraMatrixShape(tinfo[t].dims[0], tinfo[t].dims[1], cap0, cap1, 0, false,
                             &d0, &d1, &nElems)) {
            fprintf(stderr, "[LoRA] Error: GGUF adapter tensor '%s' has an invalid 2-D shape\n",
                    tinfo[t].name);
            free(tinfo);
            rmdlLoraFree(adapter);
            return NULL;
        }

        /* The descriptor offset is file-relative and attacker-controlled: bound
         * it, and the payload it introduces, against the real file length
         * before casting to int64 or seeking, so it cannot wrap or read EOF. */
        size_t payloadBytes = 0;
        if (!rudy_ck_mul(nElems, sizeof(float), &payloadBytes) ||
            tinfo[t].offset > (uint64_t)(INT64_MAX - dataOffset)) {
            fprintf(stderr, "[LoRA] Error: GGUF adapter tensor '%s' payload is outside the file\n",
                    tinfo[t].name);
            free(tinfo);
            rmdlLoraFree(adapter);
            return NULL;
        }
        if (fileSize > 0) {
            uint64_t dataSection = (uint64_t)(fileSize - dataOffset);
            if (tinfo[t].offset > dataSection || payloadBytes > dataSection - tinfo[t].offset) {
                fprintf(stderr, "[LoRA] Error: GGUF adapter tensor '%s' payload is outside the file "
                                "(offset=%llu, bytes=%llu, section=%llu)\n",
                        tinfo[t].name, (unsigned long long)tinfo[t].offset,
                        (unsigned long long)payloadBytes,
                        (unsigned long long)dataSection);
                free(tinfo);
                rmdlLoraFree(adapter);
                return NULL;
            }
        }
        if (FSEEK64(f, dataOffset + (int64_t)tinfo[t].offset, SEEK_SET) != 0) {
            fprintf(stderr, "[LoRA] Error: cannot seek to GGUF adapter tensor '%s'\n", tinfo[t].name);
            free(tinfo);
            rmdlLoraFree(adapter);
            return NULL;
        }

        /* A is [in_dim, rank], B is [rank, out_dim]: each buffer is sized from
         * its own descriptor, and the two must agree on the shared rank. No
         * fallback guess of the missing dimension is used for sizing, because
         * A's record alone cannot say what B's out_dim will be (that guess is
         * what used to under-allocate B for non-square projections). */
        if (isA) {
            int32_t inDim = d0, r = d1;
            /* The rank is shared by A and B and must agree whichever loads
             * first: rmdlLoraApply strides both matrices with it. */
            if ((p->rank != 0 && p->rank != r) || (p->in_dim != 0 && p->in_dim != inDim)) {
                fprintf(stderr, "[LoRA] Error: GGUF adapter tensor '%s' disagrees with its pair "
                                "(rank %d, in_dim %d)\n", tinfo[t].name, r, inDim);
                free(tinfo);
                rmdlLoraFree(adapter);
                return NULL;
            }
            if (!p->a) {
                p->a = (float*)malloc(payloadBytes);
                if (!p->a) {
                    fprintf(stderr, "[LoRA] Error: cannot allocate GGUF adapter tensor '%s'\n",
                            tinfo[t].name);
                    free(tinfo);
                    rmdlLoraFree(adapter);
                    return NULL;
                }
            }
            p->rank = r;
            p->in_dim = inDim;
            p->scale = alpha / (float)r;
            if (fread(p->a, sizeof(float), nElems, f) != nElems) {
                fprintf(stderr, "[LoRA] Error: GGUF adapter tensor '%s' is truncated\n", tinfo[t].name);
                free(tinfo);
                rmdlLoraFree(adapter);
                return NULL;
            }
        } else {
            int32_t r = d0, outDim = d1;
            if ((p->rank != 0 && p->rank != r) || (p->out_dim != 0 && p->out_dim != outDim)) {
                fprintf(stderr, "[LoRA] Error: GGUF adapter tensor '%s' disagrees with its pair "
                                "(rank %d, out_dim %d)\n", tinfo[t].name, r, outDim);
                free(tinfo);
                rmdlLoraFree(adapter);
                return NULL;
            }
            if (!p->b) {
                p->b = (float*)malloc(payloadBytes);
                if (!p->b) {
                    fprintf(stderr, "[LoRA] Error: cannot allocate GGUF adapter tensor '%s'\n",
                            tinfo[t].name);
                    free(tinfo);
                    rmdlLoraFree(adapter);
                    return NULL;
                }
            }
            p->rank = r;
            p->out_dim = outDim;
            p->scale = alpha / (float)r;
            if (fread(p->b, sizeof(float), nElems, f) != nElems) {
                fprintf(stderr, "[LoRA] Error: GGUF adapter tensor '%s' is truncated\n", tinfo[t].name);
                free(tinfo);
                rmdlLoraFree(adapter);
                return NULL;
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

    /* Sizes come from the same checked products the loaders use, so the byte
     * counts written into the safetensors header cannot wrap. */
    size_t aElems = 0, bElems = 0;
    if (!loraProjShape(p->in_dim, p->out_dim, p->rank, &aElems, &bElems, NULL)) return;

    // lora_A: [rank, in_dim]
    PeftTensorEntry* ta = &entries[(*count)++];
    snprintf(ta->name, sizeof(ta->name), "base_model.model.model.layers.%d.%s.lora_A.weight", layer, modName);
    ta->shape[0] = (uint64_t)p->rank;
    ta->shape[1] = (uint64_t)p->in_dim;
    ta->data = p->a;
    ta->numElements = aElems;
    ta->offset = 0;

    // lora_B: [out_dim, rank]
    PeftTensorEntry* tb = &entries[(*count)++];
    snprintf(tb->name, sizeof(tb->name), "base_model.model.model.layers.%d.%s.lora_B.weight", layer, modName);
    tb->shape[0] = (uint64_t)p->out_dim;
    tb->shape[1] = (uint64_t)p->rank;
    tb->data = p->b;
    tb->numElements = bElems;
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
    PeftTensorEntry* entries = (PeftTensorEntry*)rudy_ck_calloc(maxTensors, sizeof(PeftTensorEntry));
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

    size_t currentOffset = 0;
    for (size_t i = 0; i < tensorCount; i++) {
        entries[i].offset = currentOffset;
        size_t tBytes = 0, offEnd = 0;
        if (!rudy_ck_mul(entries[i].numElements, sizeof(float), &tBytes) ||
            !rudy_ck_add(currentOffset, tBytes, &offEnd)) {
            free(jsonBuf);
            free(entries);
            return false;
        }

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
            if (colon) alpha = (float)strtod(colon + 1, NULL);
        }
        const char* pR = strstr(cBuf, "\"r\"");
        if (pR) {
            const char* colon = strchr(pR, ':');
            if (colon) {
                long v = strtol(colon + 1, NULL, 10);
                if (v > 0 && v <= RMDL_LORA_MAX_RANK) cfgRank = (int)v;
            }
        }
    }
    alpha = loraSaneAlpha(alpha);

    FILE* fIn = fopen(safeFile, "rb");
    if (!fIn) return NULL;

    uint64_t headerLen = 0;
    if (fread(&headerLen, sizeof(uint64_t), 1, fIn) != 1 || headerLen == 0 || headerLen > 50 * 1024 * 1024) {
        fclose(fIn);
        return NULL;
    }

    size_t headerBytes = 0;
    if (!rudy_ck_add((size_t)headerLen, 1, &headerBytes)) { fclose(fIn); return NULL; }
    char* header = (char*)malloc(headerBytes);
    if (!header) { fclose(fIn); return NULL; }
    if (fread(header, 1, (size_t)headerLen, fIn) != (size_t)headerLen) {
        free(header);
        fclose(fIn);
        return NULL;
    }
    header[headerLen] = '\0';
    uint64_t dataOffsetBase = 8 + headerLen;
    int64_t fileSize = loraStreamSize(fIn);

    /* The header names every layer; the highest index it mentions sets the
     * adapter size. Reject - not clamp - an index the fixed layers[] array
     * cannot hold, so a malformed export fails loudly instead of silently
     * dropping tensors. */
    int64_t maxLayer = 0;
    const char* cur = header;
    while ((cur = strstr(cur, "layers.")) != NULL) {
        int64_t lIdx = -1;
        if (loraParseLayerIndex(cur, "layers.", &lIdx)) {
            if (lIdx >= RMDL_LORA_MAX_LAYERS) {
                fprintf(stderr, "[LoRA] Error: PEFT safetensors header references layer %lld "
                                "(supported: 0..%d)\n", (long long)lIdx, RMDL_LORA_MAX_LAYERS - 1);
                free(header);
                fclose(fIn);
                return NULL;
            }
            if (lIdx > maxLayer) maxLayer = lIdx;
        }
        cur += 7;
    }

    RmdlLoraAdapter* adapter = rmdlLoraCreate((int32_t)(maxLayer + 1), cfgRank, alpha);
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

        int64_t layerIdx64 = -1;
        if (!loraParseLayerIndex(tName, "layers.", &layerIdx64)) continue;
        if (layerIdx64 < 0 || layerIdx64 >= adapter->n_layers ||
            layerIdx64 >= RMDL_LORA_MAX_LAYERS) continue;
        int32_t layerIdx = (int32_t)layerIdx64;

        RmdlLoraLayer* lay = &adapter->layers[layerIdx];
        RmdlLoraProjection* proj = resolveProjSlot(lay, tName);
        if (!proj) continue;

        bool isA = (strstr(tName, "lora_A") || strstr(tName, "lora_a") || strstr(tName, "loraA"));
        bool isB = (strstr(tName, "lora_B") || strstr(tName, "lora_b") || strstr(tName, "loraB"));
        if (!isA && !isB) continue;

        /* A is [rank, in_dim], B is [out_dim, rank]. Validate both dims, then
         * require the declared data_offsets range to be exactly the payload the
         * shape needs and to lie inside the file: the range is what the read
         * below trusts, so nothing smaller is acceptable. */
        int32_t sd0 = 0, sd1 = 0;
        size_t total = 0;
        int32_t cap0 = isA ? RMDL_LORA_MAX_RANK : RMDL_LORA_MAX_DIM;
        int32_t cap1 = isA ? RMDL_LORA_MAX_DIM : RMDL_LORA_MAX_RANK;
        if (!loraMatrixShape(d0, d1, cap0, cap1, 0, false, &sd0, &sd1, &total)) {
            fprintf(stderr, "[LoRA] Error: PEFT tensor '%s' has an invalid 2-D shape\n", tName);
            continue;
        }
        uint64_t elemBytes = (isF16 || isBF16) ? 2u : 4u;
        uint64_t payloadBytes = 0;
        if (!rudy_ck_mul_u64((uint64_t)total, elemBytes, &payloadBytes) ||
            offEnd <= offStart || offEnd - offStart != payloadBytes ||
            offStart > UINT64_MAX - dataOffsetBase ||
            dataOffsetBase + offStart > (uint64_t)INT64_MAX ||
            (fileSize >= 0 && (dataOffsetBase + offStart > (uint64_t)fileSize ||
                               payloadBytes > (uint64_t)fileSize - (dataOffsetBase + offStart)))) {
            fprintf(stderr, "[LoRA] Error: PEFT tensor '%s' has a data range outside the file "
                            "(bytes=%llu)\n", tName, (unsigned long long)(offEnd - offStart));
            continue;
        }
        if (FSEEK64(fIn, (int64_t)(dataOffsetBase + offStart), SEEK_SET) != 0) {
            fprintf(stderr, "[LoRA] Error: cannot seek to PEFT tensor '%s'\n", tName);
            continue;
        }

        /* Each matrix is allocated from its own validated shape; the missing
         * dimension of the pair is never guessed, since a guess used to
         * under-allocate B for non-square projections. */
        if (isA) {
            int32_t r = sd0, inDim = sd1;
            /* A and B share one rank; rmdlLoraApply strides both with it, so a
             * mismatch must be rejected whichever tensor arrives first. */
            if ((proj->rank != 0 && proj->rank != r) ||
                (proj->in_dim != 0 && proj->in_dim != inDim)) {
                fprintf(stderr, "[LoRA] Error: PEFT tensor '%s' disagrees with its pair "
                                "(rank %d, in_dim %d)\n", tName, r, inDim);
                continue;
            }
            float* buf = (float*)malloc(total * sizeof(float));
            if (!buf) {
                fprintf(stderr, "[LoRA] Error: cannot allocate PEFT tensor '%s'\n", tName);
                continue;
            }
            if (isF16 || isBF16) {
                uint16_t* tmp = (uint16_t*)malloc((size_t)payloadBytes);
                if (!tmp || fread(tmp, 1, (size_t)payloadBytes, fIn) != (size_t)payloadBytes) {
                    free(tmp);
                    free(buf);
                    fprintf(stderr, "[LoRA] Error: PEFT tensor '%s' is truncated\n", tName);
                    continue;
                }
                for (size_t k = 0; k < total; k++) {
                    buf[k] = isBF16 ? rmdlBf16ToFloat(tmp[k]) : rmdlFp16ToFloat(tmp[k]);
                }
                free(tmp);
            } else if (fread(buf, sizeof(float), total, fIn) != total) {
                free(buf);
                fprintf(stderr, "[LoRA] Error: PEFT tensor '%s' is truncated\n", tName);
                continue;
            }
            if (proj->a) free(proj->a);
            proj->a = buf;
            proj->rank = r;
            proj->in_dim = inDim;
            proj->scale = alpha / (float)r;
        } else {
            int32_t outDim = sd0, r = sd1;
            if ((proj->rank != 0 && proj->rank != r) ||
                (proj->out_dim != 0 && proj->out_dim != outDim)) {
                fprintf(stderr, "[LoRA] Error: PEFT tensor '%s' disagrees with its pair "
                                "(rank %d, out_dim %d)\n", tName, r, outDim);
                continue;
            }
            float* buf = (float*)malloc(total * sizeof(float));
            if (!buf) {
                fprintf(stderr, "[LoRA] Error: cannot allocate PEFT tensor '%s'\n", tName);
                continue;
            }
            if (isF16 || isBF16) {
                uint16_t* tmp = (uint16_t*)malloc((size_t)payloadBytes);
                if (!tmp || fread(tmp, 1, (size_t)payloadBytes, fIn) != (size_t)payloadBytes) {
                    free(tmp);
                    free(buf);
                    fprintf(stderr, "[LoRA] Error: PEFT tensor '%s' is truncated\n", tName);
                    continue;
                }
                for (size_t k = 0; k < total; k++) {
                    buf[k] = isBF16 ? rmdlBf16ToFloat(tmp[k]) : rmdlFp16ToFloat(tmp[k]);
                }
                free(tmp);
            } else if (fread(buf, sizeof(float), total, fIn) != total) {
                free(buf);
                fprintf(stderr, "[LoRA] Error: PEFT tensor '%s' is truncated\n", tName);
                continue;
            }
            if (proj->b) free(proj->b);
            proj->b = buf;
            proj->rank = r;
            proj->out_dim = outDim;
            proj->scale = alpha / (float)r;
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
    dictSetByCString(d, "name", OBJ_VAL(copyString(ad->name, (int)strlen(ad->name))));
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
