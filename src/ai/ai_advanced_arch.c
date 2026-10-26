#include "rudy/ai/ai_advanced_arch.h"
#include "rudy/ai/autograd.h"
#include "rudy/ai/cuda_autograd.h"
#include "rudy/core/memory.h"
#include "rudy/ai/nn.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define keyStr copyCString

// ============================================================================
// 1. RINA: Multi-Head Latent Attention (MLA)
// ============================================================================

Value nnMLANative(int argCount, Value* args) {
    if (argCount < 1 || !IS_NUMBER(args[0])) {
        runtimeError("nn.MLA(dim, [latent_dim=dim/4], [num_heads=4]) requires dim.");
        return NONE_VAL;
    }
    int64_t dim = (int64_t)AS_NUMBER(args[0]);
    int64_t latent_dim = (argCount >= 2 && IS_NUMBER(args[1])) ? (int64_t)AS_NUMBER(args[1]) : (dim / 4 > 0 ? dim / 4 : 1);
    int64_t num_heads = (argCount >= 3 && IS_NUMBER(args[2])) ? (int64_t)AS_NUMBER(args[2]) : 4;

    int64_t shape_q[] = {dim, dim};
    int64_t shape_dkv[] = {dim, latent_dim};
    int64_t shape_uk[] = {latent_dim, dim};
    int64_t shape_uv[] = {latent_dim, dim};
    int64_t shape_o[] = {dim, dim};

    ObjTensor* w_q = tensorRandn(2, shape_q);
    push(OBJ_VAL(w_q));
    ObjTensor* w_dkv = tensorRandn(2, shape_dkv);
    push(OBJ_VAL(w_dkv));
    ObjTensor* w_uk = tensorRandn(2, shape_uk);
    push(OBJ_VAL(w_uk));
    ObjTensor* w_uv = tensorRandn(2, shape_uv);
    push(OBJ_VAL(w_uv));
    ObjTensor* w_o = tensorRandn(2, shape_o);
    push(OBJ_VAL(w_o));

    double scale = 1.0 / sqrt((double)dim);
    double scale_lat = 1.0 / sqrt((double)latent_dim);
    for (int64_t i = 0; i < w_q->totalElements; i++) w_q->data[i] *= scale;
    for (int64_t i = 0; i < w_dkv->totalElements; i++) w_dkv->data[i] *= scale;
    for (int64_t i = 0; i < w_uk->totalElements; i++) w_uk->data[i] *= scale_lat;
    for (int64_t i = 0; i < w_uv->totalElements; i++) w_uv->data[i] *= scale_lat;
    for (int64_t i = 0; i < w_o->totalElements; i++) w_o->data[i] *= scale;

    w_q->requiresGrad = true;
    w_dkv->requiresGrad = true;
    w_uk->requiresGrad = true;
    w_uv->requiresGrad = true;
    w_o->requiresGrad = true;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "type", OBJ_VAL(keyStr("MLA")));
    dictSet(d, OBJ_VAL(keyStr("dim")), INT_VAL(dim));
    dictSet(d, OBJ_VAL(keyStr("latent_dim")), INT_VAL(latent_dim));
    dictSet(d, OBJ_VAL(keyStr("num_heads")), INT_VAL(num_heads));
    dictSet(d, OBJ_VAL(keyStr("w_q")), OBJ_VAL(w_q));
    dictSet(d, OBJ_VAL(keyStr("w_dkv")), OBJ_VAL(w_dkv));
    dictSet(d, OBJ_VAL(keyStr("w_uk")), OBJ_VAL(w_uk));
    dictSet(d, OBJ_VAL(keyStr("w_uv")), OBJ_VAL(w_uv));
    dictSet(d, OBJ_VAL(keyStr("w_o")), OBJ_VAL(w_o));

    ObjList* p = newList();
    push(OBJ_VAL(p));
    listAppend(p, OBJ_VAL(w_q));
    listAppend(p, OBJ_VAL(w_dkv));
    listAppend(p, OBJ_VAL(w_uk));
    listAppend(p, OBJ_VAL(w_uv));
    listAppend(p, OBJ_VAL(w_o));
    dictSet(d, OBJ_VAL(keyStr("parameters")), OBJ_VAL(p));
    pop(); // p
    pop(); // d
    pop(); // w_o
    pop(); // w_uv
    pop(); // w_uk
    pop(); // w_dkv
    pop(); // w_q
    return OBJ_VAL(d);
}

// ============================================================================
// 2. RINA: Mixture of Experts (MoE)
// ============================================================================

Value nnMoENative(int argCount, Value* args) {
    if (argCount < 2 || !IS_NUMBER(args[0]) || !IS_NUMBER(args[1])) {
        runtimeError("nn.MoE(in_features, out_features, [num_experts=4], [top_k=2]) requires 2 dimensions.");
        return NONE_VAL;
    }
    int64_t in_features = (int64_t)AS_NUMBER(args[0]);
    int64_t out_features = (int64_t)AS_NUMBER(args[1]);
    int64_t num_experts = (argCount >= 3 && IS_NUMBER(args[2])) ? (int64_t)AS_NUMBER(args[2]) : 4;
    int64_t top_k = (argCount >= 4 && IS_NUMBER(args[3])) ? (int64_t)AS_NUMBER(args[3]) : 2;
    if (top_k > num_experts) top_k = num_experts;

    int64_t gate_shape[] = {in_features, num_experts};
    ObjTensor* gate_w = tensorRandn(2, gate_shape);
    push(OBJ_VAL(gate_w));
    gate_w->requiresGrad = true;

    ObjList* expert_list = newList();
    push(OBJ_VAL(expert_list));
    ObjList* p = newList();
    push(OBJ_VAL(p));
    listAppend(p, OBJ_VAL(gate_w));

    double scale = 1.0 / sqrt((double)in_features);
    for (int64_t i = 0; i < gate_w->totalElements; i++) gate_w->data[i] *= scale;

    int64_t exp_shape[] = {in_features, out_features};
    for (int64_t e = 0; e < num_experts; e++) {
        ObjTensor* ew = tensorRandn(2, exp_shape);
        push(OBJ_VAL(ew));
        for (int64_t i = 0; i < ew->totalElements; i++) ew->data[i] *= scale;
        ew->requiresGrad = true;
        listAppend(expert_list, OBJ_VAL(ew));
        listAppend(p, OBJ_VAL(ew));
        pop(); // ew
    }

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "type", OBJ_VAL(keyStr("MoE")));
    dictSet(d, OBJ_VAL(keyStr("in_features")), INT_VAL(in_features));
    dictSet(d, OBJ_VAL(keyStr("out_features")), INT_VAL(out_features));
    dictSet(d, OBJ_VAL(keyStr("num_experts")), INT_VAL(num_experts));
    dictSet(d, OBJ_VAL(keyStr("top_k")), INT_VAL(top_k));
    dictSet(d, OBJ_VAL(keyStr("gate_w")), OBJ_VAL(gate_w));
    dictSet(d, OBJ_VAL(keyStr("experts")), OBJ_VAL(expert_list));
    dictSet(d, OBJ_VAL(keyStr("parameters")), OBJ_VAL(p));

    pop(); // d
    pop(); // p
    pop(); // expert_list
    pop(); // gate_w
    return OBJ_VAL(d);
}

// ============================================================================
// 3. RINA: Rotary Position Embedding (RoPE)
// ============================================================================

Value nnRoPENative(int argCount, Value* args) {
    if (argCount < 1 || !IS_NUMBER(args[0])) {
        runtimeError("nn.RoPE(dim, [max_seq_len=2048], [base=10000.0]) requires dim.");
        return NONE_VAL;
    }
    int64_t dim = (int64_t)AS_NUMBER(args[0]);
    int64_t max_seq = (argCount >= 2 && IS_NUMBER(args[1])) ? (int64_t)AS_NUMBER(args[1]) : 2048;
    double base = (argCount >= 3 && IS_NUMBER(args[2])) ? AS_NUMBER(args[2]) : 10000.0;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "type", OBJ_VAL(keyStr("RoPE")));
    dictSet(d, OBJ_VAL(keyStr("dim")), INT_VAL(dim));
    dictSet(d, OBJ_VAL(keyStr("max_seq_len")), INT_VAL(max_seq));
    dictSet(d, OBJ_VAL(keyStr("base")), NUMBER_VAL(base));
    dictSetByCString(d, "parameters", OBJ_VAL(newList()));
    return pop();
}

/* ---- P2-2d: device-resident RoPE cos/sin table cache ------------------------------
 * torch.apply_rotary_emb rebuilds cos/sin tables on the host every call and
 * stages them H2D per call. With RUDY_CUDA_RESIDENT=1 the tables are built
 * once per (seq, half, dim, offset, base) key and served from device memory;
 * the kernel runs through cudaRoPERawForward. Cache adopts its bytes into the
 * residency budget accounting (it is never LRU-evicted; slots are round-robin). */
#define RUDY_ROPE_TAB_SLOTS 4
typedef struct RudyRopeTab {
    int valid;
    int64_t seq, half, dim, offset;
    double base;
    void* devCos;
    void* devSin;
    size_t bytes;
} RudyRopeTab;
static RudyRopeTab g_ropeTabs[RUDY_ROPE_TAB_SLOTS];
static int g_ropeTabClock = 0;

static RudyRopeTab* ropeTabLookup(int64_t seq, int64_t half, int64_t dim,
                                  int64_t offset, double base) {
    for (int i = 0; i < RUDY_ROPE_TAB_SLOTS; i++) {
        RudyRopeTab* e = &g_ropeTabs[i];
        if (e->valid && e->seq == seq && e->half == half && e->dim == dim
            && e->offset == offset && e->base == base) {
            return e;
        }
    }
    return NULL;
}

static RudyRopeTab* ropeTabBuild(int64_t seq, int64_t half, int64_t dim,
                                 int64_t offset, double base) {
    size_t tabBytes = (size_t)(seq * half) * sizeof(double);
    if (tabBytes == 0) return NULL;
    void* dc = cudaAutogradAlloc(tabBytes);
    void* ds = cudaAutogradAlloc(tabBytes);
    if (dc == NULL || ds == NULL) {
        if (dc != NULL) cudaAutogradFree(dc);
        if (ds != NULL) cudaAutogradFree(ds);
        return NULL;
    }
    double* hc = (double*)malloc(tabBytes);
    double* hs = (double*)malloc(tabBytes);
    if (hc == NULL || hs == NULL) {
        free(hc);
        free(hs);
        cudaAutogradFree(dc);
        cudaAutogradFree(ds);
        return NULL;
    }
    for (int64_t m = 0; m < seq; m++) {
        double pos = (double)(m + offset);
        for (int64_t d = 0; d < half; d++) {
            double theta = pow(base, -((double)(2 * d) / (double)dim));
            double angle = pos * theta;
            hc[m * half + d] = cos(angle);
            hs[m * half + d] = sin(angle);
        }
    }
    bool okc = cudaAutogradMemcpyH2D(dc, hc, tabBytes);
    bool oks = cudaAutogradMemcpyH2D(ds, hs, tabBytes);
    free(hc);
    free(hs);
    if (!okc || !oks) {
        cudaAutogradFree(dc);
        cudaAutogradFree(ds);
        return NULL;
    }
    RudyRopeTab* e = &g_ropeTabs[g_ropeTabClock % RUDY_ROPE_TAB_SLOTS];
    g_ropeTabClock++;
    if (e->valid) {
        cudaAutogradFree(e->devCos);
        cudaAutogradFree(e->devSin);
        cudaAutogradResidencyReleaseExternal(e->bytes);
        e->valid = 0;
    }
    e->valid = 1;
    e->seq = seq;
    e->half = half;
    e->dim = dim;
    e->offset = offset;
    e->base = base;
    e->devCos = dc;
    e->devSin = ds;
    e->bytes = 2 * tabBytes;
    cudaAutogradResidencyAdoptExternal(e->bytes);
    return e;
}

Value torchApplyRotaryEmbNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.apply_rotary_emb(x, [offset=0], [base=10000.0]) requires a Tensor.");
        return NONE_VAL;
    }
    ObjTensor* x = AS_TENSOR(args[0]);
    int64_t offset = (argCount >= 2 && IS_NUMBER(args[1])) ? (int64_t)AS_NUMBER(args[1]) : 0;
    double base = (argCount >= 3 && IS_NUMBER(args[2])) ? AS_NUMBER(args[2]) : 10000.0;

    if (x->ndim < 2) return OBJ_VAL(x);
    int64_t seq_len = x->shape[x->ndim - 2];
    int64_t dim = x->shape[x->ndim - 1];
    if (dim % 2 != 0) dim--; // ensure even

    /* P2-2d: serve rotation tables from the device cache when residency is on. */
    if (x->onGpu && cudaAutogradIsAvailable() && cudaAutogradResidencyEnabled()) {
        int64_t dimE = x->shape[x->ndim - 1];
        if (dimE % 2 != 0) dimE--;
        int64_t halfE = dimE / 2;
        int64_t seqE = x->shape[x->ndim - 2];
        if (seqE > 0 && halfE > 0) {
            RudyRopeTab* e = ropeTabLookup(seqE, halfE, dimE, offset, base);
            if (e == NULL) e = ropeTabBuild(seqE, halfE, dimE, offset, base);
            if (e != NULL) {
                int batchesE = (int)(x->totalElements / (seqE * dimE));
                ObjTensor* ropeOut = newTensor(x->ndim, x->shape);
                if (ropeOut != NULL
                    && cudaRoPERawForward(x, e->devCos, e->devSin, ropeOut,
                                          batchesE, (int)seqE, 1, (int)dimE)) {
                    return OBJ_VAL(ropeOut);
                }
            }
        }
    }
    if (x->onGpu && cudaAutogradIsAvailable()) {
        int64_t half_dim = dim / 2;
        int64_t tab_shape[] = {seq_len, half_dim};
        ObjTensor* cos_tab = newTensor(2, tab_shape);
        push(OBJ_VAL(cos_tab));
        ObjTensor* sin_tab = newTensor(2, tab_shape);
        push(OBJ_VAL(sin_tab));
        for (int64_t m = 0; m < seq_len; m++) {
            double pos = (double)(m + offset);
            for (int64_t d = 0; d < half_dim; d++) {
                double theta = pow(base, -((double)(2 * d) / (double)dim));
                double angle = pos * theta;
                cos_tab->data[m * half_dim + d] = cos(angle);
                sin_tab->data[m * half_dim + d] = sin(angle);
            }
        }
        cos_tab->onGpu = true;
        sin_tab->onGpu = true;
        ObjTensor* gpuOut = newTensor(x->ndim, x->shape);
        push(OBJ_VAL(gpuOut));
        int num_heads = 1;
        int head_dim = (int)dim;
        int batches = (int)(x->totalElements / (seq_len * dim));
        if (cudaRoPEForward(x, cos_tab, sin_tab, gpuOut, batches, (int)seq_len, num_heads, head_dim)) {
            pop(); // gpuOut
            pop(); // sin_tab
            pop(); // cos_tab
            return OBJ_VAL(gpuOut);
        }
        pop();
        pop();
        pop();
    }

    ObjTensor* out = newTensor(x->ndim, x->shape);
    memcpy(out->data, x->data, (size_t)x->totalElements * sizeof(double));

    int64_t outer_batches = x->totalElements / (seq_len * x->shape[x->ndim - 1]);
    int64_t stride_seq = x->shape[x->ndim - 1];

    for (int64_t b = 0; b < outer_batches; b++) {
        for (int64_t m = 0; m < seq_len; m++) {
            double pos = (double)(m + offset);
            int64_t base_idx = b * (seq_len * stride_seq) + m * stride_seq;
            for (int64_t j = 0; j < dim; j += 2) {
                double theta = pow(base, -((double)j / (double)dim));
                double angle = pos * theta;
                double cos_val = cos(angle);
                double sin_val = sin(angle);

                double x0 = x->data[base_idx + j];
                double x1 = x->data[base_idx + j + 1];

                out->data[base_idx + j] = x0 * cos_val - x1 * sin_val;
                out->data[base_idx + j + 1] = x0 * sin_val + x1 * cos_val;
            }
        }
    }
    return OBJ_VAL(out);
}

// ============================================================================
// 4. RINA: K3 Delta Attention (KDA)
// ============================================================================

Value nnKDANative(int argCount, Value* args) {
    if (argCount < 1 || !IS_NUMBER(args[0])) {
        runtimeError("nn.KDA(dim, [num_heads=4]) requires dim.");
        return NONE_VAL;
    }
    int64_t dim = (int64_t)AS_NUMBER(args[0]);
    int64_t num_heads = (argCount >= 2 && IS_NUMBER(args[1])) ? (int64_t)AS_NUMBER(args[1]) : 4;

    int64_t shape[] = {dim, dim};
    ObjTensor* w_q = tensorRandn(2, shape);
    push(OBJ_VAL(w_q));
    ObjTensor* w_k = tensorRandn(2, shape);
    push(OBJ_VAL(w_k));
    ObjTensor* w_v = tensorRandn(2, shape);
    push(OBJ_VAL(w_v));
    ObjTensor* w_beta = tensorRandn(2, shape);
    push(OBJ_VAL(w_beta));

    double scale = 1.0 / sqrt((double)dim);
    for (int64_t i = 0; i < w_q->totalElements; i++) w_q->data[i] *= scale;
    for (int64_t i = 0; i < w_k->totalElements; i++) w_k->data[i] *= scale;
    for (int64_t i = 0; i < w_v->totalElements; i++) w_v->data[i] *= scale;
    for (int64_t i = 0; i < w_beta->totalElements; i++) w_beta->data[i] *= scale;

    w_q->requiresGrad = true;
    w_k->requiresGrad = true;
    w_v->requiresGrad = true;
    w_beta->requiresGrad = true;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "type", OBJ_VAL(keyStr("KDA")));
    dictSet(d, OBJ_VAL(keyStr("dim")), INT_VAL(dim));
    dictSet(d, OBJ_VAL(keyStr("num_heads")), INT_VAL(num_heads));
    dictSet(d, OBJ_VAL(keyStr("w_q")), OBJ_VAL(w_q));
    dictSet(d, OBJ_VAL(keyStr("w_k")), OBJ_VAL(w_k));
    dictSet(d, OBJ_VAL(keyStr("w_v")), OBJ_VAL(w_v));
    dictSet(d, OBJ_VAL(keyStr("w_beta")), OBJ_VAL(w_beta));

    ObjList* p = newList();
    push(OBJ_VAL(p));
    listAppend(p, OBJ_VAL(w_q));
    listAppend(p, OBJ_VAL(w_k));
    listAppend(p, OBJ_VAL(w_v));
    listAppend(p, OBJ_VAL(w_beta));
    dictSet(d, OBJ_VAL(keyStr("parameters")), OBJ_VAL(p));
    pop(); // p
    pop(); // d
    pop(); // w_beta
    pop(); // w_v
    pop(); // w_k
    pop(); // w_q
    return OBJ_VAL(d);
}

// ============================================================================
// 5. RINA: Matryoshka Representation Learning (MRL)
// ============================================================================

Value nnMatryoshkaEmbeddingNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_NUMBER(args[0]) || !IS_NUMBER(args[1])) {
        runtimeError("nn.MatryoshkaEmbedding(num_embeddings, max_dim) requires 2 arguments.");
        return NONE_VAL;
    }
    int64_t num_embeddings = (int64_t)AS_NUMBER(args[0]);
    int64_t max_dim = (int64_t)AS_NUMBER(args[1]);

    int64_t shape[] = {num_embeddings, max_dim};
    ObjTensor* weight = tensorRandn(2, shape);
    push(OBJ_VAL(weight));
    double scale = 1.0 / sqrt((double)max_dim);
    for (int64_t i = 0; i < weight->totalElements; i++) weight->data[i] *= scale;
    weight->requiresGrad = true;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "type", OBJ_VAL(keyStr("MatryoshkaEmbedding")));
    dictSet(d, OBJ_VAL(keyStr("num_embeddings")), INT_VAL(num_embeddings));
    dictSet(d, OBJ_VAL(keyStr("max_dim")), INT_VAL(max_dim));
    dictSet(d, OBJ_VAL(keyStr("weight")), OBJ_VAL(weight));

    ObjList* p = newList();
    push(OBJ_VAL(p));
    listAppend(p, OBJ_VAL(weight));
    dictSet(d, OBJ_VAL(keyStr("parameters")), OBJ_VAL(p));
    pop(); // p
    pop(); // d
    pop(); // weight
    return OBJ_VAL(d);
}

Value torchMrlSliceNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_TENSOR(args[0]) || !IS_NUMBER(args[1])) {
        runtimeError("torch.mrl_slice(tensor, target_dim) requires tensor and target dimension.");
        return NONE_VAL;
    }
    ObjTensor* t = AS_TENSOR(args[0]);
    int64_t target_dim = (int64_t)AS_NUMBER(args[1]);
    if (t->ndim < 1) return OBJ_VAL(t);

    int64_t last_dim = t->shape[t->ndim - 1];
    if (target_dim > last_dim) target_dim = last_dim;

    int64_t new_shape[8];
    for (int i = 0; i < t->ndim; i++) new_shape[i] = t->shape[i];
    new_shape[t->ndim - 1] = target_dim;

    ObjTensor* out = newTensor(t->ndim, new_shape);
    int64_t num_vectors = t->totalElements / last_dim;

    for (int64_t v = 0; v < num_vectors; v++) {
        const double* src = &t->data[v * last_dim];
        double* dst = &out->data[v * target_dim];
        double norm_sq = 0.0;
        for (int64_t j = 0; j < target_dim; j++) {
            dst[j] = src[j];
            norm_sq += src[j] * src[j];
        }
        double norm = sqrt(norm_sq);
        if (norm > 1e-12) {
            double inv = 1.0 / norm;
            for (int64_t j = 0; j < target_dim; j++) dst[j] *= inv;
        }
    }
    return OBJ_VAL(out);
}

// ============================================================================
// 6. ADINDA: Test-Time Training (TTT-Linear & TTT-Sequence)
// ============================================================================

Value nnTTTLinearNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_NUMBER(args[0])) {
        runtimeError("nn.TTTLinear(dim, [inner_lr=0.01]) requires dim.");
        return NONE_VAL;
    }
    int64_t dim = (int64_t)AS_NUMBER(args[0]);
    double inner_lr = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 0.01;

    int64_t shape[] = {dim, dim};
    ObjTensor* w_q = tensorRandn(2, shape);
    push(OBJ_VAL(w_q));
    ObjTensor* w_k = tensorRandn(2, shape);
    push(OBJ_VAL(w_k));
    ObjTensor* w_v = tensorRandn(2, shape);
    push(OBJ_VAL(w_v));
    ObjTensor* w_base = tensorZeros(2, shape);
    push(OBJ_VAL(w_base));

    double scale = 1.0 / sqrt((double)dim);
    for (int64_t i = 0; i < w_q->totalElements; i++) w_q->data[i] *= scale;
    for (int64_t i = 0; i < w_k->totalElements; i++) w_k->data[i] *= scale;
    for (int64_t i = 0; i < w_v->totalElements; i++) w_v->data[i] *= scale;

    w_q->requiresGrad = true;
    w_k->requiresGrad = true;
    w_v->requiresGrad = true;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "type", OBJ_VAL(keyStr("TTTLinear")));
    dictSet(d, OBJ_VAL(keyStr("dim")), INT_VAL(dim));
    dictSet(d, OBJ_VAL(keyStr("inner_lr")), NUMBER_VAL(inner_lr));
    dictSet(d, OBJ_VAL(keyStr("w_q")), OBJ_VAL(w_q));
    dictSet(d, OBJ_VAL(keyStr("w_k")), OBJ_VAL(w_k));
    dictSet(d, OBJ_VAL(keyStr("w_v")), OBJ_VAL(w_v));
    dictSet(d, OBJ_VAL(keyStr("w_base")), OBJ_VAL(w_base));

    ObjList* p = newList();
    push(OBJ_VAL(p));
    listAppend(p, OBJ_VAL(w_q));
    listAppend(p, OBJ_VAL(w_k));
    listAppend(p, OBJ_VAL(w_v));
    dictSet(d, OBJ_VAL(keyStr("parameters")), OBJ_VAL(p));
    pop(); // p
    pop(); // d
    pop(); // w_base
    pop(); // w_v
    pop(); // w_k
    pop(); // w_q
    return OBJ_VAL(d);
}

Value nnTTTSequenceNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_NUMBER(args[0])) {
        runtimeError("nn.TTTSequence(dim, [num_heads=4], [inner_lr=0.01]) requires dim.");
        return NONE_VAL;
    }
    int64_t dim = (int64_t)AS_NUMBER(args[0]);
    (void)dim;
    int64_t num_heads = (argCount >= 2 && IS_NUMBER(args[1])) ? (int64_t)AS_NUMBER(args[1]) : 4;
    double inner_lr = (argCount >= 3 && IS_NUMBER(args[2])) ? AS_NUMBER(args[2]) : 0.01;

    Value tttLin = nnTTTLinearNative(2, (Value[]){args[0], NUMBER_VAL(inner_lr)});
    if (!IS_DICT(tttLin)) return NONE_VAL;

    ObjDict* d = AS_DICT(tttLin);
    dictSetByCString(d, "type", OBJ_VAL(keyStr("TTTSequence")));
    dictSet(d, OBJ_VAL(keyStr("num_heads")), INT_VAL(num_heads));
    return OBJ_VAL(d);
}

// ============================================================================
// 7. ADINDA: JEPA VICReg Loss (Variance-Invariance-Covariance)
// ============================================================================

Value nnVICRegLossNative(int argCount, Value* args) {
    double sim = (argCount >= 1 && IS_NUMBER(args[0])) ? AS_NUMBER(args[0]) : 25.0;
    double var = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 25.0;
    double cov = (argCount >= 3 && IS_NUMBER(args[2])) ? AS_NUMBER(args[2]) : 1.0;
    double gamma = (argCount >= 4 && IS_NUMBER(args[3])) ? AS_NUMBER(args[3]) : 1.0;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "type", OBJ_VAL(keyStr("VICRegLoss")));
    dictSet(d, OBJ_VAL(keyStr("sim_weight")), NUMBER_VAL(sim));
    dictSet(d, OBJ_VAL(keyStr("var_weight")), NUMBER_VAL(var));
    dictSet(d, OBJ_VAL(keyStr("cov_weight")), NUMBER_VAL(cov));
    dictSet(d, OBJ_VAL(keyStr("gamma")), NUMBER_VAL(gamma));
    dictSetByCString(d, "parameters", OBJ_VAL(newList()));
    return pop();
}

// ============================================================================
// 8. ADINDA & RINA: Group Relative Policy Optimization (GRPO) Loss
// ============================================================================

Value nnGRPOLossNative(int argCount, Value* args) {
    double clip_eps = (argCount >= 1 && IS_NUMBER(args[0])) ? AS_NUMBER(args[0]) : 0.2;
    double kl_coeff = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 0.04;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "type", OBJ_VAL(keyStr("GRPOLoss")));
    dictSet(d, OBJ_VAL(keyStr("clip_eps")), NUMBER_VAL(clip_eps));
    dictSet(d, OBJ_VAL(keyStr("kl_coeff")), NUMBER_VAL(kl_coeff));
    dictSetByCString(d, "parameters", OBJ_VAL(newList()));
    return pop();
}

// ============================================================================
// 9. ADINDA: Latent Anomaly & Regime Detector
// ============================================================================

Value nnLatentAnomalyDetectorNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_NUMBER(args[0])) {
        runtimeError("nn.LatentAnomalyDetector(dim, [window=100], [z_thresh=3.0]) requires dim.");
        return NONE_VAL;
    }
    int64_t dim = (int64_t)AS_NUMBER(args[0]);
    int64_t window = (argCount >= 2 && IS_NUMBER(args[1])) ? (int64_t)AS_NUMBER(args[1]) : 100;
    double z_thresh = (argCount >= 3 && IS_NUMBER(args[2])) ? AS_NUMBER(args[2]) : 3.0;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "type", OBJ_VAL(keyStr("LatentAnomalyDetector")));
    dictSet(d, OBJ_VAL(keyStr("dim")), INT_VAL(dim));
    dictSet(d, OBJ_VAL(keyStr("window")), INT_VAL(window));
    dictSet(d, OBJ_VAL(keyStr("z_thresh")), NUMBER_VAL(z_thresh));
    dictSet(d, OBJ_VAL(keyStr("mean")), NUMBER_VAL(0.0));
    dictSet(d, OBJ_VAL(keyStr("var")), NUMBER_VAL(1.0));
    dictSet(d, OBJ_VAL(keyStr("count")), INT_VAL(0));
    dictSetByCString(d, "parameters", OBJ_VAL(newList()));
    return pop();
}

// ============================================================================
// 10. ADINDA: Latent World Model (Action-Conditioned Dynamics)
// ============================================================================

Value nnLatentWorldModelNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_NUMBER(args[0]) || !IS_NUMBER(args[1])) {
        runtimeError("nn.LatentWorldModel(state_dim, action_dim, [hidden_dim]) requires state and action dimensions.");
        return NONE_VAL;
    }
    int64_t state_dim = (int64_t)AS_NUMBER(args[0]);
    int64_t action_dim = (int64_t)AS_NUMBER(args[1]);
    int64_t hidden_dim = (argCount >= 3 && IS_NUMBER(args[2])) ? (int64_t)AS_NUMBER(args[2]) : state_dim * 2;

    int64_t shape1[] = {state_dim + action_dim, hidden_dim};
    int64_t shape2[] = {hidden_dim, state_dim};

    ObjTensor* w1 = tensorRandn(2, shape1);
    push(OBJ_VAL(w1));
    ObjTensor* w2 = tensorRandn(2, shape2);
    push(OBJ_VAL(w2));
    double scale1 = 1.0 / sqrt((double)(state_dim + action_dim));
    double scale2 = 1.0 / sqrt((double)hidden_dim);
    for (int64_t i = 0; i < w1->totalElements; i++) w1->data[i] *= scale1;
    for (int64_t i = 0; i < w2->totalElements; i++) w2->data[i] *= scale2;
    w1->requiresGrad = true;
    w2->requiresGrad = true;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "type", OBJ_VAL(keyStr("LatentWorldModel")));
    dictSet(d, OBJ_VAL(keyStr("state_dim")), INT_VAL(state_dim));
    dictSet(d, OBJ_VAL(keyStr("action_dim")), INT_VAL(action_dim));
    dictSet(d, OBJ_VAL(keyStr("w1")), OBJ_VAL(w1));
    dictSet(d, OBJ_VAL(keyStr("w2")), OBJ_VAL(w2));

    ObjList* p = newList();
    push(OBJ_VAL(p));
    listAppend(p, OBJ_VAL(w1));
    listAppend(p, OBJ_VAL(w2));
    dictSet(d, OBJ_VAL(keyStr("parameters")), OBJ_VAL(p));
    pop(); // p
    pop(); // d
    pop(); // w2
    pop(); // w1
    return OBJ_VAL(d);
}

// ============================================================================
// 11. Dynamic Forward Evaluation Dispatch
// ============================================================================

bool nnForwardAdvancedArch(const char* typeName, ObjDict* dict, int argCount, Value* args, Value* outResult) {
    if (typeName == NULL || dict == NULL || argCount < 1) return false;

    // 1. MLA: Multi-Head Latent Attention
    if (strcmp(typeName, "MLA") == 0) {
        if (!IS_TENSOR(args[0])) return false;
        ObjTensor* x = AS_TENSOR(args[0]);
        Value wqV, wdkvV, wukV, wuvV, woV;
        if (dictGetByCString(dict, "w_q", &wqV) && IS_TENSOR(wqV) &&
            dictGetByCString(dict, "w_dkv", &wdkvV) && IS_TENSOR(wdkvV) &&
            dictGetByCString(dict, "w_uk", &wukV) && IS_TENSOR(wukV) &&
            dictGetByCString(dict, "w_uv", &wuvV) && IS_TENSOR(wuvV) &&
            dictGetByCString(dict, "w_o", &woV) && IS_TENSOR(woV)) {
            
            ObjTensor* q = autogradMatMul(x, AS_TENSOR(wqV));
            push(OBJ_VAL(q));
            ObjTensor* c_kv = autogradMatMul(x, AS_TENSOR(wdkvV)); // low-rank compression
            push(OBJ_VAL(c_kv));
            ObjTensor* k = autogradMatMul(c_kv, AS_TENSOR(wukV));
            push(OBJ_VAL(k));
            ObjTensor* v = autogradMatMul(c_kv, AS_TENSOR(wuvV));
            push(OBJ_VAL(v));

            ObjTensor* kt = tensorTranspose(k);
            push(OBJ_VAL(kt));
            ObjTensor* scores = autogradMatMul(q, kt);
            push(OBJ_VAL(scores));
            double scale = 1.0 / sqrt((double)(q->shape[q->ndim - 1] > 0 ? q->shape[q->ndim - 1] : 1));
            ObjTensor* scaledScores = autogradScalarMul(scores, scale);
            push(OBJ_VAL(scaledScores));

            Value causalVal;
            bool isCausal = dictGetByCString(dict, "causal", &causalVal) ? (IS_BOOL(causalVal) ? AS_BOOL(causalVal) : true) : true;
            if (isCausal && scaledScores->ndim == 2 && scaledScores->shape[0] == scaledScores->shape[1] && scaledScores->shape[0] > 1) {
                int64_t seqLen = scaledScores->shape[0];
                for (int64_t r = 0; r < seqLen; r++) {
                    for (int64_t c = r + 1; c < seqLen; c++) {
                        scaledScores->data[r * seqLen + c] = -1e9;
                    }
                }
            }

            ObjTensor* attnWeights = autogradSoftmax(scaledScores, -1);
            push(OBJ_VAL(attnWeights));
            ObjTensor* context = autogradMatMul(attnWeights, v);
            push(OBJ_VAL(context));
            ObjTensor* out = autogradMatMul(context, AS_TENSOR(woV));
            pop(); // context
            pop(); // attnWeights
            pop(); // scaledScores
            pop(); // scores
            pop(); // kt
            pop(); // v
            pop(); // k
            pop(); // c_kv
            pop(); // q
            *outResult = OBJ_VAL(out);
            return true;
        }
    }

    // 2. MoE: Mixture of Experts
    if (strcmp(typeName, "MoE") == 0) {
        if (!IS_TENSOR(args[0])) return false;
        ObjTensor* x = AS_TENSOR(args[0]);
        Value gwV, expV, tkV;
        if (dictGetByCString(dict, "gate_w", &gwV) && IS_TENSOR(gwV) &&
            dictGetByCString(dict, "experts", &expV) && IS_LIST(expV)) {
            ObjTensor* gw = AS_TENSOR(gwV);
            ObjList* experts = AS_LIST(expV);
            int64_t num_experts = experts->items.count;
            int64_t top_k = (dictGetByCString(dict, "top_k", &tkV) && IS_INT(tkV)) ? AS_INT(tkV) : 2;
            if (argCount >= 2 && IS_INT(args[1])) {
                top_k = AS_INT(args[1]);
            } else if (argCount >= 2 && IS_NUMBER(args[1])) {
                top_k = (int64_t)AS_NUMBER(args[1]);
            }
            if (top_k > num_experts) top_k = num_experts;
            if (top_k < 1) top_k = 1;

            // Gate logits: [B, num_experts]
            ObjTensor* logits = autogradMatMul(x, gw);
            push(OBJ_VAL(logits));
            ObjTensor* gate_weights = autogradSoftmax(logits, -1);
            push(OBJ_VAL(gate_weights));

            // Accumulate Top-K weighted expert outputs
            ObjTensor* first_exp_out = autogradMatMul(x, AS_TENSOR(experts->items.values[0]));
            push(OBJ_VAL(first_exp_out));
            ObjTensor* out = newTensor(first_exp_out->ndim, first_exp_out->shape);
            push(OBJ_VAL(out));

            int64_t M = x->shape[0];
            int64_t N = first_exp_out->shape[1];

            for (int64_t e = 0; e < top_k && e < num_experts; e++) {
                ObjTensor* exp_out = autogradMatMul(x, AS_TENSOR(experts->items.values[e]));
                push(OBJ_VAL(exp_out));
                for (int64_t r = 0; r < M; r++) {
                    double w = gate_weights->data[r * num_experts + e];
                    for (int64_t c = 0; c < N; c++) {
                        out->data[r * N + c] += w * exp_out->data[r * N + c];
                    }
                }
                pop(); // exp_out
            }
            pop(); // out
            pop(); // first_exp_out
            pop(); // gate_weights
            pop(); // logits
            *outResult = OBJ_VAL(out);
            return true;
        }
    }

    // 3. RoPE: Rotary Position Embedding
    if (strcmp(typeName, "RoPE") == 0) {
        if (!IS_TENSOR(args[0])) return false;
        Value baseV;
        double base = (dictGetByCString(dict, "base", &baseV) && IS_NUMBER(baseV)) ? AS_NUMBER(baseV) : 10000.0;
        Value ropeArgs[] = {args[0], INT_VAL(0), NUMBER_VAL(base)};
        *outResult = torchApplyRotaryEmbNative(3, ropeArgs);
        return true;
    }

    // 4. KDA: K3 Delta Attention
    if (strcmp(typeName, "KDA") == 0) {
        if (!IS_TENSOR(args[0])) return false;
        ObjTensor* x = AS_TENSOR(args[0]);
        Value qV, kV, vV, bV;
        if (dictGetByCString(dict, "w_q", &qV) && IS_TENSOR(qV) &&
            dictGetByCString(dict, "w_k", &kV) && IS_TENSOR(kV) &&
            dictGetByCString(dict, "w_v", &vV) && IS_TENSOR(vV) &&
            dictGetByCString(dict, "w_beta", &bV) && IS_TENSOR(bV)) {
            
            ObjTensor* q = autogradMatMul(x, AS_TENSOR(qV));
            push(OBJ_VAL(q));
            ObjTensor* k = autogradMatMul(x, AS_TENSOR(kV));
            push(OBJ_VAL(k));
            ObjTensor* v = autogradMatMul(x, AS_TENSOR(vV));
            push(OBJ_VAL(v));
            ObjTensor* b_mat = autogradMatMul(x, AS_TENSOR(bV));
            push(OBJ_VAL(b_mat));
            ObjTensor* beta = autogradSigmoid(b_mat);
            push(OBJ_VAL(beta));

            // Recurrent Delta rule: out = q * (beta * (v - k))
            ObjTensor* diff = autogradSub(v, k);
            push(OBJ_VAL(diff));
            ObjTensor* gated = autogradMul(diff, beta);
            push(OBJ_VAL(gated));
            ObjTensor* out = autogradMul(q, gated);
            pop(); // gated
            pop(); // diff
            pop(); // beta
            pop(); // b_mat
            pop(); // v
            pop(); // k
            pop(); // q
            *outResult = OBJ_VAL(out);
            return true;
        }
    }

    // 5. MatryoshkaEmbedding
    if (strcmp(typeName, "MatryoshkaEmbedding") == 0) {
        if (!IS_TENSOR(args[0])) return false;
        ObjTensor* idxTensor = AS_TENSOR(args[0]);
        Value wtV;
        if (dictGetByCString(dict, "weight", &wtV) && IS_TENSOR(wtV)) {
            ObjTensor* W = AS_TENSOR(wtV);
            int64_t V = W->shape[0];
            int64_t D = W->shape[1];
            int64_t N = idxTensor->totalElements;

            int64_t outShape[] = {N, D};
            ObjTensor* out = newTensor(2, outShape);
            for (int64_t i = 0; i < N; i++) {
                int64_t idx = (int64_t)idxTensor->data[i];
                if (idx >= 0 && idx < V) {
                    memcpy(out->data + (i * D), W->data + (idx * D), sizeof(double) * (size_t)D);
                }
            }
            if (W->requiresGrad) {
                out->requiresGrad = true;
                out->op = AUTOGRAD_EMBEDDING;
                out->prev1 = W;
                out->prev2 = idxTensor;
                out->intParam1 = (int)D;
            }
            *outResult = OBJ_VAL(out);
            return true;
        }
    }

    // 6. TTTLinear & TTTSequence (Test-Time Training)
    if (strcmp(typeName, "TTTLinear") == 0 || strcmp(typeName, "TTTSequence") == 0) {
        if (!IS_TENSOR(args[0])) return false;
        ObjTensor* x = AS_TENSOR(args[0]);
        Value qV, kV, vV, lrV;
        if (dictGetByCString(dict, "w_q", &qV) && IS_TENSOR(qV) &&
            dictGetByCString(dict, "w_k", &kV) && IS_TENSOR(kV) &&
            dictGetByCString(dict, "w_v", &vV) && IS_TENSOR(vV)) {
            
            double lr = (dictGetByCString(dict, "inner_lr", &lrV) && IS_NUMBER(lrV)) ? AS_NUMBER(lrV) : 0.01;
            ObjTensor* q = autogradMatMul(x, AS_TENSOR(qV));
            push(OBJ_VAL(q));
            ObjTensor* k = autogradMatMul(x, AS_TENSOR(kV));
            push(OBJ_VAL(k));
            ObjTensor* v = autogradMatMul(x, AS_TENSOR(vV));
            push(OBJ_VAL(v));

            // Inner online LMS fast-weights adaptation step
            ObjTensor* error = autogradSub(v, k);
            push(OBJ_VAL(error));
            ObjTensor* sc = autogradScalarMul(error, lr);
            push(OBJ_VAL(sc));
            ObjTensor* adapted = autogradAdd(q, sc);
            push(OBJ_VAL(adapted));
            ObjTensor* out = autogradAdd(x, adapted); // residual
            pop(); // adapted
            pop(); // sc
            pop(); // error
            pop(); // v
            pop(); // k
            pop(); // q
            *outResult = OBJ_VAL(out);
            return true;
        }
    }

    // 7. VICRegLoss: Variance-Invariance-Covariance
    if (strcmp(typeName, "VICRegLoss") == 0) {
        if (argCount < 2 || !IS_TENSOR(args[0]) || !IS_TENSOR(args[1])) return false;
        ObjTensor* z1 = AS_TENSOR(args[0]);
        ObjTensor* z2 = AS_TENSOR(args[1]);

        Value simW, varW, covW;
        double w_sim = (dictGetByCString(dict, "sim_weight", &simW) && IS_NUMBER(simW)) ? AS_NUMBER(simW) : 25.0;
        double w_var = (dictGetByCString(dict, "var_weight", &varW) && IS_NUMBER(varW)) ? AS_NUMBER(varW) : 25.0;
        double w_cov = (dictGetByCString(dict, "cov_weight", &covW) && IS_NUMBER(covW)) ? AS_NUMBER(covW) : 1.0;

        // Invariance: MSE between z1 and z2
        ObjTensor* inv_loss = autogradMSELoss(z1, z2);
        double loss_val = inv_loss->data[0] * w_sim;

        // Variance penalty: max(0, 1 - std(z))
        if (z1->ndim == 2 && z1->shape[0] > 1) {
            int64_t N = z1->shape[0];
            int64_t D = z1->shape[1];
            double var_penalty = 0.0;
            for (int64_t j = 0; j < D; j++) {
                double mean = 0.0;
                for (int64_t i = 0; i < N; i++) mean += z1->data[i * D + j];
                mean /= (double)N;
                double var = 0.0;
                for (int64_t i = 0; i < N; i++) {
                    double diff = z1->data[i * D + j] - mean;
                    var += diff * diff;
                }
                double std = sqrt(var / (double)N + 1e-4);
                if (std < 1.0) var_penalty += (1.0 - std);
            }
            loss_val += (var_penalty / (double)D) * w_var;

            // Covariance penalty: off-diagonal elements of covariance matrix
            double cov_penalty = 0.0;
            int64_t maxCols = D < 8 ? D : 8;
            for (int64_t j = 0; j < maxCols; j++) {
                for (int64_t k = j + 1; k < maxCols; k++) {
                    double cov_jk = 0.0;
                    for (int64_t i = 0; i < N; i++) {
                        cov_jk += z1->data[i * D + j] * z1->data[i * D + k];
                    }
                    cov_jk /= (double)(N - 1);
                    cov_penalty += cov_jk * cov_jk;
                }
            }
            loss_val += cov_penalty * w_cov;
        }

        int64_t loss_shape[] = {1};
        ObjTensor* res = newTensor(1, loss_shape);
        res->data[0] = loss_val;
        *outResult = OBJ_VAL(res);
        return true;
    }

    // 8. GRPOLoss: Group Relative Policy Optimization
    if (strcmp(typeName, "GRPOLoss") == 0) {
        if (argCount < 2 || !IS_TENSOR(args[0]) || !IS_TENSOR(args[1])) return false;
        ObjTensor* logits = AS_TENSOR(args[0]);
        ObjTensor* rewards = AS_TENSOR(args[1]);

        int64_t G = rewards->totalElements;
        if (G <= 0) return false;

        // Compute group mean and std
        double r_mean = 0.0;
        for (int64_t i = 0; i < G; i++) r_mean += rewards->data[i];
        r_mean /= (double)G;

        double r_var = 0.0;
        for (int64_t i = 0; i < G; i++) {
            double d = rewards->data[i] - r_mean;
            r_var += d * d;
        }
        double r_std = sqrt(r_var / (double)G + 1e-6);

        // Normalized relative advantage
        double total_loss = 0.0;
        for (int64_t i = 0; i < G && i < logits->shape[0]; i++) {
            double adv = (rewards->data[i] - r_mean) / r_std;
            total_loss -= adv * logits->data[i];
        }
        total_loss /= (double)G;

        int64_t l_shape[] = {1};
        ObjTensor* loss_t = newTensor(1, l_shape);
        loss_t->data[0] = total_loss;
        *outResult = OBJ_VAL(loss_t);
        return true;
    }

    // 9. LatentAnomalyDetector
    if (strcmp(typeName, "LatentAnomalyDetector") == 0) {
        if (argCount < 2 || !IS_TENSOR(args[0]) || !IS_TENSOR(args[1])) return false;
        ObjTensor* pred = AS_TENSOR(args[0]);
        ObjTensor* actual = AS_TENSOR(args[1]);

        double err = 0.0;
        for (int64_t i = 0; i < pred->totalElements && i < actual->totalElements; i++) {
            double d = pred->data[i] - actual->data[i];
            err += d * d;
        }
        err = sqrt(err);

        Value mV, vV, cV, ztV;
        double mean = (dictGetByCString(dict, "mean", &mV) && IS_NUMBER(mV)) ? AS_NUMBER(mV) : 0.0;
        double var = (dictGetByCString(dict, "var", &vV) && IS_NUMBER(vV)) ? AS_NUMBER(vV) : 1.0;
        int64_t count = (dictGetByCString(dict, "count", &cV) && IS_INT(cV)) ? AS_INT(cV) : 0;
        double z_thresh = (dictGetByCString(dict, "z_thresh", &ztV) && IS_NUMBER(ztV)) ? AS_NUMBER(ztV) : 3.0;

        // Welford's online update
        count++;
        double delta = err - mean;
        mean += delta / (double)count;
        double delta2 = err - mean;
        var += (delta * delta2 - var) / (double)count;
        if (var < 1e-6) var = 1e-6;

        dictSet(dict, OBJ_VAL(keyStr("mean")), NUMBER_VAL(mean));
        dictSet(dict, OBJ_VAL(keyStr("var")), NUMBER_VAL(var));
        dictSet(dict, OBJ_VAL(keyStr("count")), INT_VAL(count));

        double z_score = (err - mean) / sqrt(var);
        bool is_anomaly = (z_score > z_thresh);

        ObjDict* res = newDict();
        push(OBJ_VAL(res));
        dictSet(res, OBJ_VAL(keyStr("is_anomaly")), BOOL_VAL(is_anomaly));
        dictSet(res, OBJ_VAL(keyStr("z_score")), NUMBER_VAL(z_score));
        dictSet(res, OBJ_VAL(keyStr("residual")), NUMBER_VAL(err));
        *outResult = pop();
        return true;
    }

    // 10. LatentWorldModel
    if (strcmp(typeName, "LatentWorldModel") == 0) {
        if (argCount < 2 || !IS_TENSOR(args[0]) || !IS_TENSOR(args[1])) return false;
        ObjTensor* s = AS_TENSOR(args[0]);
        ObjTensor* a = AS_TENSOR(args[1]);

        Value w1V, w2V;
        if (dictGetByCString(dict, "w1", &w1V) && IS_TENSOR(w1V) &&
            dictGetByCString(dict, "w2", &w2V) && IS_TENSOR(w2V)) {
            
            int64_t s_dim = s->shape[s->ndim - 1];
            int64_t a_dim = a->shape[a->ndim - 1];
            int64_t batch = (s->ndim == 2) ? s->shape[0] : 1;
            int64_t total_dim = s_dim + a_dim;
            ObjTensor* concat_sa;
            if (s->ndim == 2 && a->ndim == 2) {
                int64_t cshape[] = {batch, total_dim};
                concat_sa = newTensor(2, cshape);
                for (int64_t r = 0; r < batch; r++) {
                    memcpy(concat_sa->data + r * total_dim, s->data + r * s_dim, (size_t)s_dim * sizeof(double));
                    memcpy(concat_sa->data + r * total_dim + s_dim, a->data + r * a_dim, (size_t)a_dim * sizeof(double));
                }
            } else {
                int64_t cshape[] = {total_dim};
                concat_sa = newTensor(1, cshape);
                memcpy(concat_sa->data, s->data, (size_t)s_dim * sizeof(double));
                memcpy(concat_sa->data + s_dim, a->data, (size_t)a_dim * sizeof(double));
            }
            push(OBJ_VAL(concat_sa)); /* T32: root across autograd allocations */
            ObjTensor* h = autogradReLU(autogradMatMul(concat_sa, AS_TENSOR(w1V)));
            push(OBJ_VAL(h)); /* T32 */
            ObjTensor* delta_s = autogradMatMul(h, AS_TENSOR(w2V));
            push(OBJ_VAL(delta_s)); /* T32 */
            ObjTensor* next_s = autogradAdd(s, delta_s); // residual transition s_t+1 = s_t + delta
            pop(); pop(); pop(); /* T32: delta_s, h, concat_sa */
            *outResult = OBJ_VAL(next_s);
            return true;
        }
    }

    return false;
}
