#include "rudy/ai/ai_deepseek_arch.h"
#include "rudy/ai/autograd.h"
#include "rudy/ai/torch_ops.h"
#include "rudy/runtime/vm.h"
#include "rudy/core/memory.h"
#include "rudy/stdlib/builtin.h"
#include <math.h>
#include <string.h>

static inline ObjString* keyStr(const char* s) {
    return copyString(s, (int)strlen(s));
}

// Fast FNV-1a hash for static knowledge strings
static uint64_t fnv1a_hash(const char* s, int len) {
    uint64_t h = 14695981039346656037ULL;
    for (int i = 0; i < len; i++) {
        h ^= (uint8_t)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

// ============================================================================
// 1. nn.CSA2 Constructor (Compressed Sparse Attention 2)
// ============================================================================

Value nnCSA2Native(int argCount, Value* args) {
    if (argCount < 4 || !IS_NUMBER(args[0]) || !IS_NUMBER(args[1]) ||
        !IS_NUMBER(args[2]) || !IS_NUMBER(args[3])) {
        runtimeError("nn.CSA2(dim, num_q, num_kv, head_dim, [mode='full'], [anchor_id=0]) requires at least 4 numeric dimensions.");
        return NONE_VAL;
    }

    int64_t dim = (int64_t)AS_NUMBER(args[0]);
    int64_t num_q = (int64_t)AS_NUMBER(args[1]);
    int64_t num_kv = (int64_t)AS_NUMBER(args[2]);
    int64_t head_dim = (int64_t)AS_NUMBER(args[3]);
    const char* mode = (argCount >= 5 && IS_STRING(args[4])) ? AS_CSTRING(args[4]) : "full";
    int64_t anchor_id = (argCount >= 6 && IS_NUMBER(args[5])) ? (int64_t)AS_NUMBER(args[5]) : 0;

    double scale = 1.0 / sqrt((double)dim);

    // Q Projection: [dim, num_q * head_dim]
    int64_t q_shape[] = {dim, num_q * head_dim};
    ObjTensor* q_w = tensorRandn(2, q_shape);
    push(OBJ_VAL(q_w));
    for (int64_t i = 0; i < q_w->totalElements; i++) q_w->data[i] *= scale;
    q_w->requiresGrad = true;

    // O Projection: [num_q * head_dim, dim]
    int64_t o_shape[] = {num_q * head_dim, dim};
    ObjTensor* o_w = tensorRandn(2, o_shape);
    push(OBJ_VAL(o_w));
    for (int64_t i = 0; i < o_w->totalElements; i++) o_w->data[i] *= scale;
    o_w->requiresGrad = true;

    ObjList* p = newList();
    push(OBJ_VAL(p));
    listAppend(p, OBJ_VAL(q_w));
    listAppend(p, OBJ_VAL(o_w));

    ObjTensor* k_w = NULL;
    ObjTensor* v_w = NULL;
    ObjTensor* adapter_w = NULL;

    if (strcmp(mode, "full") == 0) {
        int64_t kv_shape[] = {dim, num_kv * head_dim};
        k_w = tensorRandn(2, kv_shape);
        push(OBJ_VAL(k_w));
        for (int64_t i = 0; i < k_w->totalElements; i++) k_w->data[i] *= scale;
        k_w->requiresGrad = true;
        listAppend(p, OBJ_VAL(k_w));

        v_w = tensorRandn(2, kv_shape);
        push(OBJ_VAL(v_w));
        for (int64_t i = 0; i < v_w->totalElements; i++) v_w->data[i] *= scale;
        v_w->requiresGrad = true;
        listAppend(p, OBJ_VAL(v_w));
    } else if (strcmp(mode, "reuse") == 0) {
        int64_t ad_shape[] = {dim, dim};
        adapter_w = tensorRandn(2, ad_shape);
        push(OBJ_VAL(adapter_w));
        for (int64_t i = 0; i < adapter_w->totalElements; i++) adapter_w->data[i] *= (scale * 0.1);
        adapter_w->requiresGrad = true;
        listAppend(p, OBJ_VAL(adapter_w));
    }

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(keyStr("type")), OBJ_VAL(keyStr("CSA2")));
    dictSet(d, OBJ_VAL(keyStr("dim")), INT_VAL(dim));
    dictSet(d, OBJ_VAL(keyStr("num_q")), INT_VAL(num_q));
    dictSet(d, OBJ_VAL(keyStr("num_kv")), INT_VAL(num_kv));
    dictSet(d, OBJ_VAL(keyStr("head_dim")), INT_VAL(head_dim));
    dictSet(d, OBJ_VAL(keyStr("mode")), OBJ_VAL(copyString(mode, (int)strlen(mode))));
    dictSet(d, OBJ_VAL(keyStr("anchor_id")), INT_VAL(anchor_id));
    dictSet(d, OBJ_VAL(keyStr("q_w")), OBJ_VAL(q_w));
    dictSet(d, OBJ_VAL(keyStr("o_w")), OBJ_VAL(o_w));
    if (k_w) dictSet(d, OBJ_VAL(keyStr("k_w")), OBJ_VAL(k_w));
    if (v_w) dictSet(d, OBJ_VAL(keyStr("v_w")), OBJ_VAL(v_w));
    if (adapter_w) dictSet(d, OBJ_VAL(keyStr("adapter_w")), OBJ_VAL(adapter_w));
    dictSet(d, OBJ_VAL(keyStr("parameters")), OBJ_VAL(p));

    // Pop dictionary and temporary objects
    pop(); // d
    if (adapter_w) pop();
    if (v_w) pop();
    if (k_w) pop();
    pop(); // p
    pop(); // o_w
    pop(); // q_w
    return OBJ_VAL(d);
}

// ============================================================================
// 2. nn.Engram Constructor (Static Knowledge Codebook & Gated Injection)
// ============================================================================

Value nnEngramNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_NUMBER(args[0])) {
        runtimeError("nn.Engram(dim, [num_slots=512]) requires dim dimension.");
        return NONE_VAL;
    }

    int64_t dim = (int64_t)AS_NUMBER(args[0]);
    int64_t num_slots = (argCount >= 2 && IS_NUMBER(args[1])) ? (int64_t)AS_NUMBER(args[1]) : 512;
    if (num_slots < 16) num_slots = 16;

    double scale = 1.0 / sqrt((double)dim);

    // Slot embeddings table: [num_slots, dim]
    int64_t emb_shape[] = {num_slots, dim};
    ObjTensor* slot_emb = tensorRandn(2, emb_shape);
    push(OBJ_VAL(slot_emb));
    for (int64_t i = 0; i < slot_emb->totalElements; i++) slot_emb->data[i] *= scale;
    slot_emb->requiresGrad = true;

    // Gating projection: [dim, dim]
    int64_t gate_shape[] = {dim, dim};
    ObjTensor* gate_w = tensorRandn(2, gate_shape);
    push(OBJ_VAL(gate_w));
    for (int64_t i = 0; i < gate_w->totalElements; i++) gate_w->data[i] *= scale;
    gate_w->requiresGrad = true;

    ObjList* p = newList();
    push(OBJ_VAL(p));
    listAppend(p, OBJ_VAL(slot_emb));
    listAppend(p, OBJ_VAL(gate_w));

    ObjDict* codebook = newDict();
    push(OBJ_VAL(codebook));

    // Seed default knowledge anchors
    const char* default_seeds[] = {
        "kecerdasan buatan", "indonesia", "jakarta", "deepseek", "csa2",
        "engram", "qwen", "transformer", "rudylang", "nusantara"
    };
    for (int i = 0; i < 10; i++) {
        uint64_t h = fnv1a_hash(default_seeds[i], (int)strlen(default_seeds[i])) % (uint64_t)num_slots;
        dictSet(codebook, OBJ_VAL(copyString(default_seeds[i], (int)strlen(default_seeds[i]))), INT_VAL((int64_t)h));
    }

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(keyStr("type")), OBJ_VAL(keyStr("Engram")));
    dictSet(d, OBJ_VAL(keyStr("dim")), INT_VAL(dim));
    dictSet(d, OBJ_VAL(keyStr("num_slots")), INT_VAL(num_slots));
    dictSet(d, OBJ_VAL(keyStr("slot_embeddings")), OBJ_VAL(slot_emb));
    dictSet(d, OBJ_VAL(keyStr("gate_w")), OBJ_VAL(gate_w));
    dictSet(d, OBJ_VAL(keyStr("codebook")), OBJ_VAL(codebook));
    dictSet(d, OBJ_VAL(keyStr("parameters")), OBJ_VAL(p));

    pop(); // d
    pop(); // codebook
    pop(); // p
    pop(); // gate_w
    pop(); // slot_emb
    return OBJ_VAL(d);
}

// ============================================================================
// 3. torch.CSA2Cache Constructor (Cross-Layer Ring Buffer & Cache Manager)
// ============================================================================

Value torchCSA2CacheNative(int argCount, Value* args) {
    int64_t num_layers = (argCount >= 1 && IS_NUMBER(args[0])) ? (int64_t)AS_NUMBER(args[0]) : 8;
    int64_t max_seq_len = (argCount >= 2 && IS_NUMBER(args[1])) ? (int64_t)AS_NUMBER(args[1]) : 2048;
    int64_t num_heads = (argCount >= 3 && IS_NUMBER(args[2])) ? (int64_t)AS_NUMBER(args[2]) : 1;
    int64_t head_dim = (argCount >= 4 && IS_NUMBER(args[3])) ? (int64_t)AS_NUMBER(args[3]) : 64;

    ObjDict* anchors = newDict();
    push(OBJ_VAL(anchors));

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(keyStr("type")), OBJ_VAL(keyStr("CSA2Cache")));
    dictSet(d, OBJ_VAL(keyStr("num_layers")), INT_VAL(num_layers));
    dictSet(d, OBJ_VAL(keyStr("max_seq_len")), INT_VAL(max_seq_len));
    dictSet(d, OBJ_VAL(keyStr("num_heads")), INT_VAL(num_heads));
    dictSet(d, OBJ_VAL(keyStr("head_dim")), INT_VAL(head_dim));
    dictSet(d, OBJ_VAL(keyStr("cur_seq_len")), INT_VAL(0));
    dictSet(d, OBJ_VAL(keyStr("anchors")), OBJ_VAL(anchors));

    pop(); // d
    pop(); // anchors
    return OBJ_VAL(d);
}

// ============================================================================
// 4. Dynamic Forward Evaluation Dispatch
// ============================================================================

bool nnForwardDeepSeekArch(const char* typeName, ObjDict* dict, int argCount, Value* args, Value* outResult) {
    if (argCount < 1 || !IS_TENSOR(args[0])) return false;
    ObjTensor* x = AS_TENSOR(args[0]);

    // A. CSA2 Attention Forward Pass
    if (strcmp(typeName, "CSA2") == 0) {
        Value qwV, owV, modeV, aidV, dimV, nqV, nkvV, hdV;
        if (!dictGetByCString(dict, "q_w", &qwV) || !IS_TENSOR(qwV) ||
            !dictGetByCString(dict, "o_w", &owV) || !IS_TENSOR(owV) ||
            !dictGetByCString(dict, "dim", &dimV) || !IS_INT(dimV) ||
            !dictGetByCString(dict, "num_q", &nqV) || !IS_INT(nqV) ||
            !dictGetByCString(dict, "num_kv", &nkvV) || !IS_INT(nkvV) ||
            !dictGetByCString(dict, "head_dim", &hdV) || !IS_INT(hdV)) {
            return false;
        }

        ObjTensor* qw = AS_TENSOR(qwV);
        ObjTensor* ow = AS_TENSOR(owV);
        const char* mode = (dictGetByCString(dict, "mode", &modeV) && IS_STRING(modeV)) ? AS_CSTRING(modeV) : "full";
        int64_t aid = (dictGetByCString(dict, "anchor_id", &aidV) && IS_INT(aidV)) ? AS_INT(aidV) : 0;
        int64_t num_q = AS_INT(nqV);
        int64_t num_kv = AS_INT(nkvV);
        int64_t head_dim = AS_INT(hdV);

        // Q = x * q_w
        ObjTensor* q = autogradMatMul(x, qw);
        push(OBJ_VAL(q));

        ObjTensor* k = NULL;
        ObjTensor* v = NULL;

        ObjDict* kv_cache = (argCount >= 2 && IS_DICT(args[1])) ? AS_DICT(args[1]) : NULL;

        if (strcmp(mode, "full") == 0) {
            Value kwV, vwV;
            if (dictGetByCString(dict, "k_w", &kwV) && IS_TENSOR(kwV) &&
                dictGetByCString(dict, "v_w", &vwV) && IS_TENSOR(vwV)) {
                k = autogradMatMul(x, AS_TENSOR(kwV));
                push(OBJ_VAL(k));
                v = autogradMatMul(x, AS_TENSOR(vwV));
                push(OBJ_VAL(v));

                // If cache present, store anchor
                if (kv_cache) {
                    Value anchorsV;
                    if (dictGetByCString(kv_cache, "anchors", &anchorsV) && IS_DICT(anchorsV)) {
                        ObjDict* anchor_entry = newDict();
                        push(OBJ_VAL(anchor_entry));
                        dictSet(anchor_entry, OBJ_VAL(keyStr("k")), OBJ_VAL(k));
                        dictSet(anchor_entry, OBJ_VAL(keyStr("v")), OBJ_VAL(v));
                        dictSet(AS_DICT(anchorsV), INT_VAL(aid), OBJ_VAL(anchor_entry));
                        pop(); // anchor_entry
                    }
                }
            } else {
                k = q;
                v = q;
            }
        } else {
            // Reindex or Reuse: fetch anchor from cache
            if (kv_cache) {
                Value anchorsV, entryV;
                if (dictGetByCString(kv_cache, "anchors", &anchorsV) && IS_DICT(anchorsV) &&
                    dictGet(AS_DICT(anchorsV), INT_VAL(aid), &entryV) && IS_DICT(entryV)) {
                    Value kCached, vCached;
                    if (dictGetByCString(AS_DICT(entryV), "k", &kCached) && IS_TENSOR(kCached)) {
                        k = AS_TENSOR(kCached);
                    }
                    if (dictGetByCString(AS_DICT(entryV), "v", &vCached) && IS_TENSOR(vCached)) {
                        v = AS_TENSOR(vCached);
                    }
                }
            }
            if (!k) k = q;
            if (!v) v = q;
        }

        // 1. Split Q, K, V into 3D heads: [heads, seq_len, head_dim]
        Value qSplitArgs[3] = { OBJ_VAL(q), INT_VAL(num_q), INT_VAL(head_dim) };
        Value q3Val = torchSplitHeadsNative(3, qSplitArgs);
        push(q3Val);

        Value kSplitArgs[3] = { OBJ_VAL(k), INT_VAL(num_kv), INT_VAL(head_dim) };
        Value k3Val = torchSplitHeadsNative(3, kSplitArgs);
        push(k3Val);

        Value vSplitArgs[3] = { OBJ_VAL(v), INT_VAL(num_kv), INT_VAL(head_dim) };
        Value v3Val = torchSplitHeadsNative(3, vSplitArgs);
        push(v3Val);

        // 2. Scaled Dot-Product Attention with GQA support
        Value sdpaArgs[3] = { q3Val, k3Val, v3Val };
        Value ctx3Val = torchScaledDotProductAttentionNative(3, sdpaArgs);
        push(ctx3Val);

        // 3. Merge heads: [num_q, seq_len, head_dim] -> [seq_len, num_q * head_dim]
        Value ctxMergedVal = torchMergeHeadsNative(1, &ctx3Val);
        push(ctxMergedVal);
        ObjTensor* ctx = AS_TENSOR(ctxMergedVal);

        // 4. Output projection
        ObjTensor* out_proj = autogradMatMul(ctx, ow);
        push(OBJ_VAL(out_proj));

        // Residual: x + out_proj
        ObjTensor* out = newTensor(x->ndim, x->shape);
        push(OBJ_VAL(out));
        for (int64_t i = 0; i < out->totalElements; i++) {
            out->data[i] = x->data[i] + out_proj->data[i];
        }

        // Reuse mode adapter blending
        if (strcmp(mode, "reuse") == 0) {
            Value adV;
            if (dictGetByCString(dict, "adapter_w", &adV) && IS_TENSOR(adV)) {
                ObjTensor* ad_out = autogradMatMul(x, AS_TENSOR(adV));
                push(OBJ_VAL(ad_out));
                for (int64_t i = 0; i < out->totalElements; i++) {
                    out->data[i] += ad_out->data[i];
                }
                pop(); // ad_out
            }
        }

        pop(); // out
        pop(); // out_proj
        pop(); // ctxMergedVal
        pop(); // ctx3Val
        pop(); // v3Val
        pop(); // k3Val
        pop(); // q3Val
        if (strcmp(mode, "full") == 0 && k != q) {
            pop(); // v
            pop(); // k
        }
        pop(); // q

        *outResult = OBJ_VAL(out);
        return true;
    }

    // B. Engram Static Knowledge Memory Forward Pass
    if (strcmp(typeName, "Engram") == 0) {
        Value embV, gwV, nsV, dimV;
        if (!dictGetByCString(dict, "slot_embeddings", &embV) || !IS_TENSOR(embV) ||
            !dictGetByCString(dict, "gate_w", &gwV) || !IS_TENSOR(gwV) ||
            !dictGetByCString(dict, "num_slots", &nsV) || !IS_INT(nsV) ||
            !dictGetByCString(dict, "dim", &dimV) || !IS_INT(dimV)) {
            return false;
        }

        ObjTensor* slot_emb = AS_TENSOR(embV);
        ObjTensor* gate_w = AS_TENSOR(gwV);
        int64_t num_slots = AS_INT(nsV);
        int64_t dim = AS_INT(dimV);

        // Resolve slot index
        int64_t slot_idx = 0;
        if (argCount >= 2) {
            if (IS_STRING(args[1])) {
                const char* entity_str = AS_CSTRING(args[1]);
                slot_idx = (int64_t)(fnv1a_hash(entity_str, (int)strlen(entity_str)) % (uint64_t)num_slots);
            } else if (IS_INT(args[1])) {
                slot_idx = AS_INT(args[1]) % num_slots;
            } else if (IS_NUMBER(args[1])) {
                slot_idx = ((int64_t)AS_NUMBER(args[1])) % num_slots;
            }
        }
        if (slot_idx < 0) slot_idx = -slot_idx;

        // Gate = sigmoid(x * gate_w)
        ObjTensor* gate_logits = autogradMatMul(x, gate_w);
        push(OBJ_VAL(gate_logits));
        ObjTensor* gate = autogradSigmoid(gate_logits);
        push(OBJ_VAL(gate));

        // Output = x + gate * slot_emb[slot_idx]
        ObjTensor* out = newTensor(x->ndim, x->shape);
        push(OBJ_VAL(out));

        int64_t seq_len = x->shape[0];
        const double* slot_vec = slot_emb->data + (slot_idx * dim);

        for (int64_t s = 0; s < seq_len; s++) {
            for (int64_t d = 0; d < dim; d++) {
                int64_t idx = s * dim + d;
                out->data[idx] = x->data[idx] + (gate->data[idx] * slot_vec[d]);
            }
        }

        pop(); // out
        pop(); // gate
        pop(); // gate_logits
        *outResult = OBJ_VAL(out);
        return true;
    }

    return false;
}

// ============================================================================
// 5. Module Registration
// ============================================================================

void registerDeepSeekArchModule(ObjModule* torchMod, ObjModule* nnMod) {
    defineNativeInTable(&nnMod->globals, "CSA2", nnCSA2Native, -1);
    defineNativeInTable(&nnMod->globals, "Engram", nnEngramNative, -1);
    defineNativeInTable(&nnMod->globals, "CSA2Cache", torchCSA2CacheNative, -1);
    defineNativeInTable(&torchMod->globals, "CSA2Cache", torchCSA2CacheNative, -1);
}
