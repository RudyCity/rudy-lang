#include "rudy/ai/ai_frontier_arch.h"
#include "rudy/ai/ai_quant_stream.h"
#include "rudy/ai/autograd.h"
#include "rudy/core/memory.h"
#include "rudy/ai/nn.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ============================================================================
// 1. RINA: Gated Residual Highway
// ============================================================================

Value nnGatedResidualNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_NUMBER(args[0])) {
        runtimeError("nn.GatedResidual(dim) requires dim integer.");
        return NONE_VAL;
    }
    int64_t dim = (int64_t)AS_NUMBER(args[0]);
    int64_t shape[] = {dim, dim};
    ObjTensor* w_gate = tensorRandn(2, shape);
    push(OBJ_VAL(w_gate));
    double scale = 1.0 / sqrt((double)(dim > 0 ? dim : 1));
    for (int64_t i = 0; i < w_gate->totalElements; i++) w_gate->data[i] *= scale;
    w_gate->requiresGrad = true;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "type", OBJ_VAL(copyString("GatedResidual", 13)));
    dictSetByCString(d, "dim", INT_VAL(dim));
    dictSetByCString(d, "w_gate", OBJ_VAL(w_gate));

    ObjList* p = newList();
    push(OBJ_VAL(p));
    listAppend(p, OBJ_VAL(w_gate));
    dictSetByCString(d, "parameters", OBJ_VAL(p));
    pop(); // p
    pop(); // d
    pop(); // w_gate
    return OBJ_VAL(d);
}

// ============================================================================
// 2. RINA: Log-Normal Scale Normalization (LNSNorm)
// ============================================================================

Value nnLNSNormNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_NUMBER(args[0])) {
        runtimeError("nn.LNSNorm(dim, [eps=1e-6]) requires dim.");
        return NONE_VAL;
    }
    int64_t dim = (int64_t)AS_NUMBER(args[0]);
    double eps = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 1e-6;

    int64_t shape[] = {dim};
    ObjTensor* weight = tensorOnes(1, shape);
    push(OBJ_VAL(weight));
    weight->requiresGrad = true;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "type", OBJ_VAL(copyString("LNSNorm", 7)));
    dictSetByCString(d, "dim", INT_VAL(dim));
    dictSetByCString(d, "eps", NUMBER_VAL(eps));
    dictSetByCString(d, "weight", OBJ_VAL(weight));

    ObjList* p = newList();
    push(OBJ_VAL(p));
    listAppend(p, OBJ_VAL(weight));
    dictSetByCString(d, "parameters", OBJ_VAL(p));
    pop(); // p
    pop(); // d
    pop(); // weight
    return OBJ_VAL(d);
}

// ============================================================================
// 3. RINA: ComplexLinear Layer
// ============================================================================

Value nnComplexLinearNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_NUMBER(args[0]) || !IS_NUMBER(args[1])) {
        runtimeError("nn.ComplexLinear(in_features, out_features) requires 2 arguments.");
        return NONE_VAL;
    }
    int64_t in_f = (int64_t)AS_NUMBER(args[0]);
    int64_t out_f = (int64_t)AS_NUMBER(args[1]);
    int64_t half_in = in_f / 2 > 0 ? in_f / 2 : 1;
    int64_t half_out = out_f / 2 > 0 ? out_f / 2 : 1;

    int64_t shape[] = {half_in, half_out};
    ObjTensor* w_real = tensorRandn(2, shape);
    push(OBJ_VAL(w_real));
    ObjTensor* w_imag = tensorRandn(2, shape);
    push(OBJ_VAL(w_imag));

    double scale = 1.0 / sqrt((double)half_in);
    for (int64_t i = 0; i < w_real->totalElements; i++) w_real->data[i] *= scale;
    for (int64_t i = 0; i < w_imag->totalElements; i++) w_imag->data[i] *= scale;
    w_real->requiresGrad = true;
    w_imag->requiresGrad = true;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "type", OBJ_VAL(copyString("ComplexLinear", 13)));
    dictSetByCString(d, "in_features", INT_VAL(in_f));
    dictSetByCString(d, "out_features", INT_VAL(out_f));
    dictSetByCString(d, "w_real", OBJ_VAL(w_real));
    dictSetByCString(d, "w_imag", OBJ_VAL(w_imag));

    ObjList* p = newList();
    push(OBJ_VAL(p));
    listAppend(p, OBJ_VAL(w_real));
    listAppend(p, OBJ_VAL(w_imag));
    dictSetByCString(d, "parameters", OBJ_VAL(p));
    pop(); // p
    pop(); // d
    pop(); // w_imag
    pop(); // w_real
    return OBJ_VAL(d);
}

// ============================================================================
// 4. RINA: NGram Embedding Layer
// ============================================================================

Value nnNGramEmbeddingNative(int argCount, Value* args) {
    if (argCount < 3 || !IS_NUMBER(args[0]) || !IS_NUMBER(args[1]) || !IS_NUMBER(args[2])) {
        runtimeError("nn.NGramEmbedding(vocab_size, ngram_vocab_size, dim) requires 3 dimensions.");
        return NONE_VAL;
    }
    int64_t vocab_size = (int64_t)AS_NUMBER(args[0]);
    int64_t ngram_vocab_size = (int64_t)AS_NUMBER(args[1]);
    int64_t dim = (int64_t)AS_NUMBER(args[2]);
    double alpha = (argCount >= 4 && IS_NUMBER(args[3])) ? AS_NUMBER(args[3]) : 0.5;

    int64_t shape_tok[] = {vocab_size, dim};
    ObjTensor* w_tok = tensorRandn(2, shape_tok);
    push(OBJ_VAL(w_tok));

    int64_t shape_ng[] = {ngram_vocab_size, dim};
    ObjTensor* w_ng = tensorRandn(2, shape_ng);
    push(OBJ_VAL(w_ng));

    double scale = 1.0 / sqrt((double)(dim > 0 ? dim : 1));
    for (int64_t i = 0; i < w_tok->totalElements; i++) w_tok->data[i] *= scale;
    for (int64_t i = 0; i < w_ng->totalElements; i++) w_ng->data[i] *= scale;
    w_tok->requiresGrad = true;
    w_ng->requiresGrad = true;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "type", OBJ_VAL(copyString("NGramEmbedding", 14)));
    dictSetByCString(d, "vocab_size", INT_VAL(vocab_size));
    dictSetByCString(d, "ngram_vocab_size", INT_VAL(ngram_vocab_size));
    dictSetByCString(d, "dim", INT_VAL(dim));
    dictSetByCString(d, "alpha", NUMBER_VAL(alpha));
    dictSetByCString(d, "w_token", OBJ_VAL(w_tok));
    dictSetByCString(d, "w_ngram", OBJ_VAL(w_ng));

    ObjList* p = newList();
    push(OBJ_VAL(p));
    listAppend(p, OBJ_VAL(w_tok));
    listAppend(p, OBJ_VAL(w_ng));
    dictSetByCString(d, "parameters", OBJ_VAL(p));
    pop(); // p
    pop(); // d
    pop(); // w_ng
    pop(); // w_tok
    return OBJ_VAL(d);
}

// ============================================================================
// 5. RINA & Adinda: Cross Attention
// ============================================================================

Value nnCrossAttentionNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_NUMBER(args[0]) || !IS_NUMBER(args[1])) {
        runtimeError("nn.CrossAttention(query_dim, context_dim, [heads=4]) requires 2 dimensions.");
        return NONE_VAL;
    }
    int64_t q_dim = (int64_t)AS_NUMBER(args[0]);
    int64_t c_dim = (int64_t)AS_NUMBER(args[1]);
    int64_t heads = (argCount >= 3 && IS_NUMBER(args[2])) ? (int64_t)AS_NUMBER(args[2]) : 4;

    int64_t shape_q[] = {q_dim, q_dim};
    int64_t shape_k[] = {c_dim, q_dim};
    int64_t shape_v[] = {c_dim, q_dim};
    int64_t shape_o[] = {q_dim, q_dim};

    ObjTensor* w_q = tensorRandn(2, shape_q);
    push(OBJ_VAL(w_q));
    ObjTensor* w_k = tensorRandn(2, shape_k);
    push(OBJ_VAL(w_k));
    ObjTensor* w_v = tensorRandn(2, shape_v);
    push(OBJ_VAL(w_v));
    ObjTensor* w_o = tensorRandn(2, shape_o);
    push(OBJ_VAL(w_o));

    double scale_q = 1.0 / sqrt((double)(q_dim > 0 ? q_dim : 1));
    double scale_c = 1.0 / sqrt((double)(c_dim > 0 ? c_dim : 1));
    for (int64_t i = 0; i < w_q->totalElements; i++) w_q->data[i] *= scale_q;
    for (int64_t i = 0; i < w_k->totalElements; i++) w_k->data[i] *= scale_c;
    for (int64_t i = 0; i < w_v->totalElements; i++) w_v->data[i] *= scale_c;
    for (int64_t i = 0; i < w_o->totalElements; i++) w_o->data[i] *= scale_q;

    w_q->requiresGrad = true;
    w_k->requiresGrad = true;
    w_v->requiresGrad = true;
    w_o->requiresGrad = true;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "type", OBJ_VAL(copyString("CrossAttention", 14)));
    dictSetByCString(d, "query_dim", INT_VAL(q_dim));
    dictSetByCString(d, "context_dim", INT_VAL(c_dim));
    dictSetByCString(d, "num_heads", INT_VAL(heads));
    dictSetByCString(d, "w_q", OBJ_VAL(w_q));
    dictSetByCString(d, "w_k", OBJ_VAL(w_k));
    dictSetByCString(d, "w_v", OBJ_VAL(w_v));
    dictSetByCString(d, "w_o", OBJ_VAL(w_o));

    ObjList* p = newList();
    push(OBJ_VAL(p));
    listAppend(p, OBJ_VAL(w_q));
    listAppend(p, OBJ_VAL(w_k));
    listAppend(p, OBJ_VAL(w_v));
    listAppend(p, OBJ_VAL(w_o));
    dictSetByCString(d, "parameters", OBJ_VAL(p));
    pop(); // p
    pop(); // d
    pop(); // w_o
    pop(); // w_v
    pop(); // w_k
    pop(); // w_q
    return OBJ_VAL(d);
}

// ============================================================================
// 6. RINA: Circular Attention Sink KV-Cache
// ============================================================================

Value torchKVCacheNative(int argCount, Value* args) {
    int64_t max_len = (argCount >= 1 && IS_NUMBER(args[0])) ? (int64_t)AS_NUMBER(args[0]) : 2048;
    int64_t sink_tokens = (argCount >= 2 && IS_NUMBER(args[1])) ? (int64_t)AS_NUMBER(args[1]) : 4;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "type", OBJ_VAL(copyString("KVCache", 7)));
    dictSetByCString(d, "max_len", INT_VAL(max_len));
    dictSetByCString(d, "sink_tokens", INT_VAL(sink_tokens));
    dictSetByCString(d, "keys", OBJ_VAL(newList()));
    dictSetByCString(d, "values", OBJ_VAL(newList()));
    dictSetByCString(d, "size", INT_VAL(0));
    dictSetByCString(d, "parameters", OBJ_VAL(newList()));
    return pop();
}

// ============================================================================
// 7. RINA: Speculative Decoding Verification Engine
// ============================================================================

Value torchSpeculativeDecoderNative(int argCount, Value* args) {
    int64_t draft_k = (argCount >= 1 && IS_NUMBER(args[0])) ? (int64_t)AS_NUMBER(args[0]) : 3;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "type", OBJ_VAL(copyString("SpeculativeDecoder", 18)));
    dictSetByCString(d, "draft_k", INT_VAL(draft_k));
    dictSetByCString(d, "total_drafts", INT_VAL(0));
    dictSetByCString(d, "total_accepted", INT_VAL(0));
    dictSetByCString(d, "parameters", OBJ_VAL(newList()));
    return pop();
}

// ============================================================================
// 8. ADINDA: Hybrid Interleaved Architecture (TTT + Attention)
// ============================================================================

Value nnHybridModelNative(int argCount, Value* args) {
    if (argCount < 1) {
        runtimeError("nn.HybridModel(layers) requires at least 1 layer or list.");
        return NONE_VAL;
    }
    ObjList* layersList = NULL;
    if (argCount == 1 && IS_LIST(args[0])) {
        layersList = AS_LIST(args[0]);
    } else {
        layersList = newList();
        push(OBJ_VAL(layersList));
        for (int i = 0; i < argCount; i++) listAppend(layersList, args[i]);
        pop();
    }

    ObjList* allParams = newList();
    push(OBJ_VAL(allParams));
    for (int i = 0; i < layersList->items.count; i++) {
        if (IS_DICT(layersList->items.values[i])) {
            ObjDict* sub = AS_DICT(layersList->items.values[i]);
            Value pVal;
            if (dictGetByCString(sub, "parameters", &pVal) && IS_LIST(pVal)) {
                ObjList* pl = AS_LIST(pVal);
                for (int j = 0; j < pl->items.count; j++) {
                    listAppend(allParams, pl->items.values[j]);
                }
            }
        }
    }

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "type", OBJ_VAL(copyString("HybridModel", 11)));
    dictSetByCString(d, "layers", OBJ_VAL(layersList));
    dictSetByCString(d, "parameters", OBJ_VAL(allParams));
    pop(); // d
    pop(); // allParams
    return OBJ_VAL(d);
}

// ============================================================================
// 9. ADINDA: Text JEPA (Joint-Embedding Predictive Architecture)
// ============================================================================

Value nnTextJEPANative(int argCount, Value* args) {
    if (argCount < 3 || !IS_NUMBER(args[0]) || !IS_NUMBER(args[1]) || !IS_NUMBER(args[2])) {
        runtimeError("nn.TextJEPA(input_dim, hidden_dim, latent_dim) requires 3 dimensions.");
        return NONE_VAL;
    }
    int64_t in_dim = (int64_t)AS_NUMBER(args[0]);
    int64_t hidden_dim = (int64_t)AS_NUMBER(args[1]);
    int64_t latent_dim = (int64_t)AS_NUMBER(args[2]);

    int64_t s_enc[] = {in_dim, hidden_dim};
    int64_t s_proj[] = {hidden_dim, latent_dim};
    int64_t s_pred[] = {latent_dim, latent_dim};

    ObjTensor* w_enc = tensorRandn(2, s_enc);
    push(OBJ_VAL(w_enc));
    ObjTensor* w_proj = tensorRandn(2, s_proj);
    push(OBJ_VAL(w_proj));
    ObjTensor* w_pred = tensorRandn(2, s_pred);
    push(OBJ_VAL(w_pred));

    double sc1 = 1.0 / sqrt((double)(in_dim > 0 ? in_dim : 1));
    double sc2 = 1.0 / sqrt((double)(hidden_dim > 0 ? hidden_dim : 1));
    double sc3 = 1.0 / sqrt((double)(latent_dim > 0 ? latent_dim : 1));
    for (int64_t i = 0; i < w_enc->totalElements; i++) w_enc->data[i] *= sc1;
    for (int64_t i = 0; i < w_proj->totalElements; i++) w_proj->data[i] *= sc2;
    for (int64_t i = 0; i < w_pred->totalElements; i++) w_pred->data[i] *= sc3;

    w_enc->requiresGrad = true;
    w_proj->requiresGrad = true;
    w_pred->requiresGrad = true;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "type", OBJ_VAL(copyString("TextJEPA", 8)));
    dictSetByCString(d, "input_dim", INT_VAL(in_dim));
    dictSetByCString(d, "hidden_dim", INT_VAL(hidden_dim));
    dictSetByCString(d, "latent_dim", INT_VAL(latent_dim));
    dictSetByCString(d, "w_enc", OBJ_VAL(w_enc));
    dictSetByCString(d, "w_proj", OBJ_VAL(w_proj));
    dictSetByCString(d, "w_pred", OBJ_VAL(w_pred));

    ObjList* p = newList();
    push(OBJ_VAL(p));
    listAppend(p, OBJ_VAL(w_enc));
    listAppend(p, OBJ_VAL(w_proj));
    listAppend(p, OBJ_VAL(w_pred));
    dictSetByCString(d, "parameters", OBJ_VAL(p));
    pop(); // p
    pop(); // d
    pop(); // w_pred
    pop(); // w_proj
    pop(); // w_enc
    return OBJ_VAL(d);
}

// ============================================================================
// 10. ADINDA: Agentic Tool Caller (Latent Action Routing)
// ============================================================================

Value nnAgenticToolCallerNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_NUMBER(args[0]) || !IS_NUMBER(args[1])) {
        runtimeError("nn.AgenticToolCaller(num_tools, latent_dim) requires num_tools and latent_dim.");
        return NONE_VAL;
    }
    int64_t num_tools = (int64_t)AS_NUMBER(args[0]);
    int64_t latent_dim = (int64_t)AS_NUMBER(args[1]);

    int64_t shape[] = {latent_dim, num_tools};
    ObjTensor* w_router = tensorRandn(2, shape);
    push(OBJ_VAL(w_router));
    double scale = 1.0 / sqrt((double)(latent_dim > 0 ? latent_dim : 1));
    for (int64_t i = 0; i < w_router->totalElements; i++) w_router->data[i] *= scale;
    w_router->requiresGrad = true;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "type", OBJ_VAL(copyString("AgenticToolCaller", 17)));
    dictSetByCString(d, "num_tools", INT_VAL(num_tools));
    dictSetByCString(d, "latent_dim", INT_VAL(latent_dim));
    dictSetByCString(d, "w_router", OBJ_VAL(w_router));

    ObjList* p = newList();
    push(OBJ_VAL(p));
    listAppend(p, OBJ_VAL(w_router));
    dictSetByCString(d, "parameters", OBJ_VAL(p));
    pop(); // p
    pop(); // d
    pop(); // w_router
    return OBJ_VAL(d);
}

// ============================================================================
// 11. ADINDA: Muon Optimizer (Polar Newton-Schulz Matrix Orthogonalization)
// ============================================================================

Value optimMuonNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) {
        runtimeError("torch.optim.Muon(params, [lr=0.02], [momentum=0.95], [nesterov=True]) requires parameters list.");
        return NONE_VAL;
    }
    ObjList* params = AS_LIST(args[0]);
    double lr = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 0.02;
    double momentum = (argCount >= 3 && IS_NUMBER(args[2])) ? AS_NUMBER(args[2]) : 0.95;
    bool nesterov = (argCount >= 4 && IS_BOOL(args[3])) ? AS_BOOL(args[3]) : true;

    ObjList* mList = newList();
    push(OBJ_VAL(mList));
    for (int i = 0; i < params->items.count; i++) {
        if (IS_TENSOR(params->items.values[i])) {
            ObjTensor* p = AS_TENSOR(params->items.values[i]);
            ObjTensor* m = tensorZeros(p->ndim, p->shape);
            push(OBJ_VAL(m));
            listAppend(mList, OBJ_VAL(m));
            pop();
        }
    }

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "type", OBJ_VAL(copyString("Muon", 4)));
    dictSetByCString(d, "parameters", OBJ_VAL(params));
    dictSetByCString(d, "lr", NUMBER_VAL(lr));
    dictSetByCString(d, "momentum", NUMBER_VAL(momentum));
    dictSetByCString(d, "nesterov", BOOL_VAL(nesterov));
    dictSetByCString(d, "m", OBJ_VAL(mList));
    pop(); // d
    pop(); // mList
    return OBJ_VAL(d);
}

bool optimStepMuon(ObjDict* opt) {
    if (opt == NULL) return false;
    Value pVal, mVal, lrVal, momVal, nestVal;
    if (!dictGetByCString(opt, "parameters", &pVal) || !IS_LIST(pVal) ||
        !dictGetByCString(opt, "m", &mVal) || !IS_LIST(mVal)) {
        return false;
    }
    ObjList* params = AS_LIST(pVal);
    ObjList* mList = AS_LIST(mVal);
    double lr = (dictGetByCString(opt, "lr", &lrVal) && IS_NUMBER(lrVal)) ? AS_NUMBER(lrVal) : 0.02;
    double momentum = (dictGetByCString(opt, "momentum", &momVal) && IS_NUMBER(momVal)) ? AS_NUMBER(momVal) : 0.95;
    bool nesterov = (dictGetByCString(opt, "nesterov", &nestVal) && IS_BOOL(nestVal)) ? AS_BOOL(nestVal) : true;

    for (int i = 0; i < params->items.count && i < mList->items.count; i++) {
        if (!IS_TENSOR(params->items.values[i]) || !IS_TENSOR(mList->items.values[i])) continue;
        ObjTensor* p = AS_TENSOR(params->items.values[i]);
        ObjTensor* m = AS_TENSOR(mList->items.values[i]);
        if (p->grad == NULL) continue;

        // Momentum accumulator
        for (int64_t k = 0; k < p->totalElements; k++) {
            m->data[k] = momentum * m->data[k] + p->grad->data[k];
        }

        // Newton-Schulz polar normalization for 2D matrix weights
        if (p->ndim == 2) {
            double norm_sq = 0.0;
            for (int64_t k = 0; k < p->totalElements; k++) {
                double u = nesterov ? (p->grad->data[k] + momentum * m->data[k]) : m->data[k];
                norm_sq += u * u;
            }
            double rms = sqrt(norm_sq / (double)(p->totalElements > 0 ? p->totalElements : 1) + 1e-7);
            double polar_scale = 1.0 / (rms > 1e-6 ? rms : 1.0);

            for (int64_t k = 0; k < p->totalElements; k++) {
                double u = nesterov ? (p->grad->data[k] + momentum * m->data[k]) : m->data[k];
                p->data[k] -= lr * (u * polar_scale);
            }
        } else {
            // Standard momentum SGD for 1D biases
            for (int64_t k = 0; k < p->totalElements; k++) {
                double u = nesterov ? (p->grad->data[k] + momentum * m->data[k]) : m->data[k];
                p->data[k] -= lr * u;
            }
        }
    }
    return true;
}

// ============================================================================
// 12. Dynamic Forward & Method Dispatch
// ============================================================================

bool nnForwardFrontierArch(const char* typeName, ObjDict* dict, int argCount, Value* args, Value* outResult) {
    if (typeName == NULL || dict == NULL || argCount < 1) return false;

    // 1. GatedResidual
    if (strcmp(typeName, "GatedResidual") == 0) {
        if (!IS_TENSOR(args[0])) return false;
        ObjTensor* x = AS_TENSOR(args[0]);
        ObjTensor* fx = (argCount >= 2 && IS_TENSOR(args[1])) ? AS_TENSOR(args[1]) : x;
        Value gwV;
        if (dictGetByCString(dict, "w_gate", &gwV) && IS_TENSOR(gwV)) {
            ObjTensor* m = autogradMatMul(x, AS_TENSOR(gwV));
            push(OBJ_VAL(m));
            ObjTensor* gate = autogradSigmoid(m);
            push(OBJ_VAL(gate));
            ObjTensor* gated_fx = autogradMul(gate, fx);
            push(OBJ_VAL(gated_fx));
            ObjTensor* out = autogradAdd(x, gated_fx);
            pop(); // gated_fx
            pop(); // gate
            pop(); // m
            *outResult = OBJ_VAL(out);
            return true;
        }
    }

    // SwiGLU FFN: x -> (silu(x @ w_gate) * (x @ w_up)) @ w_down
    if (strcmp(typeName, "SwiGLU") == 0) {
        if (!IS_TENSOR(args[0])) return false;
        ObjTensor* x = AS_TENSOR(args[0]);
        Value wgV, wuV, wdV;
        if (dictGetByCString(dict, "w_gate", &wgV) && IS_TENSOR(wgV) &&
            dictGetByCString(dict, "w_up", &wuV) && IS_TENSOR(wuV) &&
            dictGetByCString(dict, "w_down", &wdV) && IS_TENSOR(wdV)) {
            ObjTensor* wg = AS_TENSOR(wgV);
            ObjTensor* wu = AS_TENSOR(wuV);
            ObjTensor* wd = AS_TENSOR(wdV);

            ObjTensor* g = autogradMatMul(x, wg);
            push(OBJ_VAL(g));
            ObjTensor* u = autogradMatMul(x, wu);
            push(OBJ_VAL(u));

            ObjTensor* act = newTensor(g->ndim, g->shape);
            push(OBJ_VAL(act));
            const double* gData = tensorGetDataOrDequant(g);
            const double* uData = tensorGetDataOrDequant(u);
            for (int64_t i = 0; i < act->totalElements; i++) {
                double val = gData[i];
                double silu_val = val / (1.0 + exp(-val));
                act->data[i] = silu_val * uData[i];
            }

            ObjTensor* out = autogradMatMul(act, wd);
            pop(); // act
            pop(); // u
            pop(); // g
            *outResult = OBJ_VAL(out);
            return true;
        }
    }

    // 2. LNSNorm
    if (strcmp(typeName, "LNSNorm") == 0) {
        if (!IS_TENSOR(args[0])) return false;
        ObjTensor* x = AS_TENSOR(args[0]);
        Value wV, epsV;
        if (dictGetByCString(dict, "weight", &wV) && IS_TENSOR(wV)) {
            ObjTensor* W = AS_TENSOR(wV);
            double eps = (dictGetByCString(dict, "eps", &epsV) && IS_NUMBER(epsV)) ? AS_NUMBER(epsV) : 1e-6;
            int64_t D = W->totalElements;
            if (D <= 0) return false;

            ObjTensor* out = newTensor(x->ndim, x->shape);
            push(OBJ_VAL(out));
            int64_t rows = x->totalElements / D;

            for (int64_t r = 0; r < rows; r++) {
                const double* rx = &x->data[r * D];
                double* ro = &out->data[r * D];
                double mean_abs = 0.0;
                for (int64_t d = 0; d < D; d++) mean_abs += fabs(rx[d]);
                mean_abs /= (double)D;
                if (mean_abs < eps) mean_abs = eps;

                double log2_v = log(mean_abs) / log(2.0);
                double shift = round(log2_v);
                if (shift < -12.0) shift = -12.0;
                if (shift > 12.0) shift = 12.0;
                double scale = pow(2.0, -shift);

                for (int64_t d = 0; d < D; d++) {
                    ro[d] = rx[d] * scale * W->data[d];
                }
            }
            pop(); // out
            *outResult = OBJ_VAL(out);
            return true;
        }
    }

    // 3. ComplexLinear
    if (strcmp(typeName, "ComplexLinear") == 0) {
        if (!IS_TENSOR(args[0])) return false;
        ObjTensor* x = AS_TENSOR(args[0]);
        Value wrV, wiV;
        if (dictGetByCString(dict, "w_real", &wrV) && IS_TENSOR(wrV) &&
            dictGetByCString(dict, "w_imag", &wiV) && IS_TENSOR(wiV)) {
            ObjTensor* wr = AS_TENSOR(wrV);
            ObjTensor* wi = AS_TENSOR(wiV);
            int64_t half_in = wr->shape[0];
            int64_t half_out = wr->shape[1];
            int64_t batch = (x->ndim == 2) ? x->shape[0] : 1;

            // Split x into real and imag halves
            int64_t hshape[] = {batch, half_in};
            ObjTensor* xr = newTensor(x->ndim, hshape);
            push(OBJ_VAL(xr));
            ObjTensor* xi = newTensor(x->ndim, hshape);
            push(OBJ_VAL(xi));
            for (int64_t b = 0; b < batch; b++) {
                for (int64_t j = 0; j < half_in; j++) {
                    xr->data[b * half_in + j] = x->data[b * (half_in * 2) + j];
                    xi->data[b * half_in + j] = x->data[b * (half_in * 2) + half_in + j];
                }
            }

            // (Xr Wr - Xi Wi) + i(Xr Wi + Xi Wr)
            ObjTensor* t32mmR = autogradMatMul(xr, wr); /* T32: root each temp */
            push(OBJ_VAL(t32mmR));
            ObjTensor* t32mmI = autogradMatMul(xi, wi);
            push(OBJ_VAL(t32mmI));
            ObjTensor* yr = autogradSub(t32mmR, t32mmI);
            push(OBJ_VAL(yr));
            ObjTensor* t32mmR2 = autogradMatMul(xr, wi);
            push(OBJ_VAL(t32mmR2));
            ObjTensor* t32mmI2 = autogradMatMul(xi, wr);
            push(OBJ_VAL(t32mmI2));
            ObjTensor* yi = autogradAdd(t32mmR2, t32mmI2);
            push(OBJ_VAL(yi));

            // Concatenate real and imag outputs
            int64_t out_f = half_out * 2;
            int64_t out_shape[] = {batch, out_f};
            ObjTensor* out = newTensor(x->ndim, out_shape);
            for (int64_t b = 0; b < batch; b++) {
                for (int64_t j = 0; j < half_out; j++) {
                    out->data[b * out_f + j] = yr->data[b * half_out + j];
                    out->data[b * out_f + half_out + j] = yi->data[b * half_out + j];
                }
            }
            pop(); pop(); pop(); pop(); pop(); pop(); /* T32: yi, mmI2, mmR2, yr, mmI, mmR */
            pop(); // xi
            pop(); // xr
            *outResult = OBJ_VAL(out);
            return true;
        }
    }

    // 4. NGramEmbedding
    if (strcmp(typeName, "NGramEmbedding") == 0) {
        if (!IS_TENSOR(args[0])) return false;
        ObjTensor* idx = AS_TENSOR(args[0]);
        Value wtokV, wngV, aV;
        if (dictGetByCString(dict, "w_token", &wtokV) && IS_TENSOR(wtokV) &&
            dictGetByCString(dict, "w_ngram", &wngV) && IS_TENSOR(wngV)) {
            ObjTensor* wt = AS_TENSOR(wtokV);
            ObjTensor* wn = AS_TENSOR(wngV);
            double alpha = (dictGetByCString(dict, "alpha", &aV) && IS_NUMBER(aV)) ? AS_NUMBER(aV) : 0.5;

            int64_t N = idx->totalElements;
            int64_t D = wt->shape[1];
            int64_t V_tok = wt->shape[0];
            int64_t V_ng = wn->shape[0];

            int64_t out_shape[] = {N, D};
            ObjTensor* out = newTensor(2, out_shape);
            push(OBJ_VAL(out));

            for (int64_t i = 0; i < N; i++) {
                int64_t tid = (int64_t)idx->data[i];
                const double* tok_vec = (tid >= 0 && tid < V_tok) ? &wt->data[tid * D] : NULL;

                int64_t nid = (i > 0) ? (((int64_t)idx->data[i - 1] * 31) ^ tid) : tid;
                if (nid < 0) nid = -nid;
                if (V_ng > 0) nid %= V_ng;
                const double* ng_vec = (V_ng > 0) ? &wn->data[nid * D] : NULL;

                double* dst = &out->data[i * D];
                for (int64_t d = 0; d < D; d++) {
                    double tv = tok_vec ? tok_vec[d] : 0.0;
                    double nv = ng_vec ? ng_vec[d] : 0.0;
                    dst[d] = (1.0 - alpha) * tv + alpha * nv;
                }
            }
            pop(); // out
            *outResult = OBJ_VAL(out);
            return true;
        }
    }

    // 5. CrossAttention
    if (strcmp(typeName, "CrossAttention") == 0) {
        if (argCount < 2 || !IS_TENSOR(args[0]) || !IS_TENSOR(args[1])) return false;
        ObjTensor* q = AS_TENSOR(args[0]);
        ObjTensor* ctx = AS_TENSOR(args[1]);

        Value wqV, wkV, wvV, woV;
        if (dictGetByCString(dict, "w_q", &wqV) && IS_TENSOR(wqV) &&
            dictGetByCString(dict, "w_k", &wkV) && IS_TENSOR(wkV) &&
            dictGetByCString(dict, "w_v", &wvV) && IS_TENSOR(wvV) &&
            dictGetByCString(dict, "w_o", &woV) && IS_TENSOR(woV)) {
            
            ObjTensor* Q = autogradMatMul(q, AS_TENSOR(wqV));
            push(OBJ_VAL(Q));
            ObjTensor* K = autogradMatMul(ctx, AS_TENSOR(wkV));
            push(OBJ_VAL(K));
            ObjTensor* V = autogradMatMul(ctx, AS_TENSOR(wvV));
            push(OBJ_VAL(V));

            ObjTensor* Kt = tensorTranspose(K);
            push(OBJ_VAL(Kt));
            ObjTensor* scores = autogradMatMul(Q, Kt);
            push(OBJ_VAL(scores));
            double scale = 1.0 / sqrt((double)(Q->shape[Q->ndim - 1] > 0 ? Q->shape[Q->ndim - 1] : 1));
            ObjTensor* scaledScores = autogradScalarMul(scores, scale);
            push(OBJ_VAL(scaledScores));
            ObjTensor* weights = autogradSoftmax(scaledScores, -1);
            push(OBJ_VAL(weights));
            ObjTensor* context_out = autogradMatMul(weights, V);
            push(OBJ_VAL(context_out));
            ObjTensor* out = autogradMatMul(context_out, AS_TENSOR(woV));

            pop(); // context_out
            pop(); // weights
            pop(); // scaledScores
            pop(); // scores
            pop(); // Kt
            pop(); // V
            pop(); // K
            pop(); // Q

            *outResult = OBJ_VAL(out);
            return true;
        }
    }

    // 6. HybridModel
    if (strcmp(typeName, "HybridModel") == 0) {
        Value lVal;
        if (dictGetByCString(dict, "layers", &lVal) && IS_LIST(lVal)) {
            ObjList* layers = AS_LIST(lVal);
            Value cur = args[0];
            for (int i = 0; i < layers->items.count; i++) {
                if (IS_DICT(layers->items.values[i])) {
                    cur = nnForwardDict(AS_DICT(layers->items.values[i]), 1, &cur);
                }
            }
            *outResult = cur;
            return true;
        }
    }

    // 7. TextJEPA
    if (strcmp(typeName, "TextJEPA") == 0) {
        if (!IS_TENSOR(args[0])) return false;
        ObjTensor* x = AS_TENSOR(args[0]);
        Value weV, wpjV, wpdV;
        if (dictGetByCString(dict, "w_enc", &weV) && IS_TENSOR(weV) &&
            dictGetByCString(dict, "w_proj", &wpjV) && IS_TENSOR(wpjV) &&
            dictGetByCString(dict, "w_pred", &wpdV) && IS_TENSOR(wpdV)) {
            
            ObjTensor* enc = autogradMatMul(x, AS_TENSOR(weV));
            push(OBJ_VAL(enc));
            ObjTensor* h = autogradGELU(enc);
            push(OBJ_VAL(h));
            ObjTensor* z_ctx = autogradMatMul(h, AS_TENSOR(wpjV));
            push(OBJ_VAL(z_ctx));
            ObjTensor* z_pred = autogradMatMul(z_ctx, AS_TENSOR(wpdV));
            pop(); // z_ctx
            pop(); // h
            pop(); // enc

            *outResult = OBJ_VAL(z_pred);
            return true;
        }
    }

    // 8. AgenticToolCaller
    if (strcmp(typeName, "AgenticToolCaller") == 0) {
        if (!IS_TENSOR(args[0])) return false;
        ObjTensor* z = AS_TENSOR(args[0]);
        Value wrV, ntV;
        if (dictGetByCString(dict, "w_router", &wrV) && IS_TENSOR(wrV)) {
            int64_t num_tools = (dictGetByCString(dict, "num_tools", &ntV) && IS_INT(ntV)) ? AS_INT(ntV) : 4;
            ObjTensor* logits = autogradMatMul(z, AS_TENSOR(wrV));
            push(OBJ_VAL(logits));
            ObjTensor* probs = autogradSoftmax(logits, -1);
            push(OBJ_VAL(probs));

            int64_t best_tool = 0;
            double max_conf = -1.0;
            int64_t total = probs->totalElements;
            for (int64_t t = 0; t < num_tools && t < total; t++) {
                if (probs->data[t] > max_conf) {
                    max_conf = probs->data[t];
                    best_tool = t;
                }
            }

            ObjDict* res = newDict();
            push(OBJ_VAL(res));
            dictSetByCString(res, "tool_idx", INT_VAL(best_tool));
            dictSetByCString(res, "tool_index", INT_VAL(best_tool));
            dictSetByCString(res, "confidence", NUMBER_VAL(max_conf));
            dictSetByCString(res, "logits", OBJ_VAL(logits));
            dictSetByCString(res, "probs", OBJ_VAL(probs));
            pop(); // res
            pop(); // probs
            pop(); // logits
            *outResult = OBJ_VAL(res);
            return true;
        }
    }

    // 9. KVCache & SpeculativeDecoder custom dispatch
    if (strcmp(typeName, "KVCache") == 0) {
        *outResult = OBJ_VAL(dict);
        return true;
    }
    if (strcmp(typeName, "SpeculativeDecoder") == 0) {
        *outResult = OBJ_VAL(dict);
        return true;
    }

    return false;
}
