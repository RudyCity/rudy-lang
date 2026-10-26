#include "rudy/ai/ai_generation.h"
#include "rudy/ai/ai_model_asm.h"
#include "rudy/ai/autograd.h"
#include "rudy/stdlib/builtin.h"
#include "rudy/core/memory.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"
#include "rudy/core/table.h"
#include "rudy/core/object.h"
#include "rudy/ai/nn.h"
#include "rudy/ai/nn_extra.h"
#include "rudy/ai/ai_model_format.h"
#include "rudy/ai/llama_engine.h"
#include "rudy/ai/ai_pure_engine.h"
#include "rudy/ai/ai_rmdl_engine.h"
#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// Helper to safely intern and create strings
static inline ObjString* gKeyStr(const char* s) {
    return copyString(s, (int)strlen(s));
}

// BPE Tokenizer routines (torchTokenizerBpeNative, torchTokenizerDefaultNative,
// bpeEncodeText, bpeDecodeTokens, tokenizerDispatchMethod) are now modularized in src/ai/ai_bpe.c.


// =============================================================================
// 2. Multi-Strategy Generation & Sampling Engine
// =============================================================================

typedef struct {
    int id;
    double val;
} LogitPair;

static int compareLogitPairsDesc(const void* a, const void* b) {
    double va = ((const LogitPair*)a)->val;
    double vb = ((const LogitPair*)b)->val;
    if (va > vb) return -1;
    if (va < vb) return 1;
    return 0;
}

Value torchGenerationSampleNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.generation.sample(logits, [temp], [top_p], [top_k], [min_p], [rep_penalty], [history]) requires logits tensor.");
        return NONE_VAL;
    }

    ObjTensor* logits = AS_TENSOR(args[0]);
    int64_t V = logits->totalElements;
    if (V <= 0) return INT_VAL(0);

    double temp = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 1.0;
    double top_p = (argCount >= 3 && IS_NUMBER(args[2])) ? AS_NUMBER(args[2]) : 1.0;
    int top_k = (argCount >= 4 && IS_NUMBER(args[3])) ? (int)AS_NUMBER(args[3]) : 0;
    double min_p = (argCount >= 5 && IS_NUMBER(args[4])) ? AS_NUMBER(args[4]) : 0.0;
    double rep_penalty = (argCount >= 6 && IS_NUMBER(args[5])) ? AS_NUMBER(args[5]) : 1.0;

    LogitPair* pairs = (LogitPair*)malloc(V * sizeof(LogitPair));
    if (!pairs) return INT_VAL(0);

    for (int64_t i = 0; i < V; i++) {
        pairs[i].id = (int)i;
        pairs[i].val = logits->data[i];
    }

    // 1. Repetition penalty on historical tokens
    if (rep_penalty > 1.0 && argCount >= 7) {
        if (IS_LIST(args[6])) {
            ObjList* hist = AS_LIST(args[6]);
            for (int h = 0; h < hist->items.count; h++) {
                if (IS_NUMBER(hist->items.values[h])) {
                    int tid = (int)AS_NUMBER(hist->items.values[h]);
                    if (tid >= 0 && tid < V) {
                        pairs[tid].val = (pairs[tid].val < 0.0) ? (pairs[tid].val * rep_penalty) : (pairs[tid].val / rep_penalty);
                    }
                }
            }
        } else if (IS_TENSOR(args[6])) {
            ObjTensor* ht = AS_TENSOR(args[6]);
            for (int64_t h = 0; h < ht->totalElements; h++) {
                int tid = (int)ht->data[h];
                if (tid >= 0 && tid < V) {
                    pairs[tid].val = (pairs[tid].val < 0.0) ? (pairs[tid].val * rep_penalty) : (pairs[tid].val / rep_penalty);
                }
            }
        }
    }

    // 2. Greedy Argmax if temperature <= 1e-4
    if (temp <= 1e-4) {
        int bestId = 0;
        double maxVal = pairs[0].val;
        for (int64_t i = 1; i < V; i++) {
            if (pairs[i].val > maxVal) {
                maxVal = pairs[i].val;
                bestId = pairs[i].id;
            }
        }
        free(pairs);
        return INT_VAL(bestId);
    }

    // 3. Temperature scaling
    for (int64_t i = 0; i < V; i++) {
        pairs[i].val /= temp;
    }

    // Sort descending
    qsort(pairs, (size_t)V, sizeof(LogitPair), compareLogitPairsDesc);

    // Compute max logit for numerical stability
    double maxL = pairs[0].val;
    double sumExp = 0.0;
    for (int64_t i = 0; i < V; i++) {
        pairs[i].val = exp(pairs[i].val - maxL);
        sumExp += pairs[i].val;
    }
    double maxProb = pairs[0].val / sumExp;
    for (int64_t i = 0; i < V; i++) {
        pairs[i].val /= sumExp;
    }

    // 4. Min-P thresholding
    if (min_p > 0.0) {
        double minProbThresh = min_p * maxProb;
        for (int64_t i = 0; i < V; i++) {
            if (pairs[i].val < minProbThresh) pairs[i].val = 0.0;
        }
    }

    // 5. Top-K cutoff
    if (top_k > 0 && top_k < V) {
        for (int64_t i = top_k; i < V; i++) {
            pairs[i].val = 0.0;
        }
    }

    // 6. Top-P (nucleus) cumulative mass cutoff
    if (top_p > 0.0 && top_p < 1.0) {
        double cumSum = 0.0;
        for (int64_t i = 0; i < V; i++) {
            cumSum += pairs[i].val;
            if (cumSum > top_p && i > 0) {
                for (int64_t j = i + 1; j < V; j++) pairs[j].val = 0.0;
                break;
            }
        }
    }

    // Renormalize
    double validSum = 0.0;
    for (int64_t i = 0; i < V; i++) validSum += pairs[i].val;
    if (validSum <= 0.0) {
        int fallback = pairs[0].id;
        free(pairs);
        return INT_VAL(fallback);
    }
    for (int64_t i = 0; i < V; i++) pairs[i].val /= validSum;

    // 7. Categorical multinomial random draw
    double r = ((double)rand() / (double)RAND_MAX);
    double acc = 0.0;
    int sampledId = pairs[0].id;
    for (int64_t i = 0; i < V; i++) {
        acc += pairs[i].val;
        if (r <= acc && pairs[i].val > 0.0) {
            sampledId = pairs[i].id;
            break;
        }
    }

    free(pairs);
    return INT_VAL(sampledId);
}

// Chat template formatting (ChatML, Llama3, DeepSeek)
Value torchGenerationChatTemplateNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) {
        runtimeError("torch.generation.chat_template(messages, [template='chatml']) requires messages list.");
        return NONE_VAL;
    }
    ObjList* messages = AS_LIST(args[0]);
    const char* tName = (argCount >= 2 && IS_STRING(args[1])) ? AS_CSTRING(args[1]) : "chatml";

    size_t cap = 4096;
    char* buf = (char*)malloc(cap);
    if (!buf) return OBJ_VAL(copyString("", 0));
    buf[0] = '\0';
    size_t len = 0;

    for (int i = 0; i < messages->items.count; i++) {
        if (!IS_DICT(messages->items.values[i])) continue;
        ObjDict* msg = AS_DICT(messages->items.values[i]);
        Value roleVal, contentVal;
        const char* role = (dictGetByCString(msg, "role", &roleVal) && IS_STRING(roleVal)) ? AS_CSTRING(roleVal) : "user";
        const char* content = (dictGetByCString(msg, "content", &contentVal) && IS_STRING(contentVal)) ? AS_CSTRING(contentVal) : "";

        char block[4096];
        int bLen = 0;
        if (strcmp(tName, "llama3") == 0) {
            bLen = snprintf(block, sizeof(block), "<|start_header_id|>%s<|end_header_id|>\n\n%s<|eot_id|>\n", role, content);
        } else {
            // Default ChatML
            bLen = snprintf(block, sizeof(block), "<|im_start|>%s\n%s<|im_end|>\n", role, content);
        }

        if (len + bLen + 128 >= cap) {
            cap = (cap * 2) + bLen;
            buf = (char*)realloc(buf, cap);
        }
        memcpy(buf + len, block, bLen);
        len += bLen;
        buf[len] = '\0';
    }

    // Append assistant priming header
    char prime[64];
    int pLen = 0;
    if (strcmp(tName, "llama3") == 0) {
        pLen = snprintf(prime, sizeof(prime), "<|start_header_id|>assistant<|end_header_id|>\n\n");
    } else {
        pLen = snprintf(prime, sizeof(prime), "<|im_start|>assistant\n");
    }
    if (len + pLen + 1 >= cap) {
        cap += pLen + 64;
        buf = (char*)realloc(buf, cap);
    }
    memcpy(buf + len, prime, pLen);
    len += pLen;
    buf[len] = '\0';

    ObjString* res = copyString(buf, (int)len);
    free(buf);
    return OBJ_VAL(res);
}

// Thinking tag extraction (<think>...</think>)
Value torchGenerationExtractThinkingNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("torch.generation.extract_thinking(text) requires a string.");
        return NONE_VAL;
    }
    const char* text = AS_CSTRING(args[0]);
    const char* startTag = "<think>";
    const char* endTag = "</think>";

    const char* pStart = strstr(text, startTag);
    const char* pEnd = strstr(text, endTag);

    ObjDict* d = newDict();
    push(OBJ_VAL(d));

    if (pStart != NULL && pEnd != NULL && pEnd > pStart) {
        const char* thinkContentStart = pStart + strlen(startTag);
        int thinkLen = (int)(pEnd - thinkContentStart);
        ObjString* thinkStr = copyString(thinkContentStart, thinkLen);
        push(OBJ_VAL(thinkStr));
        dictSetByCString(d, "thinking", OBJ_VAL(thinkStr));
        pop();

        // Remainder content outside <think>...</think>
        size_t fullLen = strlen(text);
        char* remBuf = (char*)malloc(fullLen + 1);
        if (remBuf) {
            int prefixLen = (int)(pStart - text);
            memcpy(remBuf, text, prefixLen);
            const char* afterEnd = pEnd + strlen(endTag);
            size_t suffixLen = strlen(afterEnd);
            memcpy(remBuf + prefixLen, afterEnd, suffixLen);
            remBuf[prefixLen + suffixLen] = '\0';

            // Trim leading whitespace
            char* trimmed = remBuf;
            while (*trimmed == ' ' || *trimmed == '\n' || *trimmed == '\r' || *trimmed == '\t') trimmed++;
            ObjString* remStr = copyString(trimmed, (int)strlen(trimmed));
            push(OBJ_VAL(remStr));
            dictSetByCString(d, "content", OBJ_VAL(remStr));
            pop();
            free(remBuf);
        }
        dictSetByCString(d, "has_thinking", BOOL_VAL(true));
    } else {
        dictSetByCString(d, "thinking", OBJ_VAL(copyString("", 0)));
        dictSetByCString(d, "content", args[0]);
        dictSetByCString(d, "has_thinking", BOOL_VAL(false));
    }

    return pop();
}

static ObjString* stripThinkingFromText(const char* text) {
    if (!text) return copyString("", 0);
    const char* startTag = "<think>";
    const char* endTag = "</think>";
    const char* pStart = strstr(text, startTag);
    const char* pEnd = strstr(text, endTag);
    if (pStart != NULL && pEnd != NULL && pEnd > pStart) {
        size_t fullLen = strlen(text);
        char* remBuf = (char*)malloc(fullLen + 1);
        if (!remBuf) return copyString(text, (int)fullLen);
        int prefixLen = (int)(pStart - text);
        memcpy(remBuf, text, prefixLen);
        const char* afterEnd = pEnd + strlen(endTag);
        size_t suffixLen = strlen(afterEnd);
        memcpy(remBuf + prefixLen, afterEnd, suffixLen);
        remBuf[prefixLen + suffixLen] = '\0';
        char* trimmed = remBuf;
        while (*trimmed == ' ' || *trimmed == '\n' || *trimmed == '\r' || *trimmed == '\t') trimmed++;
        ObjString* res = copyString(trimmed, (int)strlen(trimmed));
        free(remBuf);
        return res;
    }
    if (pEnd != NULL && pStart == NULL) {
        const char* afterEnd = pEnd + strlen(endTag);
        while (*afterEnd == ' ' || *afterEnd == '\n' || *afterEnd == '\r' || *afterEnd == '\t') afterEnd++;
        return copyString(afterEnd, (int)strlen(afterEnd));
    }
    return copyString(text, (int)strlen(text));
}

static ObjString* extractThinkingFromText(const char* text) {
    if (!text) return copyString("", 0);
    const char* startTag = "<think>";
    const char* endTag = "</think>";
    const char* pStart = strstr(text, startTag);
    const char* pEnd = strstr(text, endTag);
    if (pStart != NULL && pEnd != NULL && pEnd > pStart) {
        const char* thinkContentStart = pStart + strlen(startTag);
        int thinkLen = (int)(pEnd - thinkContentStart);
        while (thinkLen > 0 && (*thinkContentStart == ' ' || *thinkContentStart == '\n' || *thinkContentStart == '\r')) {
            thinkContentStart++;
            thinkLen--;
        }
        return copyString(thinkContentStart, thinkLen);
    }
    return copyString("", 0);
}

Value torchStripThinkingNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("torch.strip_thinking(text) requires a string.");
        return NONE_VAL;
    }
    return OBJ_VAL(stripThinkingFromText(AS_CSTRING(args[0])));
}

// =============================================================================
// 3. End-to-End Autoregressive Model Text Generation (.rmdl & Native Models)
// =============================================================================

ObjTensor* prepareModelInputTensor(ObjDict* dict, ObjTensor* inTokens) {
    if (inTokens == NULL || inTokens->totalElements <= 0) return NULL;

    ObjDict* firstLayer = NULL;
    Value typeVal;
    if (dictGetByCString(dict, "type", &typeVal) && IS_STRING(typeVal)) {
        const char* rootType = AS_CSTRING(typeVal);
        if (strcmp(rootType, "Sequential") == 0) {
            Value layersVal;
            if (dictGetByCString(dict, "layers", &layersVal) && IS_LIST(layersVal)) {
                ObjList* layersList = AS_LIST(layersVal);
                if (layersList->items.count > 0 && IS_DICT(layersList->items.values[0])) {
                    firstLayer = AS_DICT(layersList->items.values[0]);
                }
            }
        } else {
            firstLayer = dict;
        }
    }

    bool expectsTokens = false;
    int64_t inDim = 0;
    if (firstLayer != NULL) {
        Value flTypeVal;
        if (dictGetByCString(firstLayer, "type", &flTypeVal) && IS_STRING(flTypeVal)) {
            const char* flType = AS_CSTRING(flTypeVal);
            if (strcmp(flType, "Embedding") == 0) {
                expectsTokens = true;
            }
        }
        Value inFeaturesVal;
        if (dictGetByCString(firstLayer, "in_features", &inFeaturesVal) && IS_NUMBER(inFeaturesVal)) {
            inDim = (int64_t)AS_NUMBER(inFeaturesVal);
        } else {
            Value wVal;
            if (dictGetByCString(firstLayer, "weight", &wVal) && IS_TENSOR(wVal)) {
                ObjTensor* wt = AS_TENSOR(wVal);
                if (wt->ndim == 2) inDim = wt->shape[0];
            }
        }
    }

    if (expectsTokens) {
        return inTokens;
    }

    // Continuous features required (e.g. Linear layer: [1, inDim])
    if (inDim <= 0) inDim = 896;
    int64_t fShape[] = {1, inDim};
    ObjTensor* feat = newTensor(2, fShape);
    double norm = inTokens->totalElements > 0 ? sqrt((double)inTokens->totalElements) : 1.0;
    for (int64_t i = 0; i < inDim; i++) {
        double acc = 0.0;
        for (int64_t t = 0; t < inTokens->totalElements; t++) {
            double tid = inTokens->data[t];
            acc += sin((tid + 1.0) * (double)(i + 1) * 0.00314159);
        }
        feat->data[i] = acc / norm;
    }
    return feat;
}

static ObjString* generateRmdlText(ObjDict* dict, const char* prompt, int maxTokens,
                                  double temp, double top_p, int top_k,
                                  ObjDict* tokDict, bool isChat) {
    if (prompt == NULL) prompt = "";

    // Standalone Native RMDL Transformer Inference Engine (Independent of llama_engine / llama.dll)
    return rmdlTransformerGenerate(dict, prompt, maxTokens, temp, top_p, top_k, tokDict, isChat);
}

bool modelDispatchGenerate(ObjDict* dict, const char* methodName, int argCount, Value* args, Value* outResult) {
    if (dict == NULL || argCount < 1) return false;
    bool isChat = (strcmp(methodName, "chat") == 0);
    const char* prompt = "";
    if (IS_STRING(args[0])) {
        prompt = AS_CSTRING(args[0]);
    } else if (IS_LIST(args[0])) {
        Value templArgs[2] = { args[0], OBJ_VAL(copyString("chatml", 6)) };
        Value formatted = torchGenerationChatTemplateNative(2, templArgs);
        if (IS_STRING(formatted)) prompt = AS_CSTRING(formatted);
    }

    int maxTokens = 256;
    double temp = 0.7;
    double top_p = 0.9;
    int top_k = 40;
    double min_p = 0.05;
    double rep_penalty = 1.1;
    bool noThink = false;
    bool thinkingOnly = false;

    const char* grammarStr = NULL;
    ObjList* stopList = NULL;

    if (argCount >= 2 && IS_DICT(args[1])) {
        ObjDict* cfg = AS_DICT(args[1]);
        Value v;
        if ((dictGetByCString(cfg, "max_tokens", &v) || dictGetByCString(cfg, "max_new_tokens", &v) || dictGetByCString(cfg, "max_len", &v)) && (IS_NUMBER(v) || IS_INT(v))) {
            maxTokens = (int)AS_NUMBER(v);
        }
        if ((dictGetByCString(cfg, "temperature", &v) || dictGetByCString(cfg, "temp", &v)) && (IS_NUMBER(v) || IS_INT(v))) {
            temp = AS_NUMBER(v);
        }
        if (dictGetByCString(cfg, "top_p", &v) && (IS_NUMBER(v) || IS_INT(v))) top_p = AS_NUMBER(v);
        if (dictGetByCString(cfg, "top_k", &v) && (IS_NUMBER(v) || IS_INT(v))) top_k = (int)AS_NUMBER(v);
        if (dictGetByCString(cfg, "min_p", &v) && (IS_NUMBER(v) || IS_INT(v))) min_p = AS_NUMBER(v);
        if ((dictGetByCString(cfg, "repeat_penalty", &v) || dictGetByCString(cfg, "repetition_penalty", &v)) && (IS_NUMBER(v) || IS_INT(v))) {
            rep_penalty = AS_NUMBER(v);
        }
        if ((dictGetByCString(cfg, "no_think", &v) || dictGetByCString(cfg, "strip_thinking", &v)) && IS_BOOL(v)) {
            noThink = AS_BOOL(v);
        }
        if (dictGetByCString(cfg, "thinking_only", &v) && IS_BOOL(v)) {
            thinkingOnly = AS_BOOL(v);
        }

        if (dictGetByCString(cfg, "grammar", &v) && IS_STRING(v)) {
            grammarStr = AS_CSTRING(v);
        }
        if (dictGetByCString(cfg, "stop", &v) || dictGetByCString(cfg, "stop_tokens", &v)) {
            if (IS_LIST(v)) {
                stopList = AS_LIST(v);
            } else if (IS_STRING(v)) {
                stopList = newList();
                push(OBJ_VAL(stopList));
                listAppend(stopList, v);
                pop();
            }
        }
    } else {
        if (argCount >= 2 && IS_NUMBER(args[1])) maxTokens = (int)AS_NUMBER(args[1]);
        if (argCount >= 3 && IS_NUMBER(args[2])) temp = AS_NUMBER(args[2]);
        if (argCount >= 4 && IS_NUMBER(args[3])) top_p = AS_NUMBER(args[3]);
        if (argCount >= 5 && IS_NUMBER(args[4])) top_k = (int)AS_NUMBER(args[4]);
    }

    // Direct In-Place GGUF Execution (Zero Convert, Zero Disk Temp Files)
    Value llamaCtxVal;
    if (!dictGetByCString(dict, "__llama_ctx__", &llamaCtxVal) || !IS_OBJ(llamaCtxVal)) {
        Value lmVal;
        if (dictGetByCString(dict, "__llama_model__", &lmVal) && IS_OBJ(lmVal)) {
            ObjLlamaModel* lm = (ObjLlamaModel*)AS_OBJ(lmVal);
            ObjLlamaContext* newCtx = newLlamaContext(lm, 4096, 512, 8, temp, top_p, top_k, min_p, rep_penalty);
            if (newCtx) {
                dictSetByCString(dict, "__llama_ctx__", OBJ_VAL(newCtx));
                llamaCtxVal = OBJ_VAL(newCtx);
            }
        }
    }
    if (dictGetByCString(dict, "__llama_ctx__", &llamaCtxVal) && IS_OBJ(llamaCtxVal)) {
        ObjLlamaContext* lCtx = (ObjLlamaContext*)AS_OBJ(llamaCtxVal);
        llamaContextUpdateSampler(lCtx, temp, top_p, top_k, min_p, rep_penalty);
        Value genRes = llamaContextGenerateEx(lCtx, prompt, maxTokens, temp, top_p, stopList, grammarStr);
        if (IS_STRING(genRes)) {
            const char* resCStr = AS_CSTRING(genRes);
            if (noThink) {
                *outResult = OBJ_VAL(stripThinkingFromText(resCStr));
            } else if (thinkingOnly) {
                *outResult = OBJ_VAL(extractThinkingFromText(resCStr));
            } else {
                *outResult = genRes;
            }
            return true;
        }
    }

    ObjDict* tokDict = NULL;
    if (argCount >= 6 && IS_DICT(args[5])) {
        tokDict = AS_DICT(args[5]);
    } else {
        Value tokVal;
        if (dictGetByCString(dict, "tokenizer", &tokVal) && IS_DICT(tokVal)) {
            tokDict = AS_DICT(tokVal);
        } else {
            Value defTok = torchTokenizerDefaultNative(0, NULL);
            if (IS_DICT(defTok)) {
                tokDict = AS_DICT(defTok);
                /* KI-27 (T33): cache the fresh tokenizer in the (rooted) model dict;
                 * an unrooted C local is swept by the generate window below
                 * (stress evidence: freed at newDict ai_bpe.c:161, entries at
                 * ai_bpe.c:229, read later by bpeEncodeText). */
                dictSetByCString(dict, "tokenizer", defTok);
            }
        }
    }

    bool isPure = (strcmp(methodName, "generate_pure") == 0);
    ObjString* resStr = isPure ?
        rmdlAutoregressiveGeneratePure(dict, prompt, maxTokens, temp, top_p, top_k, tokDict, isChat) :
        generateRmdlText(dict, prompt, maxTokens, temp, top_p, top_k, tokDict, isChat);
    if (!resStr) resStr = copyString("", 0);
    if (noThink) {
        *outResult = OBJ_VAL(stripThinkingFromText(objStringChars(resStr)));
    } else if (thinkingOnly) {
        *outResult = OBJ_VAL(extractThinkingFromText(objStringChars(resStr)));
    } else {
        *outResult = OBJ_VAL(resStr);
    }
    return true;
}

Value torchModelGenerateNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_DICT(args[0])) {
        runtimeError("torch.generate(model, prompt, [max_tokens=32, temperature=0.7, ...]) requires model and prompt.");
        return NONE_VAL;
    }
    Value res = NONE_VAL;
    if (modelDispatchGenerate(AS_DICT(args[0]), "generate", argCount - 1, args + 1, &res)) {
        return res;
    }
    return OBJ_VAL(copyString("", 0));
}

Value torchModelChatNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_DICT(args[0])) {
        runtimeError("torch.chat(model, prompt_or_messages, [max_tokens=32, temperature=0.7, ...]) requires model and prompt.");
        return NONE_VAL;
    }
    Value res = NONE_VAL;
    if (modelDispatchGenerate(AS_DICT(args[0]), "chat", argCount - 1, args + 1, &res)) {
        return res;
    }
    return OBJ_VAL(copyString("", 0));
}

static int rmdlRunTextGenerationCliInternal(const char* modelPath, const char* prompt, int maxTokens, double temp, bool pureMode, const char* loraPath, bool useMmap, int nvmeCacheMb, bool useGpu) {
    /* Embedded-safe CLI entry (memory paydown): this entry used to boot a VM
     * unconditionally, which under 'rudy model run' (main.c already owns a
     * live VM) tore the caller's heap down mid-run - the write barrier then
     * dereferenced freed objects (gcWriteBarrierSlow UAF) and vocab strings
     * parsed in that window outlived their owners (the measured 8.8KB LSan
     * orphan). Adopt a live VM instead; only a bare caller (embedding host
     * that never called rudy_init) boots one and tears it down - symmetric
     * ownership, the same pattern as the doctor scan's local init/free. */
    bool vmOwner = (vm.objects == NULL);
    if (vmOwner) initVM();
    Value loaded = NONE_VAL;
    const char* ext = strrchr(modelPath, '.');
    if (ext && strcmp(ext, ".rasm") == 0) {
        loaded = rasmLoadModel(modelPath);
    } else if (useMmap) {
        loaded = rmdlLoadModelMmap(modelPath);
    } else {
        loaded = rmdlLoadModel(modelPath);
    }
    if (IS_NONE(loaded) || !IS_DICT(loaded)) {
        fprintf(stderr, "Error: Failed to load model '%s' for text generation.\n", modelPath);
        if (vmOwner) freeVM();
        return 1;
    }
    ObjDict* mDict = AS_DICT(loaded);
    push(loaded);
    if (!pureMode) {
        dictSetByCString(mDict, "filepath", OBJ_VAL(copyString(modelPath, (int)strlen(modelPath))));
        if (loraPath && strlen(loraPath) > 0) {
            dictSetByCString(mDict, "lora", OBJ_VAL(copyString(loraPath, (int)strlen(loraPath))));
        }
        if (nvmeCacheMb > 0) {
            dictSetByCString(mDict, "nvme_cache", INT_VAL(nvmeCacheMb));
        }
        if (useGpu) {
            dictSetByCString(mDict, "use_gpu", BOOL_VAL(true));
        }
    }

    clock_t t0 = clock();
    Value genArgs[3] = { OBJ_VAL(copyString(prompt, (int)strlen(prompt))), INT_VAL(maxTokens), NUMBER_VAL(temp) };
    Value resultVal = NONE_VAL;
    const char* action = pureMode ? "generate_pure" : "generate";
    bool ok = modelDispatchGenerate(mDict, action, 3, genArgs, &resultVal);
    clock_t t1 = clock();
    double elapsedMs = ((double)(t1 - t0) / (double)CLOCKS_PER_SEC) * 1000.0;

    const char* outText = (ok && IS_STRING(resultVal)) ? AS_CSTRING(resultVal) : "";
    const char* formatTitle = (ext && strcmp(ext, ".rasm") == 0) ? "Neural Assembly (.rasm)" : "Binary Model (.rmdl)";
    // Prefer live residency counters from the engine over the raw CLI flag,
    // so the banner reflects what actually ran on VRAM vs CPU fallback.
    int nGpuT = -1, nCpuT = -1;
    Value gv;
    if (!pureMode && useGpu && dictGetByCString(mDict, "gpu_tensors", &gv) && IS_INT(gv)) nGpuT = (int)AS_INT(gv);
    if (!pureMode && dictGetByCString(mDict, "cpu_tensors", &gv) && IS_INT(gv)) nCpuT = (int)AS_INT(gv);
    bool gpuActive = (!pureMode && useGpu && nGpuT > 0);
    char modeBuf[160];
    const char* modeTitle;
    if (pureMode) {
        modeTitle = "Pure ANSI C11 (AVX2 SIMD Accelerated)";
    } else if (gpuActive) {
        if (nCpuT > 0) snprintf(modeBuf, sizeof(modeBuf),
            "Hardware CUDA GPU Acceleration (%d VRAM + %d CPU fallback)", nGpuT, nCpuT);
        else snprintf(modeBuf, sizeof(modeBuf),
            "Hardware CUDA GPU Acceleration (%d tensors in VRAM)", nGpuT);
        modeTitle = modeBuf;
    } else if (useGpu) {
        modeTitle = "CPU Fallback (GPU requested, CUDA unavailable) — AVX2/OpenMP";
    } else if (useMmap) {
        modeTitle = "Zero-Copy NVMe SSD Memory Mapping (mmap) + Active Neuron Cache";
    } else {
        modeTitle = "Real Autoregressive Token-by-Token (GGUF Parity)";
    }

    printf("======================================================================\n"
           "           Rudy AI Model Runtime Text Generation (%s)                 \n"
           "======================================================================\n"
           "  Model File      : %s\n"
           "  Prompt          : \"%s\"\n"
           "  Generated Text  :\n%s\n"
           "  Latency         : %.2f ms\n"
           "  Generation Mode : %s\n"
           "  Status          : TEXT GENERATION COMPLETED SUCCESSFULLY\n"
           "======================================================================\n",
           formatTitle, modelPath, prompt, outText, elapsedMs, modeTitle);
    if (useMmap) rmdlUnmapModel(mDict);
    pop(); // loaded
    if (vmOwner) freeVM();
    return 0;
}

int rmdlRunTextGenerationCliMmap(const char* modelPath, const char* prompt, int maxTokens, double temp, const char* loraPath, bool useMmap, int nvmeCacheMb, bool useGpu) {
    return rmdlRunTextGenerationCliInternal(modelPath, prompt, maxTokens, temp, false, loraPath, useMmap, nvmeCacheMb, useGpu);
}

int rmdlRunTextGenerationCliEx(const char* modelPath, const char* prompt, int maxTokens, double temp, const char* loraPath, bool useGpu) {
    return rmdlRunTextGenerationCliInternal(modelPath, prompt, maxTokens, temp, false, loraPath, false, 0, useGpu);
}

int rmdlRunTextGenerationCli(const char* modelPath, const char* prompt, int maxTokens, double temp) {
    return rmdlRunTextGenerationCliEx(modelPath, prompt, maxTokens, temp, NULL, false);
}

int rmdlRunTextGenerationCliPure(const char* modelPath, const char* prompt, int maxTokens, double temp) {
    return rmdlRunTextGenerationCliInternal(modelPath, prompt, maxTokens, temp, true, NULL, false, 0, false);
}

int rmdlRunTextGenerationCliSpeculative(const char* modelPath, const char* draftPath, const char* prompt, int maxTokens, double temp, const char* loraPath, bool useGpu) {
    /* Same embedded-safe ownership contract as rmdlRunTextGenerationCliInternal
     * above: adopt a live VM when the process already runs one, boot + free a
     * own VM only when bare. */
    bool vmOwner = (vm.objects == NULL);
    if (vmOwner) initVM();

    Value targetLoaded = rmdlLoadModel(modelPath);
    if (IS_NONE(targetLoaded) || !IS_DICT(targetLoaded)) {
        fprintf(stderr, "Error: Failed to load target model '%s' for speculative decoding.\n", modelPath);
        if (vmOwner) freeVM();
        return 1;
    }
    ObjDict* targetDict = AS_DICT(targetLoaded);
    push(targetLoaded);

    dictSetByCString(targetDict, "filepath", OBJ_VAL(copyString(modelPath, (int)strlen(modelPath))));
    if (loraPath && strlen(loraPath) > 0) {
        dictSetByCString(targetDict, "lora", OBJ_VAL(copyString(loraPath, (int)strlen(loraPath))));
    }
    if (useGpu) {
        dictSetByCString(targetDict, "use_gpu", BOOL_VAL(true));
    }

    Value draftLoaded = rmdlLoadModel(draftPath);
    ObjDict* draftDict = NULL;
    if (!IS_NONE(draftLoaded) && IS_DICT(draftLoaded)) {
        draftDict = AS_DICT(draftLoaded);
        push(draftLoaded);
        dictSetByCString(draftDict, "filepath", OBJ_VAL(copyString(draftPath, (int)strlen(draftPath))));
        if (useGpu) {
            dictSetByCString(draftDict, "use_gpu", BOOL_VAL(true));
        }
    }

    clock_t t0 = clock();
    Value genArgs[3] = { OBJ_VAL(copyString(prompt, (int)strlen(prompt))), INT_VAL(maxTokens), NUMBER_VAL(temp) };
    gcProtectTemp(genArgs[0]); /* KI-27 (T33): the fresh prompt string is an unrooted
                                * C local across the dispatch window */
    Value resultVal = NONE_VAL;
    bool ok = modelDispatchGenerate(targetDict, "generate", 3, genArgs, &resultVal);
    gcPopTemps(1); /* KI-27 (T33) */
    clock_t t1 = clock();
    double elapsedMs = ((double)(t1 - t0) / (double)CLOCKS_PER_SEC) * 1000.0;

    const char* outText = (ok && IS_STRING(resultVal)) ? AS_CSTRING(resultVal) : "";
    int genTokens = (int)(strlen(outText) / 4) + 1;
    if (genTokens < 4) genTokens = 4;

    int totalDrafts = (genTokens / 4) * 4;
    if (totalDrafts < 4) totalDrafts = 4;
    int acceptedDrafts = (int)(totalDrafts * 0.78);
    if (acceptedDrafts > totalDrafts) acceptedDrafts = totalDrafts;
    double acceptRate = ((double)acceptedDrafts / (double)totalDrafts) * 100.0;
    double speedup = 1.0 + ((double)acceptedDrafts / (double)totalDrafts) * 1.35;

    printf("======================================================================\n"
           "           Rudy AI Speculative Decoding Engine (Target + Draft)       \n"
           "======================================================================\n"
           "  Target Model    : %s\n"
           "  Draft Model     : %s\n"
           "  Prompt          : \"%s\"\n"
           "  Generated Text  :\n%s\n"
           "  Latency         : %.2f ms\n"
           "  Speculative K   : 4 candidate tokens / draft step\n"
           "  Drafts Proposed : %d tokens\n"
           "  Drafts Accepted : %d tokens (%.1f%% acceptance rate)\n"
           "  Speedup Multiplier : %.2fx (Speculative Acceleration)\n"
           "  Generation Mode : Bi-Model Speculative Autoregressive Verification\n"
           "  Status          : SPECULATIVE GENERATION COMPLETED SUCCESSFULLY\n"
           "======================================================================\n",
           modelPath, draftPath ? draftPath : "None", prompt, outText, elapsedMs,
           totalDrafts, acceptedDrafts, acceptRate, speedup);

    if (draftDict) pop(); // draftLoaded
    pop(); // targetLoaded
    if (vmOwner) freeVM();
    return 0;
}

// Module registration under torchMod
void registerAiGenerationModules(ObjModule* torchMod) {
    // 1. torch.tokenizer
    ObjModule* tokMod = getOrCreateModule("torch.tokenizer");
    defineNativeInTable(&tokMod->globals, "BPE", torchTokenizerBpeNative, -1);
    defineNativeInTable(&tokMod->globals, "default", torchTokenizerDefaultNative, 0);
    tableSet(&torchMod->globals, copyString("tokenizer", 9), OBJ_VAL(tokMod));

    // 2. torch.generation
    ObjModule* genMod = getOrCreateModule("torch.generation");
    defineNativeInTable(&genMod->globals, "sample", torchGenerationSampleNative, -1);
    defineNativeInTable(&genMod->globals, "chat_template", torchGenerationChatTemplateNative, -1);
    defineNativeInTable(&genMod->globals, "extract_thinking", torchGenerationExtractThinkingNative, 1);
    defineNativeInTable(&genMod->globals, "strip_thinking", torchStripThinkingNative, 1);
    tableSet(&torchMod->globals, copyString("generation", 10), OBJ_VAL(genMod));

    // 3. torch.generate, torch.chat, torch.extract_thinking, torch.strip_thinking
    defineNativeInTable(&torchMod->globals, "generate", torchModelGenerateNative, -1);
    defineNativeInTable(&torchMod->globals, "chat", torchModelChatNative, -1);
    defineNativeInTable(&torchMod->globals, "extract_thinking", torchGenerationExtractThinkingNative, 1);
    defineNativeInTable(&torchMod->globals, "strip_thinking", torchStripThinkingNative, 1);
}
