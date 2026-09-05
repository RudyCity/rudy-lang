#include "rudy/ai_generation.h"
#include "rudy/autograd.h"
#include "rudy/builtin.h"
#include "rudy/memory.h"
#include "rudy/value.h"
#include "rudy/vm.h"
#include "rudy/table.h"
#include "rudy/object.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Helper to safely intern and create strings
static inline ObjString* gKeyStr(const char* s) {
    return copyString(s, (int)strlen(s));
}

// =============================================================================
// 1. Fast Native Byte-Pair Encoding (BPE) Tokenizer
// =============================================================================

Value torchTokenizerBpeNative(int argCount, Value* args) {
    if (argCount < 1) {
        runtimeError("torch.tokenizer.BPE(vocab, [merges], [special_tokens]) requires at least vocab.");
        return NONE_VAL;
    }

    ObjDict* vocabDict = newDict();
    push(OBJ_VAL(vocabDict));
    ObjList* idToTokenList = newList();
    push(OBJ_VAL(idToTokenList));

    if (IS_DICT(args[0])) {
        ObjDict* srcVocab = AS_DICT(args[0]);
        for (int i = 0; i < srcVocab->capacity; i++) {
            DictEntry* e = &srcVocab->entries[i];
            if (e->isOccupied && !e->isTombstone && IS_STRING(e->key) && IS_NUMBER(e->value)) {
                dictSet(vocabDict, e->key, e->value);
                listAppend(idToTokenList, e->key);
            }
        }
    } else if (IS_LIST(args[0])) {
        ObjList* srcList = AS_LIST(args[0]);
        for (int i = 0; i < srcList->items.count; i++) {
            if (IS_STRING(srcList->items.values[i])) {
                dictSet(vocabDict, srcList->items.values[i], INT_VAL(i));
                listAppend(idToTokenList, srcList->items.values[i]);
            }
        }
    }

    ObjList* mergesList = newList();
    push(OBJ_VAL(mergesList));
    if (argCount >= 2 && IS_LIST(args[1])) {
        ObjList* srcMerges = AS_LIST(args[1]);
        for (int i = 0; i < srcMerges->items.count; i++) {
            listAppend(mergesList, srcMerges->items.values[i]);
        }
    }

    ObjDict* specialsDict = newDict();
    push(OBJ_VAL(specialsDict));
    if (argCount >= 3 && IS_DICT(args[2])) {
        ObjDict* srcSpec = AS_DICT(args[2]);
        for (int i = 0; i < srcSpec->capacity; i++) {
            DictEntry* e = &srcSpec->entries[i];
            if (e->isOccupied && !e->isTombstone) {
                dictSet(specialsDict, e->key, e->value);
            }
        }
    }

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "type", OBJ_VAL(copyString("BpeTokenizer", 12)));
    dictSetByCString(d, "vocab", OBJ_VAL(vocabDict));
    dictSetByCString(d, "id_to_token", OBJ_VAL(idToTokenList));
    dictSetByCString(d, "merges", OBJ_VAL(mergesList));
    dictSetByCString(d, "special_tokens", OBJ_VAL(specialsDict));
    dictSetByCString(d, "vocab_size", INT_VAL(idToTokenList->items.count));

    pop(); // d
    pop(); // specialsDict
    pop(); // mergesList
    pop(); // idToTokenList
    pop(); // vocabDict
    return OBJ_VAL(d);
}

// Built-in default tokenizer with ASCII bytes, standard merges & special tokens
Value torchTokenizerDefaultNative(int argCount, Value* args) {
    (void)argCount; (void)args;

    ObjDict* vocabDict = newDict();
    push(OBJ_VAL(vocabDict));
    ObjList* idToTokenList = newList();
    push(OBJ_VAL(idToTokenList));

    // 1. Initial 256 byte tokens
    for (int b = 0; b < 256; b++) {
        char buf[8];
        if (b >= 32 && b <= 126 && b != ' ' && b != '\\') {
            buf[0] = (char)b;
            buf[1] = '\0';
        } else {
            snprintf(buf, sizeof(buf), "<0x%02X>", b);
        }
        ObjString* s = copyString(buf, (int)strlen(buf));
        push(OBJ_VAL(s));
        dictSet(vocabDict, OBJ_VAL(s), INT_VAL(b));
        listAppend(idToTokenList, OBJ_VAL(s));
        pop();
    }

    // 2. Common subwords
    const char* commonSubwords[] = {
        " ", "the", "in", "and", "to", "of", "a", "is", "for", "on",
        "that", "with", "as", "by", "at", "from", "this", "be", "are",
        "def", "class", "return", "import", "if", "else", "for", "while",
        "print", "torch", "nn", "model", "tensor", "self", "None", "True", "False"
    };
    int subCount = (int)(sizeof(commonSubwords) / sizeof(commonSubwords[0]));
    for (int i = 0; i < subCount; i++) {
        ObjString* s = copyString(commonSubwords[i], (int)strlen(commonSubwords[i]));
        push(OBJ_VAL(s));
        int id = idToTokenList->items.count;
        dictSet(vocabDict, OBJ_VAL(s), INT_VAL(id));
        listAppend(idToTokenList, OBJ_VAL(s));
        pop();
    }

    // 3. Special tokens
    ObjDict* specialsDict = newDict();
    push(OBJ_VAL(specialsDict));
    const char* specials[] = {
        "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<pad>", "<unk>", "<eos>"
    };
    int specCount = (int)(sizeof(specials) / sizeof(specials[0]));
    for (int i = 0; i < specCount; i++) {
        ObjString* s = copyString(specials[i], (int)strlen(specials[i]));
        push(OBJ_VAL(s));
        int id = idToTokenList->items.count;
        dictSet(vocabDict, OBJ_VAL(s), INT_VAL(id));
        listAppend(idToTokenList, OBJ_VAL(s));
        dictSet(specialsDict, OBJ_VAL(s), INT_VAL(id));
        pop();
    }

    ObjList* mergesList = newList();
    push(OBJ_VAL(mergesList));

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "type", OBJ_VAL(copyString("BpeTokenizer", 12)));
    dictSetByCString(d, "vocab", OBJ_VAL(vocabDict));
    dictSetByCString(d, "id_to_token", OBJ_VAL(idToTokenList));
    dictSetByCString(d, "merges", OBJ_VAL(mergesList));
    dictSetByCString(d, "special_tokens", OBJ_VAL(specialsDict));
    dictSetByCString(d, "vocab_size", INT_VAL(idToTokenList->items.count));

    pop(); // d
    pop(); // mergesList
    pop(); // specialsDict
    pop(); // idToTokenList
    pop(); // vocabDict
    return OBJ_VAL(d);
}

// Native BPE encode: string -> ObjTensor* [N] of token IDs
static Value bpeEncodeText(ObjDict* tokDict, const char* text, int textLen) {
    Value vocabVal, idListVal, specVal;
    if (!dictGetByCString(tokDict, "vocab", &vocabVal) || !IS_DICT(vocabVal) ||
        !dictGetByCString(tokDict, "id_to_token", &idListVal) || !IS_LIST(idListVal)) {
        return NONE_VAL;
    }
    ObjDict* vocab = AS_DICT(vocabVal);
    ObjDict* specials = (dictGetByCString(tokDict, "special_tokens", &specVal) && IS_DICT(specVal)) ? AS_DICT(specVal) : NULL;

    int maxTokens = textLen * 2 + 16;
    int64_t* tokenBuf = (int64_t*)malloc(maxTokens * sizeof(int64_t));
    if (tokenBuf == NULL) return NONE_VAL;

    int tokenCount = 0;
    int cursor = 0;

    while (cursor < textLen) {
        // 1. Check special tokens first
        bool matchedSpecial = false;
        if (specials != NULL) {
            for (int i = 0; i < specials->capacity; i++) {
                DictEntry* e = &specials->entries[i];
                if (e->isOccupied && !e->isTombstone && IS_STRING(e->key)) {
                    ObjString* sKey = AS_STRING(e->key);
                    if (cursor + sKey->length <= textLen &&
                        memcmp(text + cursor, sKey->chars, sKey->length) == 0) {
                        tokenBuf[tokenCount++] = (int64_t)AS_NUMBER(e->value);
                        cursor += sKey->length;
                        matchedSpecial = true;
                        break;
                    }
                }
            }
        }
        if (matchedSpecial) continue;

        // 2. Greedy longest match in vocabulary
        int bestLen = 0;
        int64_t bestId = -1;
        int maxLookahead = 32;
        if (cursor + maxLookahead > textLen) maxLookahead = textLen - cursor;

        for (int l = maxLookahead; l >= 1; l--) {
            uint32_t h = hashString(text + cursor, l);
            ObjString* interned = tableFindString(&vm.strings, text + cursor, l, h);
            if (interned == NULL) {
                // If substring was never interned, it cannot exist in vocabulary dict
                continue;
            }
            Value idVal;
            if (dictGet(vocab, OBJ_VAL(interned), &idVal) && IS_NUMBER(idVal)) {
                bestLen = l;
                bestId = (int64_t)AS_NUMBER(idVal);
                break;
            }
        }

        if (bestLen > 0 && bestId >= 0) {
            tokenBuf[tokenCount++] = bestId;
            cursor += bestLen;
        } else {
            // Byte fallback
            uint8_t byteVal = (uint8_t)text[cursor];
            char bBuf[8];
            if (byteVal >= 32 && byteVal <= 126 && byteVal != ' ' && byteVal != '\\') {
                bBuf[0] = (char)byteVal;
                bBuf[1] = '\0';
            } else {
                snprintf(bBuf, sizeof(bBuf), "<0x%02X>", byteVal);
            }
            Value bIdVal;
            ObjString* bStr = copyString(bBuf, (int)strlen(bBuf));
            push(OBJ_VAL(bStr));
            if (dictGet(vocab, OBJ_VAL(bStr), &bIdVal) && IS_NUMBER(bIdVal)) {
                tokenBuf[tokenCount++] = (int64_t)AS_NUMBER(bIdVal);
            } else {
                tokenBuf[tokenCount++] = (int64_t)byteVal;
            }
            pop();
            cursor++;
        }
    }

    int64_t shape[] = {tokenCount};
    ObjTensor* out = newTensor(1, shape);
    push(OBJ_VAL(out));
    for (int i = 0; i < tokenCount; i++) {
        out->data[i] = (double)tokenBuf[i];
    }
    free(tokenBuf);
    return pop();
}

// Native BPE decode: ObjTensor* or ObjList* -> ObjString*
static Value bpeDecodeTokens(ObjDict* tokDict, Value tokensVal) {
    Value idListVal;
    if (!dictGetByCString(tokDict, "id_to_token", &idListVal) || !IS_LIST(idListVal)) {
        return OBJ_VAL(copyString("", 0));
    }
    ObjList* idToToken = AS_LIST(idListVal);

    int count = 0;
    int64_t* ids = NULL;
    if (IS_TENSOR(tokensVal)) {
        ObjTensor* t = AS_TENSOR(tokensVal);
        count = (int)t->totalElements;
        ids = (int64_t*)malloc(count * sizeof(int64_t));
        if (ids) {
            for (int i = 0; i < count; i++) ids[i] = (int64_t)t->data[i];
        }
    } else if (IS_LIST(tokensVal)) {
        ObjList* l = AS_LIST(tokensVal);
        count = l->items.count;
        ids = (int64_t*)malloc(count * sizeof(int64_t));
        if (ids) {
            for (int i = 0; i < count; i++) {
                ids[i] = IS_NUMBER(l->items.values[i]) ? (int64_t)AS_NUMBER(l->items.values[i]) : 0;
            }
        }
    }

    if (ids == NULL || count <= 0) {
        if (ids) free(ids);
        return OBJ_VAL(copyString("", 0));
    }

    size_t cap = count * 16 + 64;
    char* buf = (char*)malloc(cap);
    if (!buf) {
        free(ids);
        return OBJ_VAL(copyString("", 0));
    }
    size_t len = 0;
    buf[0] = '\0';

    for (int i = 0; i < count; i++) {
        int64_t id = ids[i];
        const char* piece = NULL;
        int pieceLen = 0;
        if (id >= 0 && id < idToToken->items.count && IS_STRING(idToToken->items.values[id])) {
            ObjString* s = AS_STRING(idToToken->items.values[id]);
            // Check byte hex token <0xXX>
            if (s->length == 6 && s->chars[0] == '<' && s->chars[1] == '0' && s->chars[2] == 'x' && s->chars[5] == '>') {
                char hex[3] = {s->chars[3], s->chars[4], '\0'};
                char byteChar = (char)strtol(hex, NULL, 16);
                if (len + 1 >= cap) {
                    cap *= 2;
                    buf = (char*)realloc(buf, cap);
                }
                buf[len++] = byteChar;
                buf[len] = '\0';
                continue;
            }
            piece = s->chars;
            pieceLen = s->length;
        } else if (id >= 0 && id < 256) {
            char bChar = (char)id;
            if (len + 1 >= cap) {
                cap *= 2;
                buf = (char*)realloc(buf, cap);
            }
            buf[len++] = bChar;
            buf[len] = '\0';
            continue;
        }

        if (piece && pieceLen > 0) {
            if (len + pieceLen + 1 >= cap) {
                cap = (cap * 2) + pieceLen;
                buf = (char*)realloc(buf, cap);
            }
            memcpy(buf + len, piece, pieceLen);
            len += pieceLen;
            buf[len] = '\0';
        }
    }

    free(ids);
    ObjString* result = copyString(buf, (int)len);
    free(buf);
    return OBJ_VAL(result);
}

// Tokenizer method dispatch: encode, decode, vocab_size, token_to_id, id_to_token
bool tokenizerDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult) {
    if (!IS_DICT(receiver)) return false;
    ObjDict* d = AS_DICT(receiver);
    Value typeVal;
    if (!dictGetByCString(d, "type", &typeVal) || !IS_STRING(typeVal) ||
        strcmp(AS_CSTRING(typeVal), "BpeTokenizer") != 0) {
        return false;
    }

    if (strcmp(methodName, "encode") == 0) {
        if (argCount < 1 || !IS_STRING(args[0])) {
            runtimeError("tokenizer.encode(text) requires a string argument.");
            return false;
        }
        ObjString* s = AS_STRING(args[0]);
        *outResult = bpeEncodeText(d, s->chars, s->length);
        return true;
    }

    if (strcmp(methodName, "decode") == 0) {
        if (argCount < 1) {
            runtimeError("tokenizer.decode(tokens) requires tensor or list of tokens.");
            return false;
        }
        *outResult = bpeDecodeTokens(d, args[0]);
        return true;
    }

    if (strcmp(methodName, "vocab_size") == 0) {
        Value vsVal;
        *outResult = (dictGetByCString(d, "vocab_size", &vsVal)) ? vsVal : INT_VAL(0);
        return true;
    }

    if (strcmp(methodName, "token_to_id") == 0) {
        if (argCount < 1 || !IS_STRING(args[0])) {
            *outResult = INT_VAL(-1);
            return true;
        }
        Value vocabVal, idVal;
        if (dictGetByCString(d, "vocab", &vocabVal) && IS_DICT(vocabVal)) {
            if (dictGet(AS_DICT(vocabVal), args[0], &idVal) && IS_NUMBER(idVal)) {
                *outResult = idVal;
                return true;
            }
        }
        *outResult = INT_VAL(-1);
        return true;
    }

    if (strcmp(methodName, "id_to_token") == 0) {
        if (argCount < 1 || !IS_NUMBER(args[0])) {
            *outResult = NONE_VAL;
            return true;
        }
        int idx = (int)AS_NUMBER(args[0]);
        Value idListVal;
        if (dictGetByCString(d, "id_to_token", &idListVal) && IS_LIST(idListVal)) {
            ObjList* l = AS_LIST(idListVal);
            if (idx >= 0 && idx < l->items.count) {
                *outResult = l->items.values[idx];
                return true;
            }
        }
        *outResult = NONE_VAL;
        return true;
    }

    return false;
}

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
    tableSet(&torchMod->globals, copyString("generation", 10), OBJ_VAL(genMod));
}
