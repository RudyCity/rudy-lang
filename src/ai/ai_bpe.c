// =============================================================================
// ai_bpe.c — Fast Native Byte-Pair Encoding (BPE) Tokenizer with Rank Merges
// Rudy Programming Language (RudyLang)
// =============================================================================

#include "rudy/ai/ai_bpe.h"
#include "rudy/ai/torch.h"
#include "rudy/core/memory.h"
#include "rudy/core/table.h"
#include "rudy/runtime/vm.h"
#include "rudy/core/exceptions.h"
#include "rudy/core/diagnostic.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <stdint.h>
#include <ctype.h>

#define BPE_MAX_SYMBOLS_PER_CHUNK 256

typedef struct {
    int start;
    int len;
} BpeSymbol;

// =============================================================================
// 1. Tokenizer Instantiation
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
        int maxId = -1;
        for (int i = 0; i < srcVocab->capacity; i++) {
            DictEntry* e = &srcVocab->entries[i];
            if (e->isOccupied && !e->isTombstone && IS_STRING(e->key) && IS_NUMBER(e->value)) {
                int id = (int)AS_NUMBER(e->value);
                if (id > maxId) maxId = id;
            }
        }
        for (int i = 0; i <= maxId; i++) {
            listAppend(idToTokenList, NONE_VAL);
        }
        for (int i = 0; i < srcVocab->capacity; i++) {
            DictEntry* e = &srcVocab->entries[i];
            if (e->isOccupied && !e->isTombstone && IS_STRING(e->key) && IS_NUMBER(e->value)) {
                dictSet(vocabDict, e->key, e->value);
                int id = (int)AS_NUMBER(e->value);
                if (id >= 0 && id <= maxId) {
                    idToTokenList->items.values[id] = e->key;
                }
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
    ObjDict* mergesMap = newDict();
    push(OBJ_VAL(mergesMap));

    if (argCount >= 2) {
        if (IS_LIST(args[1])) {
            ObjList* srcMerges = AS_LIST(args[1]);
            for (int i = 0; i < srcMerges->items.count; i++) {
                Value mVal = srcMerges->items.values[i];
                if (IS_STRING(mVal)) {
                    listAppend(mergesList, mVal);
                    dictSet(mergesMap, mVal, INT_VAL(i));
                }
            }
        } else if (IS_DICT(args[1])) {
            ObjDict* srcDict = AS_DICT(args[1]);
            for (int i = 0; i < srcDict->capacity; i++) {
                DictEntry* e = &srcDict->entries[i];
                if (e->isOccupied && !e->isTombstone && IS_STRING(e->key) && IS_NUMBER(e->value)) {
                    dictSet(mergesMap, e->key, e->value);
                    listAppend(mergesList, e->key);
                }
            }
        } else if (IS_STRING(args[1])) {
            // Direct filepath to merges.txt
            const char* filePath = AS_CSTRING(args[1]);
            FILE* f = fopen(filePath, "r");
            if (f != NULL) {
                char line[512];
                int rank = 0;
                while (fgets(line, sizeof(line), f)) {
                    int llen = (int)strlen(line);
                    while (llen > 0 && (line[llen - 1] == '\r' || line[llen - 1] == '\n')) {
                        line[--llen] = '\0';
                    }
                    if (llen == 0 || line[0] == '#') continue;
                    if (strchr(line, ' ') != NULL) {
                        ObjString* s = copyString(line, llen);
                        push(OBJ_VAL(s));
                        dictSet(mergesMap, OBJ_VAL(s), INT_VAL(rank++));
                        listAppend(mergesList, OBJ_VAL(s));
                        pop();
                    }
                }
                fclose(f);
            }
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
    dictSetByCString(d, "merges_map", OBJ_VAL(mergesMap));
    dictSetByCString(d, "special_tokens", OBJ_VAL(specialsDict));
    dictSetByCString(d, "vocab_size", INT_VAL(idToTokenList->items.count));

    pop(); // d
    pop(); // specialsDict
    pop(); // mergesMap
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
    ObjDict* mergesMap = newDict();
    push(OBJ_VAL(mergesMap));

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "type", OBJ_VAL(copyString("BpeTokenizer", 12)));
    dictSetByCString(d, "vocab", OBJ_VAL(vocabDict));
    dictSetByCString(d, "id_to_token", OBJ_VAL(idToTokenList));
    dictSetByCString(d, "merges", OBJ_VAL(mergesList));
    dictSetByCString(d, "merges_map", OBJ_VAL(mergesMap));
    dictSetByCString(d, "special_tokens", OBJ_VAL(specialsDict));
    dictSetByCString(d, "vocab_size", INT_VAL(idToTokenList->items.count));

    pop(); // d
    pop(); // mergesMap
    pop(); // mergesList
    pop(); // specialsDict
    pop(); // idToTokenList
    pop(); // vocabDict
    return OBJ_VAL(d);
}

// =============================================================================
// 2. Rank-Priority BPE Tokenization
// =============================================================================

static inline bool isBpeWhitespaceMarker(unsigned char c0, unsigned char c1) {
    if (c0 == 0xC4) {
        return (c1 == 0xA0 || c1 == 0x8A || c1 == 0x89 || c1 == 0x8D);
    }
    return false;
}

static void bpeEncodeChunkRankBased(const char* chunk, int chunkLen,
                                    ObjDict* vocab, ObjDict* mergesMap,
                                    int64_t* tokenBuf, int* pTokenCount, int maxTokens) {
    if (chunkLen <= 0 || *pTokenCount >= maxTokens) return;

    BpeSymbol symbols[BPE_MAX_SYMBOLS_PER_CHUNK];
    int numSymbols = 0;

    int idx = 0;
    while (idx < chunkLen && numSymbols < BPE_MAX_SYMBOLS_PER_CHUNK) {
        unsigned char c = (unsigned char)chunk[idx];
        int charLen = 1;
        if ((c & 0xE0) == 0xC0) charLen = 2;
        else if ((c & 0xF0) == 0xE0) charLen = 3;
        else if ((c & 0xF8) == 0xF0) charLen = 4;
        if (idx + charLen > chunkLen) charLen = chunkLen - idx;

        symbols[numSymbols].start = idx;
        symbols[numSymbols].len = charLen;
        numSymbols++;
        idx += charLen;
    }

    char pairBuf[512];

    while (numSymbols > 1) {
        int bestIdx = -1;
        int bestRank = INT32_MAX;

        for (int j = 0; j < numSymbols - 1; j++) {
            int l1 = symbols[j].len;
            int l2 = symbols[j + 1].len;
            if (l1 + 1 + l2 < (int)sizeof(pairBuf)) {
                memcpy(pairBuf, chunk + symbols[j].start, l1);
                pairBuf[l1] = ' ';
                memcpy(pairBuf + l1 + 1, chunk + symbols[j + 1].start, l2);
                int pairLen = l1 + 1 + l2;

                uint32_t h = hashString(pairBuf, pairLen);
                ObjString* interned = tableFindString(&vm.strings, pairBuf, pairLen, h);
                if (interned != NULL) {
                    Value rankVal;
                    if (dictGet(mergesMap, OBJ_VAL(interned), &rankVal) && IS_NUMBER(rankVal)) {
                        int rank = (int)AS_NUMBER(rankVal);
                        if (rank < bestRank) {
                            bestRank = rank;
                            bestIdx = j;
                        }
                    }
                }
            }
        }

        if (bestIdx < 0) break;

        symbols[bestIdx].len += symbols[bestIdx + 1].len;
        for (int j = bestIdx + 1; j < numSymbols - 1; j++) {
            symbols[j] = symbols[j + 1];
        }
        numSymbols--;
    }

    for (int j = 0; j < numSymbols && *pTokenCount < maxTokens; j++) {
        int slen = symbols[j].len;
        const char* sptr = chunk + symbols[j].start;
        uint32_t sh = hashString(sptr, slen);
        ObjString* sintern = tableFindString(&vm.strings, sptr, slen, sh);
        Value idVal;
        if (sintern != NULL && dictGet(vocab, OBJ_VAL(sintern), &idVal) && IS_NUMBER(idVal)) {
            tokenBuf[(*pTokenCount)++] = (int64_t)AS_NUMBER(idVal);
        } else {
            for (int b = 0; b < slen && *pTokenCount < maxTokens; b++) {
                uint8_t byteVal = (uint8_t)sptr[b];
                char bBuf[8];
                snprintf(bBuf, sizeof(bBuf), "<0x%02X>", byteVal);
                uint32_t bh = hashString(bBuf, (int)strlen(bBuf));
                ObjString* bintern = tableFindString(&vm.strings, bBuf, (int)strlen(bBuf), bh);
                Value bIdVal;
                if (bintern != NULL && dictGet(vocab, OBJ_VAL(bintern), &bIdVal) && IS_NUMBER(bIdVal)) {
                    tokenBuf[(*pTokenCount)++] = (int64_t)AS_NUMBER(bIdVal);
                } else {
                    tokenBuf[(*pTokenCount)++] = (int64_t)byteVal;
                }
            }
        }
    }
}

static Value bpeEncodeRankBased(const char* text, int textLen,
                                ObjDict* vocab, ObjDict* specials, ObjDict* mergesMap) {
    int maxTokens = textLen * 4 + 64;
    int64_t* tokenBuf = (int64_t*)malloc(maxTokens * sizeof(int64_t));
    if (tokenBuf == NULL) return NONE_VAL;

    int tokenCount = 0;
    int cursor = 0;

    while (cursor < textLen && tokenCount < maxTokens) {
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

        int segStart = cursor;
        while (cursor < textLen) {
            bool isNextSpecial = false;
            if (specials != NULL) {
                for (int i = 0; i < specials->capacity; i++) {
                    DictEntry* e = &specials->entries[i];
                    if (e->isOccupied && !e->isTombstone && IS_STRING(e->key)) {
                        ObjString* sKey = AS_STRING(e->key);
                        if (cursor + sKey->length <= textLen &&
                            memcmp(text + cursor, sKey->chars, sKey->length) == 0) {
                            isNextSpecial = true;
                            break;
                        }
                    }
                }
            }
            if (isNextSpecial) break;
            cursor++;
        }

        int segLen = cursor - segStart;
        if (segLen <= 0) continue;

        // Convert ASCII whitespace to BPE unicode characters
        char* bpeBuf = (char*)malloc(segLen * 2 + 1);
        if (!bpeBuf) continue;
        int bpeLen = 0;
        for (int i = 0; i < segLen; i++) {
            unsigned char c = (unsigned char)text[segStart + i];
            if (c == ' ') {
                bpeBuf[bpeLen++] = '\xC4'; bpeBuf[bpeLen++] = '\xA0';
            } else if (c == '\n') {
                bpeBuf[bpeLen++] = '\xC4'; bpeBuf[bpeLen++] = '\x8A';
            } else if (c == '\t') {
                bpeBuf[bpeLen++] = '\xC4'; bpeBuf[bpeLen++] = '\x89';
            } else if (c == '\r') {
                bpeBuf[bpeLen++] = '\xC4'; bpeBuf[bpeLen++] = '\x8D';
            } else {
                bpeBuf[bpeLen++] = (char)c;
            }
        }
        bpeBuf[bpeLen] = '\0';

        // Pre-tokenization: split bpeBuf into word chunks
        int cIdx = 0;
        while (cIdx < bpeLen && tokenCount < maxTokens) {
            int chunkStart = cIdx;
            unsigned char c0 = (unsigned char)bpeBuf[cIdx];
            unsigned char c1 = (cIdx + 1 < bpeLen) ? (unsigned char)bpeBuf[cIdx + 1] : 0;

            if (isBpeWhitespaceMarker(c0, c1)) {
                cIdx += 2;
                while (cIdx < bpeLen) {
                    unsigned char n0 = (unsigned char)bpeBuf[cIdx];
                    unsigned char n1 = (cIdx + 1 < bpeLen) ? (unsigned char)bpeBuf[cIdx + 1] : 0;
                    if (isBpeWhitespaceMarker(n0, n1)) break;
                    if (ispunct(n0)) break;
                    cIdx++;
                }
            } else if (ispunct(c0)) {
                while (cIdx < bpeLen && ispunct((unsigned char)bpeBuf[cIdx])) {
                    cIdx++;
                }
            } else {
                while (cIdx < bpeLen) {
                    unsigned char n0 = (unsigned char)bpeBuf[cIdx];
                    unsigned char n1 = (cIdx + 1 < bpeLen) ? (unsigned char)bpeBuf[cIdx + 1] : 0;
                    if (isBpeWhitespaceMarker(n0, n1)) break;
                    if (ispunct(n0)) break;
                    cIdx++;
                }
            }

            int chunkLen = cIdx - chunkStart;
            bpeEncodeChunkRankBased(bpeBuf + chunkStart, chunkLen,
                                    vocab, mergesMap, tokenBuf, &tokenCount, maxTokens);
        }

        free(bpeBuf);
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

// Fallback: greedy longest-match when no merges are provided
static Value bpeEncodeGreedy(const char* text, int textLen,
                             ObjDict* vocab, ObjDict* specials) {
    int maxTokens = textLen * 2 + 16;
    int64_t* tokenBuf = (int64_t*)malloc(maxTokens * sizeof(int64_t));
    if (tokenBuf == NULL) return NONE_VAL;

    int tokenCount = 0;
    int cursor = 0;

    while (cursor < textLen) {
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

        int bestLen = 0;
        int64_t bestId = -1;
        int maxLookahead = 32;
        if (cursor + maxLookahead > textLen) maxLookahead = textLen - cursor;

        for (int l = maxLookahead; l >= 1; l--) {
            uint32_t h = hashString(text + cursor, l);
            ObjString* interned = tableFindString(&vm.strings, text + cursor, l, h);
            if (interned == NULL) continue;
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

Value bpeEncodeText(ObjDict* tokDict, const char* text, int textLen) {
    Value vocabVal, idListVal, specVal, mergesMapVal;
    if (!dictGetByCString(tokDict, "vocab", &vocabVal) || !IS_DICT(vocabVal) ||
        !dictGetByCString(tokDict, "id_to_token", &idListVal) || !IS_LIST(idListVal)) {
        return NONE_VAL;
    }
    ObjDict* vocab = AS_DICT(vocabVal);
    ObjDict* specials = (dictGetByCString(tokDict, "special_tokens", &specVal) && IS_DICT(specVal)) ? AS_DICT(specVal) : NULL;
    ObjDict* mergesMap = (dictGetByCString(tokDict, "merges_map", &mergesMapVal) && IS_DICT(mergesMapVal)) ? AS_DICT(mergesMapVal) : NULL;

    if (mergesMap != NULL && mergesMap->count > 0) {
        return bpeEncodeRankBased(text, textLen, vocab, specials, mergesMap);
    }
    return bpeEncodeGreedy(text, textLen, vocab, specials);
}

// =============================================================================
// 3. Native BPE Decode
// =============================================================================

Value bpeDecodeTokens(ObjDict* tokDict, Value tokensVal) {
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

    size_t cap = (size_t)count * 32 + 64;
    char* buf = (char*)malloc(cap);
    if (!buf) {
        free(ids);
        return OBJ_VAL(copyString("", 0));
    }
    size_t len = 0;
    buf[0] = '\0';

    for (int i = 0; i < count; i++) {
        int64_t id = ids[i];
        if (id >= 0 && id < idToToken->items.count && IS_STRING(idToToken->items.values[id])) {
            ObjString* s = AS_STRING(idToToken->items.values[id]);
            if (s->length == 6 && s->chars[0] == '<' && s->chars[1] == '0' && s->chars[2] == 'x' && s->chars[5] == '>') {
                char hex[3] = {s->chars[3], s->chars[4], '\0'};
                char byteChar = (char)strtol(hex, NULL, 16);
                if (len + 2 >= cap) {
                    cap = cap * 2 + 16;
                    buf = (char*)realloc(buf, cap);
                }
                buf[len++] = byteChar;
                buf[len] = '\0';
            } else {
                size_t plen = (size_t)s->length;
                if (len + plen + 16 >= cap) {
                    cap = (cap * 2) + plen + 32;
                    buf = (char*)realloc(buf, cap);
                }
                for (size_t p = 0; p < plen; p++) {
                    unsigned char c0 = (unsigned char)s->chars[p];
                    if (c0 == 0xC4 && p + 1 < plen) {
                        unsigned char c1 = (unsigned char)s->chars[p + 1];
                        if (c1 == 0xA0) { buf[len++] = ' ';  p++; continue; }
                        if (c1 == 0x8A) { buf[len++] = '\n'; p++; continue; }
                        if (c1 == 0x89) { buf[len++] = '\t'; p++; continue; }
                        if (c1 == 0x8D) { buf[len++] = '\r'; p++; continue; }
                    }
                    buf[len++] = (char)c0;
                }
                buf[len] = '\0';
            }
        } else if (id >= 0 && id < 256) {
            if (len + 2 >= cap) {
                cap = cap * 2 + 16;
                buf = (char*)realloc(buf, cap);
            }
            buf[len++] = (char)id;
            buf[len] = '\0';
        }
    }

    // Post-decode cleanup: normalize any unmerged byte-level markers (Ġ, Ċ, ĉ, č)
    size_t writeIdx = 0;
    for (size_t r = 0; r < len; r++) {
        if ((unsigned char)buf[r] == 0xC4 && r + 1 < len) {
            unsigned char c1 = (unsigned char)buf[r + 1];
            if (c1 == 0xA0) { buf[writeIdx++] = ' ';  r++; continue; }
            if (c1 == 0x8A) { buf[writeIdx++] = '\n'; r++; continue; }
            if (c1 == 0x89) { buf[writeIdx++] = '\t'; r++; continue; }
            if (c1 == 0x8D) { buf[writeIdx++] = '\r'; r++; continue; }
        }
        buf[writeIdx++] = buf[r];
    }
    buf[writeIdx] = '\0';
    len = writeIdx;

    free(ids);
    ObjString* res = copyString(buf, (int)len);
    free(buf);
    return OBJ_VAL(res);
}

// =============================================================================
// 4. Tokenizer Object Method Dispatch
// =============================================================================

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
