#include "rudy/ai/ai_rmdl_engine.h"
#include "rudy/ai/ai_rmdl_vocab.h"
#include "rudy/ai/ai_pure_engine.h"
#include "rudy/ai/ai_generation.h"
#include "rudy/ai/ai_bpe.h"
#include "rudy/core/memory.h"
#include "rudy/core/object.h"
#include "rudy/core/table.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Maximum thinking tokens allowed before forcing end-of-think.
 * This prevents thinking models from exhausting context in the think phase. */
#define THINK_TOKEN_BUDGET 1536
/* Maximum output (non-thinking) tokens. Raised from 512 to 2048. */
#define MAX_OUTPUT_TOKENS_CAP 2048
/* Sequence buffer: prompt(<=256) + think(<=1536) + output(<=2048) + margin */
#define SEQ_BUF_SIZE 4096

static char* normalizeThinkingOutput(const char* decStr) {
    if (!decStr) return NULL;

    const char* startTag = strstr(decStr, "<think>");
    int startTagLen = 7;
    if (!startTag) {
        startTag = strstr(decStr, "[Start thinking]");
        if (startTag) startTagLen = 16;
    }

    const char* endTag = strstr(decStr, "</think>");
    int endTagLen = 8;
    if (!endTag) {
        endTag = strstr(decStr, "[End thinking]");
        if (endTag) endTagLen = 14;
    }

    /* Heuristic boundary if no closing tag found, but has startTag and concludes */
    if (!endTag && startTag) {
        const char* p = startTag + startTagLen;
        const char* markers[] = {"\n\nAnswer:", "\nAnswer:", "\n\nTherefore,", "\nTherefore,", "\n\nResult:", "\nResult:"};
        for (int m = 0; m < 6; m++) {
            const char* f = strstr(p, markers[m]);
            if (f && (endTag == NULL || f < endTag)) {
                endTag = f;
                endTagLen = 0; /* The answer starts directly at marker */
            }
        }
    }

    if (endTag != NULL) {
        const char* thinkStart = startTag ? (startTag + startTagLen) : decStr;
        const char* thinkEnd = endTag;

        /* Skip leading whitespace in thinkStart */
        while (thinkStart < thinkEnd && (*thinkStart == '\n' || *thinkStart == '\r' || *thinkStart == ' ')) {
            thinkStart++;
        }
        /* If thinkStart starts with redundant <think> or [Start thinking], skip it */
        if (strncmp(thinkStart, "<think>", 7) == 0) thinkStart += 7;
        else if (strncmp(thinkStart, "[Start thinking]", 16) == 0) thinkStart += 16;
        while (thinkStart < thinkEnd && (*thinkStart == '\n' || *thinkStart == '\r' || *thinkStart == ' ')) {
            thinkStart++;
        }

        /* Trim trailing whitespace in thinkEnd */
        while (thinkEnd > thinkStart && (*(thinkEnd - 1) == '\n' || *(thinkEnd - 1) == '\r' || *(thinkEnd - 1) == ' ')) {
            thinkEnd--;
        }

        const char* ansStart = endTag + endTagLen;
        while (*ansStart == '\n' || *ansStart == '\r' || *ansStart == ' ') {
            ansStart++;
        }

        int thinkLen = (int)(thinkEnd - thinkStart);
        if (thinkLen > 0) {
            size_t totalAlloc = thinkLen + strlen(ansStart) + 32;
            char* out = (char*)malloc(totalAlloc);
            if (out) {
                if (strlen(ansStart) > 0) {
                    snprintf(out, totalAlloc, "<think>\n%.*s\n</think>\n\n%s", thinkLen, thinkStart, ansStart);
                } else {
                    snprintf(out, totalAlloc, "<think>\n%.*s\n</think>", thinkLen, thinkStart);
                }
                return out;
            }
        }
    } else if (startTag != NULL) {
        /* Only startTag found (cut off before closing) */
        const char* thinkStart = startTag + startTagLen;
        while (*thinkStart == '\n' || *thinkStart == '\r' || *thinkStart == ' ') thinkStart++;
        size_t totalAlloc = strlen(thinkStart) + 32;
        char* out = (char*)malloc(totalAlloc);
        if (out) {
            snprintf(out, totalAlloc, "<think>\n%s\n</think>", thinkStart);
            return out;
        }
    }

    /* No thinking block detected, return exact copy */
    char* out = (char*)malloc(strlen(decStr) + 1);
    if (out) strcpy(out, decStr);
    return out;
}

ObjString* rmdlTransformerGenerate(ObjDict* modelDict, const char* prompt, int maxTokens,
                                   double temp, double top_p, int top_k,
                                   ObjDict* tokDict, bool isChat) {
    (void)top_p;
    if (!prompt) prompt = "";
    /* Default raised 32->256, cap raised 512->2048 for thinking models. */
    if (maxTokens <= 0) maxTokens = 256;
    if (maxTokens > MAX_OUTPUT_TOKENS_CAP) maxTokens = MAX_OUTPUT_TOKENS_CAP;

    /* 1. Resolve or Create Context */
    RmdlTransformerContext* ctx = NULL;
    Value ctxVal;
    if (dictGetByCString(modelDict, "__rmdl_ctx__", &ctxVal) && IS_INT(ctxVal)) {
        ctx = (RmdlTransformerContext*)(uintptr_t)AS_INT(ctxVal);
    } else {
        ctx = rmdlTransformerCreate(modelDict, SEQ_BUF_SIZE);
        if (ctx != NULL) dictSetByCString(modelDict, "__rmdl_ctx__", INT_VAL((uintptr_t)ctx));
    }
    if (ctx == NULL) return rmdlAutoregressiveGeneratePure(modelDict, prompt, maxTokens, temp, top_p, top_k, tokDict, isChat);
    // Publish live GPU/CPU residency counters for CLI banners and torch introspection.
    dictSetByCString(modelDict, "gpu_tensors", INT_VAL(ctx->n_gpu_tensors));
    dictSetByCString(modelDict, "cpu_tensors", INT_VAL(ctx->n_cpu_tensors));

    /* 2. Adaptive Thinking Controller & Fast-Path Bypass */
    bool fastMode = false;
    Value fastVal;
    if (dictGetByCString(modelDict, "fast_path", &fastVal) && (IS_BOOL(fastVal) ? AS_BOOL(fastVal) : true)) fastMode = true;
    if (getenv("RUDY_FAST") != NULL || getenv("RUDY_FAST_PATH") != NULL) fastMode = true;

    /* Heuristic detection: simple greetings or direct question where thinking overhead is unnecessary */
    if (!fastMode && strlen(prompt) > 0 && strlen(prompt) < 40) {
        char lowerP[64];
        int pl = (int)strlen(prompt);
        if (pl < 63) {
            for (int i = 0; i < pl; i++) lowerP[i] = (prompt[i] >= 'A' && prompt[i] <= 'Z') ? (char)(prompt[i] + 32) : prompt[i];
            lowerP[pl] = '\0';
            if (strcmp(lowerP, "hi") == 0 || strcmp(lowerP, "hello") == 0 || strcmp(lowerP, "halo") == 0 ||
                strcmp(lowerP, "hai") == 0 || strstr(lowerP, "good morning") || strstr(lowerP, "selamat pagi") ||
                strstr(lowerP, "who are you") || strstr(lowerP, "siapa kamu")) {
                fastMode = true;
            }
        }
    }

    /* Tokenize prompt (with auto-ChatML wrapper for instruct models) */
    char* autoPrompt = NULL;
    const char* effectivePrompt = prompt;
    if (ctx->vocab != NULL && strstr(prompt, "<|im_start|>") == NULL && rmdlVocabLookup(ctx->vocab, "<|im_start|>", 12) >= 0) {
        size_t wrapLen = strlen(prompt) + 256;
        autoPrompt = (char*)malloc(wrapLen);
        if (autoPrompt) {
            if (fastMode) {
                snprintf(autoPrompt, wrapLen,
                         "<|im_start|>system\nYou are a helpful, accurate assistant. Answer directly and concisely.<|im_end|>\n"
                         "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n", prompt);
            } else {
                snprintf(autoPrompt, wrapLen,
                         "<|im_start|>system\nYou are a helpful, accurate assistant. Answer concisely in the same language as the user's question.<|im_end|>\n"
                         "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n", prompt);
            }
            effectivePrompt = autoPrompt;
        }
    }

    bool createdTok = false;
    /* Enlarged buffer. Old size 512 was exhausted by <think> blocks alone. */
    int64_t seq[SEQ_BUF_SIZE];
    int promptLen = 0;

    if (ctx->vocab != NULL) {
        promptLen = rmdlVocabEncode(ctx->vocab, effectivePrompt, seq, 256);
    } else {
        if (tokDict == NULL) {
            Value modelTok;
            if (dictGetByCString(modelDict, "tokenizer", &modelTok) && IS_DICT(modelTok)) {
                tokDict = AS_DICT(modelTok);
            } else {
                Value defTok = torchTokenizerDefaultNative(0, NULL);
                if (IS_DICT(defTok)) { tokDict = AS_DICT(defTok); push(defTok); createdTok = true; }
            }
        }

        Value encVal = (tokDict != NULL) ? bpeEncodeText(tokDict, effectivePrompt, (int)strlen(effectivePrompt)) : NONE_VAL;
        ObjTensor* inTokens = IS_TENSOR(encVal) ? AS_TENSOR(encVal) : NULL;

        if (inTokens != NULL && inTokens->totalElements > 0) {
            for (int64_t i = 0; i < inTokens->totalElements && promptLen < 256; i++) {
                seq[promptLen++] = (int64_t)inTokens->data[i];
            }
        }
    }

    if (autoPrompt) free(autoPrompt);

    if (promptLen <= 0) {
        seq[0] = (ctx->vocab && ctx->vocab->bos_id >= 0) ? ctx->vocab->bos_id : 1;
        promptLen = 1;
    }

    int nMatch = 0;
    if (ctx->prev_prompt_tokens != NULL && ctx->n_prev_prompt > 0) {
        int minCount = promptLen < ctx->n_prev_prompt ? promptLen : ctx->n_prev_prompt;
        while (nMatch < minCount && (int32_t)seq[nMatch] == ctx->prev_prompt_tokens[nMatch]) {
            nMatch++;
        }
    }
    if (nMatch == 0 && !isChat) {
        rmdlTransformerClearKV(ctx);
    }

    /* 3. Prefill Prompt Tokens (Reusing KV cache for first nMatch matching tokens) */
    for (int p = nMatch; p < promptLen; p++) {
        rmdlTransformerForwardToken(ctx, seq[p], p, (p == promptLen - 1) ? ctx->logits_buf : NULL);
    }

    /* Update Prefix Prompt Cache for subsequent conversational turns */
    if (promptLen > ctx->prev_prompt_cap) {
        int newCap = promptLen + 512;
        int32_t* newBuf = (int32_t*)realloc(ctx->prev_prompt_tokens, sizeof(int32_t) * newCap);
        if (newBuf) {
            ctx->prev_prompt_tokens = newBuf;
            ctx->prev_prompt_cap = newCap;
        }
    }
    if (ctx->prev_prompt_tokens && promptLen <= ctx->prev_prompt_cap) {
        for (int i = 0; i < promptLen; i++) ctx->prev_prompt_tokens[i] = (int32_t)seq[i];
        ctx->n_prev_prompt = promptLen;
    }

    int totalLen = promptLen;
    int generatedCount = 0; /* NON-thinking output tokens only */

    /* Thinking model support:
     * - inThinkBlock=true while decoding tokens inside <think>...</think>
     * - Thinking tokens count against thinkTokensUsed, NOT generatedCount
     * - maxTokens applies only to the actual response text after </think> */
    bool inThinkBlock = false;
    int thinkTokensUsed = 0;
    int thinkTokensBudget = fastMode ? 0 : THINK_TOKEN_BUDGET;
    int maxContextTokens = ctx->max_seq_len - 4;
    if (maxContextTokens > (SEQ_BUF_SIZE - 4)) maxContextTokens = SEQ_BUF_SIZE - 4;

    /* 4. Autoregressive Loop */
    while ((generatedCount < maxTokens || inThinkBlock) && totalLen < maxContextTokens) {
        /* Safety: bail from think mode if budget exhausted, gracefully injecting close tag */
        if (inThinkBlock && thinkTokensUsed >= thinkTokensBudget) {
            inThinkBlock = false;
            if (ctx->vocab != NULL) {
                int64_t closeId = rmdlVocabLookup(ctx->vocab, "</think>", 8);
                if (closeId >= 0 && totalLen < maxContextTokens) {
                    seq[totalLen++] = closeId;
                    rmdlTransformerForwardToken(ctx, closeId, totalLen - 1, ctx->logits_buf);
                }
            }
        }

        int64_t vocabSize = ctx->vocab_size;
        float* logits = ctx->logits_buf;

        /* Repetition penalty (1.15) over last 64 tokens */
        int startP = promptLen;
        if (totalLen - 64 > startP) startP = totalLen - 64;
        for (int p = startP; p < totalLen; p++) {
            int64_t pastId = seq[p];
            if (pastId >= 0 && pastId < vocabSize) {
                logits[pastId] = (logits[pastId] > 0.0f) ? (logits[pastId] / 1.15f) : (logits[pastId] * 1.15f);
            }
        }

        int k = (top_k > 0 && top_k <= 128) ? top_k : 40;
        int64_t topIdx[128];
        float topVal[128];
        for (int r = 0; r < k; r++) { topVal[r] = -1e30f; topIdx[r] = 0; }

        for (int64_t i = 0; i < vocabSize; i++) {
            float v = logits[i];
            if (v > topVal[k - 1]) {
                int r = k - 1;
                while (r > 0 && v > topVal[r - 1]) {
                    topVal[r] = topVal[r - 1];
                    topIdx[r] = topIdx[r - 1];
                    r--;
                }
                topVal[r] = v;
                topIdx[r] = i;
            }
        }

        int64_t nextId = topIdx[0];
        if (temp > 0.01) {
            float maxL = topVal[0];
            float sumExp = 0.0f;
            float probs[128];
            for (int r = 0; r < k; r++) {
                probs[r] = expf((topVal[r] - maxL) / (float)temp);
                sumExp += probs[r];
            }

            float invSum = (sumExp > 0.0f) ? (1.0f / sumExp) : 1.0f;
            for (int r = 0; r < k; r++) probs[r] *= invSum;

            int candCount = k;
            if (top_p > 0.0 && top_p < 1.0) {
                float cum_p = 0.0f;
                for (int r = 0; r < k; r++) {
                    cum_p += probs[r];
                    if (cum_p >= (float)top_p) { candCount = r + 1; break; }
                }
            }

            float sumCand = 0.0f;
            for (int r = 0; r < candCount; r++) sumCand += probs[r];

            float rnd = ((float)rand() / (float)RAND_MAX) * sumCand;
            float cum = 0.0f;
            nextId = topIdx[0];
            for (int r = 0; r < candCount; r++) {
                cum += probs[r];
                if (cum >= rnd) { nextId = topIdx[r]; break; }
            }
        }

        if (getenv("RUDY_DEBUG_INFERENCE") != NULL) {
            const char* piece = (ctx->vocab && nextId >= 0 && nextId < ctx->vocab->count)
                                ? ctx->vocab->id_to_token[nextId] : "";
            fprintf(stderr, "[STEP out=%d think=%d] nextId=%lld ('%s')",
                    generatedCount, thinkTokensUsed, (long long)nextId, piece);
            for (int r = 0; r < 3; r++) {
                int64_t tid = topIdx[r];
                const char* tp = (ctx->vocab && tid >= 0 && tid < ctx->vocab->count) ? ctx->vocab->id_to_token[tid] : "";
                fprintf(stderr, " | #%d: %lld ('%s')=%.2f", r, (long long)tid, tp, topVal[r]);
            }
            fprintf(stderr, "\n");
        }

        /* Detect <think>/<\/think> boundaries from decoded token piece */
        if (ctx->vocab && nextId >= 0 && nextId < ctx->vocab->count && ctx->vocab->id_to_token[nextId] != NULL) {
            const char* piece = ctx->vocab->id_to_token[nextId];
            if (!inThinkBlock && (strstr(piece, "<think>") != NULL || strstr(piece, "[Start thinking]") != NULL)) {
                inThinkBlock = true;
            } else if (inThinkBlock) {
                bool isClose = (strstr(piece, "</think>") != NULL || strstr(piece, "[End thinking]") != NULL);
                if (!isClose && thinkTokensUsed >= 48) {
                    if (strstr(piece, "Answer:") != NULL || strstr(piece, "boxed") != NULL ||
                        strstr(piece, "Result:") != NULL) {
                        isClose = true;
                    }
                }
                if (isClose) {
                    inThinkBlock = false;
                    /* Charge closing token to thinking budget, then continue */
                    thinkTokensUsed++;
                    seq[totalLen++] = nextId;
                    rmdlTransformerForwardToken(ctx, nextId, totalLen - 1, ctx->logits_buf);
                    continue;
                }
            }
        }

        bool isEos = (ctx->vocab && nextId == ctx->vocab->eos_id) ||
                     nextId == 248044 || nextId == 248046 || nextId == 151643 || nextId == 151645;
        if (ctx->vocab && nextId >= 0 && nextId < ctx->vocab->count) {
            const char* p = ctx->vocab->id_to_token[nextId];
            if (p && (strcmp(p, "<|im_end|>") == 0 || strcmp(p, "<|endoftext|>") == 0 ||
                      strcmp(p, "</s>") == 0 || strcmp(p, "<|im_start|>") == 0)) {
                isEos = true;
            }
        }
        if (tokDict != NULL && !isEos) {
            Value specVal, eosId;
            if (dictGetByCString(tokDict, "special_tokens", &specVal) && IS_DICT(specVal)) {
                ObjDict* sd = AS_DICT(specVal);
                if ((dictGetByCString(sd, "<|im_end|>", &eosId) && IS_INT(eosId) && AS_INT(eosId) == nextId) ||
                    (dictGetByCString(sd, "</s>", &eosId) && IS_INT(eosId) && AS_INT(eosId) == nextId) ||
                    (dictGetByCString(sd, "<eos>", &eosId) && IS_INT(eosId) && AS_INT(eosId) == nextId)) isEos = true;
            }
        }
        if (isEos) {
            if (generatedCount == 0 && !inThinkBlock) {
                for (int r = 0; r < k; r++) {
                    int64_t cand = topIdx[r];
                    if (cand != nextId && cand != 248044 && cand != 248046 && cand != 151643) {
                        nextId = cand; isEos = false; break;
                    }
                }
            }
            if (isEos) break;
        }

        seq[totalLen] = nextId;
        totalLen++;

        /* Thinking tokens do not count toward the user-facing output quota */
        if (inThinkBlock) {
            thinkTokensUsed++;
        } else {
            generatedCount++;
        }

        rmdlTransformerForwardToken(ctx, nextId, totalLen - 1, ctx->logits_buf);
    }

    /* 5. Detokenize (decode all tokens: thinking + output) */
    int totalGenerated = totalLen - promptLen;
    ObjString* resultStr = NULL;
    if (totalGenerated > 0) {
        if (ctx->vocab != NULL) {
            char* decStr = rmdlVocabDecode(ctx->vocab, seq + promptLen, totalGenerated);
            if (decStr != NULL) {
                char* cleanStr = normalizeThinkingOutput(decStr);
                if (cleanStr != NULL) {
                    resultStr = copyString(cleanStr, (int)strlen(cleanStr));
                    free(cleanStr);
                } else {
                    resultStr = copyString(decStr, (int)strlen(decStr));
                }
                free(decStr);
            }
        } else if (tokDict != NULL) {
            int64_t gCnt = totalLen - promptLen, gShp[] = {gCnt};
            ObjTensor* gT = newTensor(1, gShp); push(OBJ_VAL(gT));
            for (int64_t i = 0; i < gCnt; i++) gT->data[i] = (double)seq[promptLen + i];
            Value decVal = bpeDecodeTokens(tokDict, OBJ_VAL(gT)); pop();
            if (IS_STRING(decVal)) resultStr = AS_STRING(decVal);
        }
    }

    if (resultStr == NULL || resultStr->length == 0) {
        char buf[256];
        snprintf(buf, sizeof(buf), "[Pure C11 Standalone Native RMDL Generated %d Tokens]: %s", generatedCount, prompt);
        resultStr = copyString(buf, (int)strlen(buf));
    }
    if (createdTok) pop();
    return resultStr;
}
