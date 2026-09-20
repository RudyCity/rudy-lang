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

#if defined(_WIN32)
#include <windows.h>
static double rmdl_now_ms(void) {
    static LARGE_INTEGER freq;
    static int init = 0;
    if (!init) { QueryPerformanceFrequency(&freq); init = 1; }
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart * 1000.0 / (double)freq.QuadPart;
}
#else
#include <time.h>
static double rmdl_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}
#endif

#if defined(__AVX2__) || defined(_M_AMD64) || defined(_M_X64)
#include <immintrin.h>
#define HAS_AVX2_SAMPLING 1
#endif

static inline int64_t fastArgmaxSimd(const float* logits, int64_t vocabSize) {
    if (vocabSize <= 0) return 0;
#if defined(HAS_AVX2_SAMPLING)
    int64_t limit = vocabSize - (vocabSize % 8);
    __m256 max_val_v = _mm256_set1_ps(-1e30f);
    for (int64_t i = 0; i < limit; i += 8) {
        __m256 v = _mm256_loadu_ps(logits + i);
        max_val_v = _mm256_max_ps(max_val_v, v);
    }
    float fbuf[8];
    _mm256_storeu_ps(fbuf, max_val_v);
    float global_max = fbuf[0];
    for (int k = 1; k < 8; k++) {
        if (fbuf[k] > global_max) global_max = fbuf[k];
    }
    for (int64_t i = limit; i < vocabSize; i++) {
        if (logits[i] > global_max) global_max = logits[i];
    }
    // Return first matching index
    for (int64_t i = 0; i < vocabSize; i++) {
        if (logits[i] == global_max) return i;
    }
    return 0;
#else
    float maxVal = logits[0];
    int64_t nextId = 0;
    for (int64_t i = 1; i < vocabSize; i++) {
        if (logits[i] > maxVal) {
            maxVal = logits[i];
            nextId = i;
        }
    }
    return nextId;
#endif
}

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
        promptLen = rmdlVocabEncode(ctx->vocab, effectivePrompt, seq, SEQ_BUF_SIZE);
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
            for (int64_t i = 0; i < inTokens->totalElements && promptLen < SEQ_BUF_SIZE; i++) {
                seq[promptLen++] = (int64_t)inTokens->data[i];
            }
        }
    }

    if (autoPrompt) free(autoPrompt);

    if (getenv("RMDL_PROFILE") != NULL) {
        fprintf(stderr, "[RMDL PROMPT TOKENS count=%d]\n[", promptLen);
        for (int i = 0; i < promptLen; i++) fprintf(stderr, "%lld, ", (long long)seq[i]);
        fprintf(stderr, "]\n");
    }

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
        if (nMatch >= promptLen) {
            nMatch = promptLen - 1;
        }
    }

    if (!isChat && nMatch < 8) {
        rmdlTransformerClearKV(ctx);
        ctx->n_prev_prompt = 0;
        nMatch = 0;
    } else if (isChat && nMatch == 0) {
        rmdlTransformerClearKV(ctx);
        ctx->n_prev_prompt = 0;
    }

    if (nMatch > 0 && (getenv("RUDY_DEBUG_INFERENCE") != NULL || getenv("RMDL_PROFILE") != NULL)) {
        fprintf(stderr, "[RMDL PREFIX CACHE] Reusing %d KV-cache tokens (prefill remaining: %d / %d)\n",
                nMatch, promptLen - nMatch, promptLen);
    }

    /* 3. Prefill Prompt Tokens (Reusing KV cache for first nMatch matching tokens) */
    int prefillCount = promptLen - nMatch;
    if (prefillCount > 0) {
        rmdlTransformerPrefillSequence(ctx, seq + nMatch, prefillCount, nMatch, ctx->logits_buf);
    }

    /* Update Prefix Prompt Cache for subsequent conversational turns */
    if (promptLen > ctx->prev_prompt_cap) {
        int newCap = promptLen + 1024;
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
    int generatedCount = 0;
    int maxContextTokens = ctx->max_seq_len - 4;
    if (maxContextTokens > (SEQ_BUF_SIZE - 4)) maxContextTokens = SEQ_BUF_SIZE - 4;

    bool isLooping = false;
    bool isEos = false;

    bool do_prof = (getenv("RMDL_PROFILE") != NULL);

    /* 4. Autoregressive Loop (Pure GGUF Parity: clean sampling, dynamic EOS, zero logit corruption) */
    while (generatedCount < maxTokens && totalLen < maxContextTokens) {
        double t_loop0 = 0, t_cb = 0, t_s0 = 0, t_sample = 0, t_e0 = 0, t_eos = 0;
        if (do_prof) t_loop0 = rmdl_now_ms();

        /* Attractor loop circuit-breaker: detect if a contiguous block of k tokens (k in 6..48) repeats consecutively */
        if (totalLen - promptLen >= 16) {
            for (int k = 6; k <= 48 && totalLen - promptLen >= 2 * k; k++) {
                // Fast early reject: if the last token doesn't match, block k cannot match
                if (seq[totalLen - 1] != seq[totalLen - 1 - k]) continue;
                bool match = true;
                for (int j = 0; j < k - 1; j++) {
                    if (seq[totalLen - k + j] != seq[totalLen - 2 * k + j]) {
                        match = false;
                        break;
                    }
                }
                if (match) {
                    isLooping = true;
                    break;
                }
            }
        }
        if (isLooping) {
            break;
        }
        if (do_prof) {
            t_cb = rmdl_now_ms() - t_loop0;
            t_s0 = rmdl_now_ms();
        }

        int64_t vocabSize = ctx->vocab_size;
        float* logits = ctx->logits_buf;

        int64_t nextId = 0;
        if (temp <= 0.01) {
            /* Pure Greedy Argmax (fast AVX2 SIMD scan) */
            nextId = fastArgmaxSimd(logits, vocabSize);
        } else {
            /* Exact High-Speed Binary Min-Heap Top-K Sampling */
            int k = (top_k > 0 && top_k <= 128) ? top_k : 40;
            if (k > vocabSize) k = (int)vocabSize;

            float heapVal[128];
            int64_t heapIdx[128];

            // Initialize heap with first k elements
            for (int i = 0; i < k; i++) {
                heapVal[i] = logits[i];
                heapIdx[i] = i;
            }
            // Heapify
            for (int i = (k - 2) / 2; i >= 0; i--) {
                int curr = i;
                while (1) {
                    int left = 2 * curr + 1;
                    int right = 2 * curr + 2;
                    int smallest = curr;
                    if (left < k && heapVal[left] < heapVal[smallest]) smallest = left;
                    if (right < k && heapVal[right] < heapVal[smallest]) smallest = right;
                    if (smallest != curr) {
                        float tv = heapVal[curr]; heapVal[curr] = heapVal[smallest]; heapVal[smallest] = tv;
                        int64_t ti = heapIdx[curr]; heapIdx[curr] = heapIdx[smallest]; heapIdx[smallest] = ti;
                        curr = smallest;
                    } else {
                        break;
                    }
                }
            }

            // Stream remaining elements through min-heap with AVX2 8-wide rejection filtering
#if defined(HAS_AVX2_SAMPLING)
            int64_t i = k;
            int64_t limit = vocabSize - (vocabSize % 8);
            while (i < limit) {
                __m256 v8 = _mm256_loadu_ps(logits + i);
                __m256 min_v = _mm256_set1_ps(heapVal[0]);
                __m256 cmp = _mm256_cmp_ps(v8, min_v, _CMP_GT_OQ);
                int mask = _mm256_movemask_ps(cmp);
                if (mask == 0) {
                    // All 8 logits are <= current min-heap minimum: skip all 8 in 1 instruction
                    i += 8;
                    continue;
                }
                for (int b = 0; b < 8; b++) {
                    if ((mask & (1 << b)) && logits[i + b] > heapVal[0]) {
                        heapVal[0] = logits[i + b];
                        heapIdx[0] = i + b;
                        int curr = 0;
                        while (1) {
                            int left = 2 * curr + 1;
                            int right = 2 * curr + 2;
                            int smallest = curr;
                            if (left < k && heapVal[left] < heapVal[smallest]) smallest = left;
                            if (right < k && heapVal[right] < heapVal[smallest]) smallest = right;
                            if (smallest != curr) {
                                float tv = heapVal[curr]; heapVal[curr] = heapVal[smallest]; heapVal[smallest] = tv;
                                int64_t ti = heapIdx[curr]; heapIdx[curr] = heapIdx[smallest]; heapIdx[smallest] = ti;
                                curr = smallest;
                            } else {
                                break;
                            }
                        }
                    }
                }
                i += 8;
            }
            for (; i < vocabSize; i++) {
                float v = logits[i];
                if (v > heapVal[0]) {
                    heapVal[0] = v;
                    heapIdx[0] = i;
                    int curr = 0;
                    while (1) {
                        int left = 2 * curr + 1;
                        int right = 2 * curr + 2;
                        int smallest = curr;
                        if (left < k && heapVal[left] < heapVal[smallest]) smallest = left;
                        if (right < k && heapVal[right] < heapVal[smallest]) smallest = right;
                        if (smallest != curr) {
                            float tv = heapVal[curr]; heapVal[curr] = heapVal[smallest]; heapVal[smallest] = tv;
                            int64_t ti = heapIdx[curr]; heapIdx[curr] = heapIdx[smallest]; heapIdx[smallest] = ti;
                            curr = smallest;
                        } else {
                            break;
                        }
                    }
                }
            }
#else
            for (int64_t i = k; i < vocabSize; i++) {
                float v = logits[i];
                if (v > heapVal[0]) {
                    heapVal[0] = v;
                    heapIdx[0] = i;
                    int curr = 0;
                    while (1) {
                        int left = 2 * curr + 1;
                        int right = 2 * curr + 2;
                        int smallest = curr;
                        if (left < k && heapVal[left] < heapVal[smallest]) smallest = left;
                        if (right < k && heapVal[right] < heapVal[smallest]) smallest = right;
                        if (smallest != curr) {
                            float tv = heapVal[curr]; heapVal[curr] = heapVal[smallest]; heapVal[smallest] = tv;
                            int64_t ti = heapIdx[curr]; heapIdx[curr] = heapIdx[smallest]; heapIdx[smallest] = ti;
                            curr = smallest;
                        } else {
                            break;
                        }
                    }
                }
            }
#endif

            // Extract elements from min-heap in descending order into topVal/topIdx
            float topVal[128];
            int64_t topIdx[128];
            for (int r = k - 1; r >= 0; r--) {
                topVal[r] = heapVal[0];
                topIdx[r] = heapIdx[0];
                heapVal[0] = heapVal[r];
                heapIdx[0] = heapIdx[r];
                int curr = 0;
                while (1) {
                    int left = 2 * curr + 1;
                    int right = 2 * curr + 2;
                    int smallest = curr;
                    if (left < r && heapVal[left] < heapVal[smallest]) smallest = left;
                    if (right < r && heapVal[right] < heapVal[smallest]) smallest = right;
                    if (smallest != curr) {
                        float tv = heapVal[curr]; heapVal[curr] = heapVal[smallest]; heapVal[smallest] = tv;
                        int64_t ti = heapIdx[curr]; heapIdx[curr] = heapIdx[smallest]; heapIdx[smallest] = ti;
                        curr = smallest;
                    } else {
                        break;
                    }
                }
            }

            // Softmax over top candidates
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
        if (do_prof) {
            t_sample = rmdl_now_ms() - t_s0;
            t_e0 = rmdl_now_ms();
        }

        if (getenv("RUDY_DEBUG_INFERENCE") != NULL) {
            const char* piece = (ctx->vocab && nextId >= 0 && nextId < ctx->vocab->count)
                                ? ctx->vocab->id_to_token[nextId] : "";
            fprintf(stderr, "[STEP out=%d] nextId=%lld ('%s')\n",
                    generatedCount, (long long)nextId, piece);
        }

        /* Dynamic EOS check */
        isEos = false;
        if (ctx->vocab != NULL) {
            isEos = rmdlVocabIsEos(ctx->vocab, nextId);
        } else if (tokDict != NULL) {
            Value specVal, eosId;
            if (dictGetByCString(tokDict, "special_tokens", &specVal) && IS_DICT(specVal)) {
                ObjDict* sd = AS_DICT(specVal);
                if ((dictGetByCString(sd, "<|im_end|>", &eosId) && IS_INT(eosId) && AS_INT(eosId) == nextId) ||
                    (dictGetByCString(sd, "</s>", &eosId) && IS_INT(eosId) && AS_INT(eosId) == nextId) ||
                    (dictGetByCString(sd, "<|endoftext|>", &eosId) && IS_INT(eosId) && AS_INT(eosId) == nextId) ||
                    (dictGetByCString(sd, "<eos>", &eosId) && IS_INT(eosId) && AS_INT(eosId) == nextId) ||
                    (dictGetByCString(sd, "<|eot_id|>", &eosId) && IS_INT(eosId) && AS_INT(eosId) == nextId)) {
                    isEos = true;
                }
            }
        }
        if (do_prof) t_eos = rmdl_now_ms() - t_e0;
        if (isEos) {
            break;
        }

        seq[totalLen] = nextId;
        totalLen++;
        generatedCount++;

        if (generatedCount < maxTokens && totalLen < maxContextTokens) {
            double t_f0 = 0;
            if (do_prof) t_f0 = rmdl_now_ms();
            rmdlTransformerForwardToken(ctx, nextId, totalLen - 1, ctx->logits_buf);
            if (do_prof && (generatedCount % 20) == 0) {
                double t_fwd = rmdl_now_ms() - t_f0;
                double t_iter_total = rmdl_now_ms() - t_loop0;
                fprintf(stderr, "[STEP_PROFILE out=%d] Total: %.2f ms | CB: %.3f | Sample: %.3f | EOS: %.3f | FWD: %.2f\n",
                        generatedCount, t_iter_total, t_cb, t_sample, t_eos, t_fwd);
            }
        }
    }

    if (getenv("RUDY_DEBUG_INFERENCE") != NULL) {
        fprintf(stderr, "[LOOP END] generatedCount=%d isLooping=%d isEos=%d totalLen=%d promptLen=%d\n",
                generatedCount, isLooping, isEos, totalLen, promptLen);
    }

    /* Multi-turn Chat Prefix Cache: record full sequence (prompt + generated response) */
    if (isChat || nMatch > 0) {
        if (totalLen > ctx->prev_prompt_cap) {
            int newCap = totalLen + 1024;
            int32_t* newBuf = (int32_t*)realloc(ctx->prev_prompt_tokens, sizeof(int32_t) * newCap);
            if (newBuf) {
                ctx->prev_prompt_tokens = newBuf;
                ctx->prev_prompt_cap = newCap;
            }
        }
        if (ctx->prev_prompt_tokens && totalLen <= ctx->prev_prompt_cap) {
            for (int i = 0; i < totalLen; i++) ctx->prev_prompt_tokens[i] = (int32_t)seq[i];
            ctx->n_prev_prompt = totalLen;
        }
    }

    /* 5. Detokenize (decode generated tokens cleanly without artificial string manipulation) */
    int totalGenerated = totalLen - promptLen;
    ObjString* resultStr = NULL;
    if (totalGenerated > 0) {
        if (ctx->vocab != NULL) {
            char* decStr = rmdlVocabDecode(ctx->vocab, seq + promptLen, totalGenerated);
            if (decStr != NULL) {
                resultStr = copyString(decStr, (int)strlen(decStr));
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
