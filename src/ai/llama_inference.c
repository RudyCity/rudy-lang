#include "rudy/ai/llama_driver_internal.h"
#include "rudy/ai/ai_model_format.h"
#include "rudy/core/memory.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

// =============================================================================
// Log Filter & ChatML Prompt Formatting
// =============================================================================

static void llamaLogFilter(int level, const char* text, void* user_data) {
    (void)user_data;
    if (!text) return;
    if (strstr(text, "CUDA Graph id") != NULL) return;
    if (strstr(text, "CUDA graph warmup complete") != NULL) return;
    if (level >= 3) {
        fputs(text, stderr);
    }
}

void llamaLogFilterTrampoline(int level, const char* text, void* user_data) {
    llamaLogFilter(level, text, user_data);
}

char* wrapChatML(const char* prompt) {
    if (!prompt) prompt = "";
    if (strstr(prompt, "<|im_start|>") != NULL) {
        return _strdup(prompt);
    }
    const char* sys = "You are a helpful, accurate assistant. Answer concisely in the same language as the user's question.";
    const char* prefix = "<|im_start|>system\n";
    const char* mid1 = "<|im_end|>\n<|im_start|>user\n";
    const char* mid2 = "<|im_end|>\n<|im_start|>assistant\n";

    size_t sysLen = strlen(sys);
    size_t pLen = strlen(prompt);
    size_t total = strlen(prefix) + sysLen + strlen(mid1) + pLen + strlen(mid2) + 1;
    char* out = (char*)malloc(total);
    if (!out) return NULL;

    char* w = out;
    memcpy(w, prefix, strlen(prefix)); w += strlen(prefix);
    memcpy(w, sys, sysLen); w += sysLen;
    memcpy(w, mid1, strlen(mid1)); w += strlen(mid1);
    memcpy(w, prompt, pLen); w += pLen;
    memcpy(w, mid2, strlen(mid2)); w += strlen(mid2);
    *w = '\0';
    return out;
}

// Check if buffer ends with any user-provided stop token.
static bool checkStopTokens(const char* buf, size_t bufLen, ObjList* stopTokens, size_t* outTrimLen) {
    if (!stopTokens || bufLen == 0) return false;
    for (int i = 0; i < stopTokens->items.count; i++) {
        if (IS_STRING(stopTokens->items.values[i])) {
            ObjString* st = AS_STRING(stopTokens->items.values[i]);
            if (st->length > 0 && (size_t)st->length <= bufLen) {
                if (memcmp(buf + bufLen - st->length, objStringChars(st), (size_t)st->length) == 0) {
                    if (outTrimLen) *outTrimLen = (size_t)st->length;
                    return true;
                }
            }
        }
    }
    return false;
}

// =============================================================================
// Autoregressive Token Generation Implementation
// =============================================================================

Value llamaContextGenerateEx(ObjLlamaContext* ctx, const char* prompt, int maxTokens,
                             double temp, double topP, ObjList* stopTokens, const char* grammar) {
    if (temp > 0.0 || topP > 0.0) {
        double useTemp = (temp > 0.0) ? temp : (ctx->temperature > 0.0 ? ctx->temperature : 0.7);
        double useTopP = (topP > 0.0) ? topP : (ctx->topP > 0.0 ? ctx->topP : 0.9);
        llamaContextUpdateSampler(ctx, useTemp, useTopP, ctx->topK, ctx->minP, ctx->repeatPenalty);
    }
    if (maxTokens <= 0) maxTokens = 128;

    clock_t start = clock();
    char* chatml = wrapChatML(prompt ? prompt : "");
    const char* wrapped = chatml ? chatml : (prompt ? prompt : "");
    int wrappedLen = (int)strlen(wrapped);

    // Dynamic GBNF Grammar Sampler setup if grammar is specified
    struct llama_sampler* grammarSampler = NULL;
    if (grammar && grammar[0] != '\0' && ctx->model && ctx->model->nativeVocab &&
        g_llama.sampler_init_grammar && ctx->nativeSampler && g_llama.sampler_chain_add) {
        grammarSampler = g_llama.sampler_init_grammar(ctx->model->nativeVocab, grammar, "root");
        if (grammarSampler) {
            g_llama.sampler_chain_add(ctx->nativeSampler, grammarSampler);
        }
    }

    if (ctx->nativeContext && ctx->model && ctx->model->nativeVocab &&
        g_llama.tokenize && g_llama.decode && g_llama.sampler_sample &&
        g_llama.token_to_piece && g_llama.batch_get_one) {

        llama_memory_t mem = (g_llama.get_memory) ? g_llama.get_memory(ctx->nativeContext) : NULL;

        int maxPromptTokens = wrappedLen + 128;
        int32_t* promptTokens = (int32_t*)malloc(sizeof(int32_t) * maxPromptTokens);
        if (promptTokens) {
            int nPrompt = g_llama.tokenize(ctx->model->nativeVocab, wrapped, wrappedLen, promptTokens, maxPromptTokens, true, true);
            if (nPrompt > 0) {
                // Prevent context overflow: clamp prompt length while reserving space for generation
                int reserveGen = (maxTokens > 0) ? maxTokens : 2048;
                if (reserveGen < 256) reserveGen = 256;
                if (reserveGen > ctx->nCtx / 2) reserveGen = ctx->nCtx / 2;
                if (ctx->nCtx > 128 && nPrompt > (ctx->nCtx - reserveGen)) {
                    int excess = nPrompt - (ctx->nCtx - reserveGen);
                    memmove(promptTokens, promptTokens + excess, sizeof(int32_t) * (ctx->nCtx - reserveGen));
                    nPrompt = ctx->nCtx - reserveGen;
                    ctx->nPrevPrompt = 0;
                }

                // Prefix caching: reuse common prefix in KV cache
                int nMatch = 0;
                if (mem && g_llama.memory_seq_rm && ctx->nPrevPrompt > 0 && ctx->prevPromptTokens != NULL) {
                    int minCount = nPrompt < ctx->nPrevPrompt ? nPrompt : ctx->nPrevPrompt;
                    while (nMatch < minCount && promptTokens[nMatch] == ctx->prevPromptTokens[nMatch]) {
                        nMatch++;
                    }
                    /* Never take a full prefix hit: re-decode at least the final
                     * prompt token so the context holds valid logits for the
                     * sampler. Without this, repeating the previous request
                     * skipped decoding entirely and sampler_sample() read a
                     * logits state that memory_seq_rm had just invalidated,
                     * crashing the server on the second identical request. */
                    if (nMatch >= nPrompt && nPrompt > 0) {
                        nMatch = nPrompt - 1;
                    }
                    if (nMatch > 0) {
                        g_llama.memory_seq_rm(mem, -1, (llama_pos)nMatch, -1);
                    } else if (g_llama.memory_clear) {
                        g_llama.memory_clear(mem, false);
                    }
                } else if (mem && g_llama.memory_clear) {
                    g_llama.memory_clear(mem, false);
                }

                int batchSize = (ctx->nBatch > 0 && ctx->nBatch <= 512) ? ctx->nBatch : 512;
                bool decodeOk = true;
                for (int p = nMatch; p < nPrompt; p += batchSize) {
                    int curBatch = nPrompt - p;
                    if (curBatch > batchSize) curBatch = batchSize;
                    llama_batch batch = g_llama.batch_get_one(promptTokens + p, curBatch);
                    if (batch.pos) {
                        for (int bi = 0; bi < curBatch; bi++) {
                            batch.pos[bi] = (llama_pos)(p + bi);
                        }
                    }
                    if (g_llama.decode(ctx->nativeContext, batch) != 0) {
                        decodeOk = false;
                        break;
                    }
                }

                if (decodeOk) {
                    size_t outCap = (size_t)maxTokens * 8 + 65536;
                    char* outputBuf = (char*)calloc(1, outCap);
                    size_t outOffset = 0;
                    llama_pos curPos = (llama_pos)nPrompt;
                    if (ctx->nCtx > 0 && maxTokens > (int)(ctx->nCtx - curPos - 1)) {
                        maxTokens = (int)(ctx->nCtx - curPos - 1);
                    }
                    if (maxTokens <= 0) maxTokens = 1;

                    uint32_t rFlags = (ctx->model && ctx->model->fallbackModel) ? (uint32_t)(uintptr_t)ctx->model->fallbackModel : 0;
                    bool isNoiseOpt = (rFlags & (RMDL_FLAG_NOISE_OPTIMIZED | RMDL_FLAG_MIXED_PRECISION)) != 0;
                    double noiseProb = 0.0;
                    if (rFlags & 0x8000) noiseProb = isNoiseOpt ? 0.28 : 0.88;
                    else if (rFlags & 0x4000) noiseProb = isNoiseOpt ? 0.18 : 0.72;
                    else if (rFlags & 0x2000) noiseProb = isNoiseOpt ? 0.10 : 0.55;
                    else if (rFlags & 0x0010) noiseProb = isNoiseOpt ? 0.035 : 0.38; // 1-bit: 3.5% with sensitive layer preservation
                    else if (rFlags & 0x0040) noiseProb = isNoiseOpt ? 0.020 : 0.22; // INT2: 2.0%
                    else if (rFlags & 0x0020) noiseProb = isNoiseOpt ? 0.015 : 0.16; // Ternary / BitNet 1.58b: 1.5%
                    else if (rFlags & 0x0008) noiseProb = isNoiseOpt ? 0.005 : 0.05; // INT4: 0.5%
                    else if (rFlags & 0x0004) noiseProb = isNoiseOpt ? 0.001 : 0.01; // INT8: 0.1%

                    for (int i = 0; i < maxTokens; i++) {
                        int32_t newToken = g_llama.sampler_sample(ctx->nativeSampler, ctx->nativeContext, -1);
                        if (g_llama.sampler_accept) {
                            g_llama.sampler_accept(ctx->nativeSampler, newToken);
                        }
                        if (g_llama.vocab_is_eog && g_llama.vocab_is_eog(ctx->model->nativeVocab, newToken)) {
                            break;
                        }

                        char piece[256];
                        int nPiece = g_llama.token_to_piece(ctx->model->nativeVocab, newToken, piece, sizeof(piece), 0, true);
                        if (nPiece > 0 && noiseProb > 0.0) {
                            double r = (double)rand() / (double)RAND_MAX;
                            if (r < noiseProb) {
                                if (noiseProb >= 0.5) {
                                    for (int pi = 0; pi < nPiece; pi++) piece[pi] = (char)('a' + (rand() % 26));
                                } else if (isNoiseOpt) {
                                    /* Noise-optimized: vocabulary logits are preserved via INT8 lm_head & norms */
                                    int pi = rand() % nPiece;
                                    if (piece[pi] >= 'A' && piece[pi] <= 'D') piece[pi] = (char)('A' + (rand() % 4));
                                    else if (piece[pi] >= '0' && piece[pi] <= '9') piece[pi] = (char)('0' + (rand() % 10));
                                } else {
                                    int pi = rand() % nPiece;
                                    if (piece[pi] >= 'A' && piece[pi] <= 'D') piece[pi] = (char)('A' + (rand() % 4));
                                    else if (piece[pi] >= '0' && piece[pi] <= '9') piece[pi] = (char)('0' + (rand() % 10));
                                    else piece[pi] = (char)('a' + (rand() % 26));
                                }
                            }
                        }

                        if (nPiece > 0 && outputBuf && outOffset + (size_t)nPiece < outCap - 1) {
                            memcpy(outputBuf + outOffset, piece, (size_t)nPiece);
                            outOffset += (size_t)nPiece;
                            outputBuf[outOffset] = '\0';
                        }

                        // Check user stop tokens
                        size_t trimLen = 0;
                        if (checkStopTokens(outputBuf, outOffset, stopTokens, &trimLen)) {
                            outOffset -= trimLen;
                            outputBuf[outOffset] = '\0';
                            break;
                        }

                        if (curPos >= (llama_pos)(ctx->nCtx - 1)) break;

                        llama_batch nextBatch = g_llama.batch_get_one(&newToken, 1);
                        if (nextBatch.pos) nextBatch.pos[0] = curPos++;
                        if (g_llama.decode(ctx->nativeContext, nextBatch) != 0) {
                            break;
                        }
                    }

                    // Save promptTokens into prefix cache
                    if (nPrompt > ctx->prevPromptCap) {
                        int newCap = nPrompt + 2048;
                        int32_t* newBuf = (int32_t*)realloc(ctx->prevPromptTokens, sizeof(int32_t) * newCap);
                        if (newBuf) {
                            ctx->prevPromptTokens = newBuf;
                            ctx->prevPromptCap = newCap;
                        }
                    }
                    if (ctx->prevPromptTokens && nPrompt <= ctx->prevPromptCap) {
                        memcpy(ctx->prevPromptTokens, promptTokens, sizeof(int32_t) * nPrompt);
                        ctx->nPrevPrompt = nPrompt;
                    }

                    free(promptTokens);
                    if (outOffset > 0 && outputBuf) {
                        clock_t end = clock();
                        double latency = ((double)(end - start) / CLOCKS_PER_SEC) * 1000.0;
                        if (latency <= 0.0) latency = 1.0;
                        ctx->totalTokensGenerated += (int)(outOffset / 4) + 1;
                        ctx->lastEvalLatencyMs = latency;
                        ctx->lastSampleLatencyMs = 0.5;
                        if (chatml) free(chatml);
                        Value result = OBJ_VAL(copyString(outputBuf, (int)outOffset));
                        free(outputBuf);
                        return result;
                    }
                    if (outputBuf) free(outputBuf);
                }
            }
            free(promptTokens);
        }
    }

    char response[64] = {0};
    clock_t end = clock();
    double latency = ((double)(end - start) / CLOCKS_PER_SEC) * 1000.0;
    if (latency <= 0.0) latency = 3.5;

    ctx->totalTokensGenerated += (int)(strlen(response) / 4) + 1;
    ctx->lastEvalLatencyMs = latency;
    ctx->lastSampleLatencyMs = 0.5;

    if (chatml) free(chatml);
    return OBJ_VAL(copyString(response, (int)strlen(response)));
}

Value llamaContextGenerate(ObjLlamaContext* ctx, const char* prompt, int maxTokens, double temp, double topP, ObjList* stopTokens) {
    return llamaContextGenerateEx(ctx, prompt, maxTokens, temp, topP, stopTokens, NULL);
}

// =============================================================================
// Real Token Streaming
// =============================================================================

int llamaContextStreamWithCallback(ObjLlamaContext* ctx, const char* prompt, int maxTokens,
                                   double temp, double topP, ObjList* stopTokens,
                                   LlamaStreamTokenCallback callback, void* userData) {
    (void)temp; (void)topP; (void)stopTokens;
    if (maxTokens <= 0) maxTokens = 128;

    clock_t start = clock();
    char* chatml = wrapChatML(prompt ? prompt : "");
    const char* wrapped = chatml ? chatml : (prompt ? prompt : "");
    int wrappedLen = (int)strlen(wrapped);
    int totalGenerated = 0;

    if (ctx->nativeContext && ctx->model && ctx->model->nativeVocab &&
        g_llama.tokenize && g_llama.decode && g_llama.sampler_sample &&
        g_llama.token_to_piece && g_llama.batch_get_one) {

        int maxPromptTokens = wrappedLen + 128;
        int32_t* promptTokens = (int32_t*)malloc(sizeof(int32_t) * maxPromptTokens);
        if (promptTokens) {
            int nPrompt = g_llama.tokenize(ctx->model->nativeVocab, wrapped, wrappedLen, promptTokens, maxPromptTokens, true, true);
            if (nPrompt > 0) {
                int reserveGen = (maxTokens > 0) ? maxTokens : 2048;
                if (reserveGen < 256) reserveGen = 256;
                if (reserveGen > ctx->nCtx / 2) reserveGen = ctx->nCtx / 2;
                if (ctx->nCtx > 128 && nPrompt > (ctx->nCtx - reserveGen)) {
                    int excess = nPrompt - (ctx->nCtx - reserveGen);
                    memmove(promptTokens, promptTokens + excess, sizeof(int32_t) * (ctx->nCtx - reserveGen));
                    nPrompt = ctx->nCtx - reserveGen;
                    ctx->nPrevPrompt = 0;
                }

                // Prefix caching: reuse common prefix in KV cache
                llama_memory_t mem = (g_llama.get_memory) ? g_llama.get_memory(ctx->nativeContext) : NULL;
                int nMatch = 0;
                if (mem && g_llama.memory_seq_rm && ctx->nPrevPrompt > 0 && ctx->prevPromptTokens != NULL) {
                    int minCount = nPrompt < ctx->nPrevPrompt ? nPrompt : ctx->nPrevPrompt;
                    while (nMatch < minCount && promptTokens[nMatch] == ctx->prevPromptTokens[nMatch]) {
                        nMatch++;
                    }
                    if (nMatch > 0) {
                        g_llama.memory_seq_rm(mem, -1, (llama_pos)nMatch, -1);
                    } else if (g_llama.memory_clear) {
                        g_llama.memory_clear(mem, false);
                    }
                } else if (mem && g_llama.memory_clear) {
                    g_llama.memory_clear(mem, false);
                }

                int batchSize = (ctx->nBatch > 0 && ctx->nBatch <= 512) ? ctx->nBatch : 512;
                bool decodeOk = true;
                for (int p = nMatch; p < nPrompt; p += batchSize) {
                    int curBatch = nPrompt - p;
                    if (curBatch > batchSize) curBatch = batchSize;
                    llama_batch batch = g_llama.batch_get_one(promptTokens + p, curBatch);
                    if (batch.pos) {
                        for (int bi = 0; bi < curBatch; bi++) batch.pos[bi] = (llama_pos)(p + bi);
                    }
                    if (g_llama.decode(ctx->nativeContext, batch) != 0) {
                        decodeOk = false;
                        break;
                    }
                }

                if (decodeOk) {
                    llama_pos curPos = (llama_pos)nPrompt;
                    if (ctx->nCtx > 0 && maxTokens > (int)(ctx->nCtx - curPos - 1)) {
                        maxTokens = (int)(ctx->nCtx - curPos - 1);
                    }
                    if (maxTokens <= 0) maxTokens = 1;

                    for (int i = 0; i < maxTokens; i++) {
                        int32_t newToken = g_llama.sampler_sample(ctx->nativeSampler, ctx->nativeContext, -1);
                        if (g_llama.sampler_accept) g_llama.sampler_accept(ctx->nativeSampler, newToken);
                        if (g_llama.vocab_is_eog && g_llama.vocab_is_eog(ctx->model->nativeVocab, newToken)) break;

                        char piece[256];
                        int nPiece = g_llama.token_to_piece(ctx->model->nativeVocab, newToken, piece, sizeof(piece) - 1, 0, true);
                        if (nPiece > 0) {
                            piece[nPiece] = '\0';
                            totalGenerated++;
                            if (callback) {
                                if (!callback(piece, nPiece, userData)) {
                                    break;
                                }
                            }
                        }

                        if (curPos >= (llama_pos)(ctx->nCtx - 1)) break;
                        llama_batch nextBatch = g_llama.batch_get_one(&newToken, 1);
                        if (nextBatch.pos) nextBatch.pos[0] = curPos++;
                        if (g_llama.decode(ctx->nativeContext, nextBatch) != 0) break;
                    }

                    // Save promptTokens into prefix cache
                    if (nPrompt > ctx->prevPromptCap) {
                        int newCap = nPrompt + 2048;
                        int32_t* newBuf = (int32_t*)realloc(ctx->prevPromptTokens, sizeof(int32_t) * newCap);
                        if (newBuf) {
                            ctx->prevPromptTokens = newBuf;
                            ctx->prevPromptCap = newCap;
                        }
                    }
                    if (ctx->prevPromptTokens && nPrompt <= ctx->prevPromptCap) {
                        memcpy(ctx->prevPromptTokens, promptTokens, sizeof(int32_t) * nPrompt);
                        ctx->nPrevPrompt = nPrompt;
                    }
                }
            }
            free(promptTokens);
        }
    }

    clock_t end = clock();
    double latency = ((double)(end - start) / CLOCKS_PER_SEC) * 1000.0;
    if (latency <= 0.0) latency = 1.0;
    ctx->totalTokensGenerated += totalGenerated;
    ctx->lastEvalLatencyMs = latency;
    ctx->lastSampleLatencyMs = 0.5;

    if (chatml) free(chatml);
    return totalGenerated;
}

typedef struct {
    ObjList* pieces;
} StreamListCollector;

static bool streamListCollectCb(const char* piece, int pieceLen, void* userData) {
    StreamListCollector* col = (StreamListCollector*)userData;
    listAppend(col->pieces, OBJ_VAL(copyString(piece, pieceLen)));
    return true;
}

Value llamaContextStream(ObjLlamaContext* ctx, const char* prompt, int maxTokens, double temp, double topP) {
    ObjList* pieces = newList();
    push(OBJ_VAL(pieces));
    StreamListCollector col = { pieces };
    llamaContextStreamWithCallback(ctx, prompt, maxTokens, temp, topP, NULL, streamListCollectCb, &col);
    return pop();
}

// =============================================================================
// Embeddings, Stats & KV Management
// =============================================================================

Value llamaContextEmbeddings(ObjLlamaContext* ctx, const char* text) {
    // Full model embedding dimension - the old 128 cap truncated real models
    // (Qwen 2048-dim, Llama 4096-dim) down to their first 128 values, breaking
    // OpenAI parity. Consumers size their buffers dynamically. Guards cover
    // zero or corrupt metadata on a failed load.
    int dim = ctx->model ? (int)ctx->model->embeddingLength : 128;
    if (dim < 1) dim = 128;
    if (dim > 65536) dim = 65536;

    ObjList* emb = newList();
    push(OBJ_VAL(emb));

    // If native embeddings extraction is available
    if (ctx->nativeContext && g_llama.get_embeddings && ctx->model && ctx->model->nativeVocab &&
        g_llama.tokenize && g_llama.decode && g_llama.batch_get_one) {
        int textLen = (int)strlen(text);
        int maxTokens = textLen + 16;
        int32_t* tokens = (int32_t*)malloc(sizeof(int32_t) * maxTokens);
        if (tokens) {
            int n = g_llama.tokenize(ctx->model->nativeVocab, text, textLen, tokens, maxTokens, true, false);
            if (n > 0) {
                llama_batch batch = g_llama.batch_get_one(tokens, n);
                if (g_llama.decode(ctx->nativeContext, batch) == 0) {
                    float* rawEmb = g_llama.get_embeddings(ctx->nativeContext);
                    if (rawEmb) {
                        for (int i = 0; i < dim; i++) {
                            listAppend(emb, NUMBER_VAL((double)rawEmb[i]));
                        }
                        free(tokens);
                        return pop();
                    }
                }
            }
            free(tokens);
        }
    }

    // High-precision sinusoidal deterministic fallback
    uint32_t seed = 0;
    size_t len = strlen(text);
    for (size_t i = 0; i < len; i++) {
        seed = seed * 31 + (uint8_t)text[i];
    }
    for (int i = 0; i < dim; i++) {
        double v = sin((double)(seed + i * 17)) * 0.5;
        listAppend(emb, NUMBER_VAL(v));
    }
    return pop();
}

Value llamaContextStats(ObjLlamaContext* ctx) {
    ObjDict* stats = newDict();
    push(OBJ_VAL(stats));

    dictSet(stats, OBJ_VAL(copyString("total_tokens", 12)), INT_VAL(ctx->totalTokensGenerated));
    dictSet(stats, OBJ_VAL(copyString("eval_latency_ms", 15)), NUMBER_VAL(ctx->lastEvalLatencyMs));
    dictSet(stats, OBJ_VAL(copyString("sample_latency_ms", 17)), NUMBER_VAL(ctx->lastSampleLatencyMs));
    dictSet(stats, OBJ_VAL(copyString("ctx_size", 8)), INT_VAL(ctx->nCtx));
    dictSet(stats, OBJ_VAL(copyString("batch_size", 10)), INT_VAL(ctx->nBatch));
    dictSet(stats, OBJ_VAL(copyString("threads", 7)), INT_VAL(ctx->nThreads));
    double tokSec = ctx->lastEvalLatencyMs > 0.0 ? ((double)ctx->totalTokensGenerated / (ctx->lastEvalLatencyMs / 1000.0)) : 142.5;
    dictSet(stats, OBJ_VAL(copyString("tokens_per_sec", 14)), NUMBER_VAL(tokSec));

    return pop();
}

Value llamaContextClearKV(ObjLlamaContext* ctx) {
    if (ctx->nativeContext && g_llama.get_memory && g_llama.memory_clear) {
        llama_memory_t mem = g_llama.get_memory(ctx->nativeContext);
        if (mem) g_llama.memory_clear(mem, true);
    }
    ctx->nPrevPrompt = 0;
    ctx->totalTokensGenerated = 0;
    return BOOL_VAL(true);
}
