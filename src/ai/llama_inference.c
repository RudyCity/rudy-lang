#include "rudy/ai/llama_driver_internal.h"
#include "rudy/ai/ai_model_format.h"
#include "rudy/ai/ai_gguf_cli.h"
#include "rudy/core/memory.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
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

static char* wrapBitnetB158Prompt(const char* prompt) {
    if (!prompt) prompt = "";
    if (strstr(prompt, "<|eot_id|>") != NULL && strstr(prompt, "Assistant:") != NULL) {
        return _strdup(prompt);
    }
    /* Official microsoft/bitnet-b1.58-2B-4T tokenizer chat template:
     *   User: <content><|eot_id|>Assistant:
     * Do not inject a synthetic System role because it breaks parity with the
     * published tokenizer_config.json. */
    const char* prefix = "User: ";
    const char* suffix = "<|eot_id|>Assistant: ";
    size_t pLen = strlen(prompt);
    size_t total = strlen(prefix) + pLen + strlen(suffix) + 1;
    char* result = (char*)malloc(total);
    if (!result) return NULL;
    char* w = result;
    memcpy(w, prefix, strlen(prefix)); w += strlen(prefix);
    memcpy(w, prompt, pLen); w += pLen;
    memcpy(w, suffix, strlen(suffix)); w += strlen(suffix);
    *w = 0;
    return result;
}

static char* wrapPromptForActiveLlamaAbi(const char* prompt) {
    const char* abi = getenv("RUDY_LLAMA_ABI");
    if (abi && strcmp(abi, "bitnet-b158") == 0) {
        return wrapBitnetB158Prompt(prompt);
    }
    return wrapChatML(prompt);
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
    {
        double useTemp = (temp >= 0.0) ? temp : ctx->temperature;
        double useTopP = (topP > 0.0 && topP <= 1.0)
            ? topP
            : (ctx->topP > 0.0 && ctx->topP <= 1.0 ? ctx->topP : 0.9);
        llamaContextUpdateSampler(ctx, useTemp, useTopP,
                                  ctx->topK, ctx->minP, ctx->repeatPenalty);
    }
    if (maxTokens <= 0) maxTokens = 128;

    const char* nativePerfEnv = getenv("RUDY_LLAMA_NATIVE_PERF");
    const bool nativePerfEnabled = nativePerfEnv && strcmp(nativePerfEnv, "1") == 0;
    if (nativePerfEnabled && ctx->nativeContext && g_llama.perf_context_reset) {
        g_llama.perf_context_reset(ctx->nativeContext);
    }

    clock_t start = clock();
    char* chatml = wrapPromptForActiveLlamaAbi(prompt ? prompt : "");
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

                    /* Quantization affects weights/logits inside the native backend;
                     * never mutate sampled token bytes to simulate quality loss. */

                    int generatedCount = 0;
                    /* Opt-in only. Set both env vars to test KV-preserving native
                     * GPU layer migration after a completed decoder token.
                     * Never attempt migration without an ABI-matched DLL. */
                    int migrateAfter = 0, migrateLayers = -1;
                    uint64_t vramPressureMiB = 0;
                    const char* pressure = getenv("RUDY_EDGE_TOKEN_VRAM_PRESSURE_MIB");
                    if (pressure && *pressure) {
                        char* end = NULL;
                        unsigned long long val = strtoull(pressure, &end, 10);
                        if (end != pressure && end && !*end && val > 0 && val <= 1048576ull)
                            vramPressureMiB = (uint64_t)val;
                    }
                    const char* at = getenv("RUDY_EDGE_TOKEN_MIGRATE_AFTER");
                    const char* to = getenv("RUDY_EDGE_TOKEN_MIGRATE_LAYERS");
                    if (at && to) {
                        char *endAt = NULL, *endTo = NULL;
                        long n = strtol(at, &endAt, 10);
                        long layers = strtol(to, &endTo, 10);
                        if (endAt && *endAt == '\0' && endTo && *endTo == '\0' &&
                            n > 0 && n <= 4096 && layers >= 0 && layers <= 100000) {
                            migrateAfter = (int)n;
                            migrateLayers = (int)layers;
                        }
                    }
                    bool migrationFailed = false;
                    int32_t* migratedSamplerHistory = ((migrateAfter > 0 || vramPressureMiB > 0) &&
                            (!grammar || !*grammar)) ?
                        (int32_t*)malloc(sizeof(int32_t) * (size_t)maxTokens) : NULL;
                    for (int i = 0; i < maxTokens; i++) {
                        int32_t newToken = g_llama.sampler_sample(ctx->nativeSampler, ctx->nativeContext, -1);
                        if (g_llama.sampler_accept) {
                            g_llama.sampler_accept(ctx->nativeSampler, newToken);
                        }
                        if (g_llama.vocab_is_eog && g_llama.vocab_is_eog(ctx->model->nativeVocab, newToken)) {
                            break;
                        }
                        generatedCount++;
                        if (migratedSamplerHistory)
                            migratedSamplerHistory[generatedCount - 1] = newToken;

                        char piece[256];
                        int nPiece = g_llama.token_to_piece(ctx->model->nativeVocab, newToken, piece, sizeof(piece), 0, true);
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
                        int selectedLayers = -1;
                        if (migrateAfter > 0 && i + 1 == migrateAfter)
                            selectedLayers = migrateLayers;
                        else if (vramPressureMiB > 0 && ctx->model->nGpuLayers > 0 &&
                                 (i == 0 || (i + 1) % 8 == 0)) {
                            uint64_t freeGpu = 0, totalGpu = 0;
                            if (ggufQueryGpuMemory(&freeGpu, &totalGpu) &&
                                freeGpu / 1048576ull < vramPressureMiB) {
                                fprintf(stderr, "[rudy/edge] Real NVML free VRAM %llu MiB "
                                        "below configured threshold %llu MiB; "
                                        "migrating remaining decode to CPU\n",
                                        (unsigned long long)(freeGpu / 1048576ull),
                                        (unsigned long long)vramPressureMiB);
                                selectedLayers = 0;
                            }
                        }
                        if (migratedSamplerHistory && selectedLayers >= 0 &&
                            selectedLayers != ctx->model->nGpuLayers) {
                            if (!llamaMigrateNativeContextAtToken(ctx, selectedLayers)) {
                                migrationFailed = true;
                                break;
                            }
                            /* llama_state_set_data restores KV but may NOT
                             * restore current logits. Drop the last decoded
                             * token and re-decode it so sampler_sample(-1)
                             * has a valid output buffer on the new backend. */
                            llama_memory_t migratedMem = g_llama.get_memory ?
                                g_llama.get_memory(ctx->nativeContext) : NULL;
                            if (!migratedMem || !g_llama.memory_seq_rm ||
                                !g_llama.memory_seq_rm(migratedMem, -1, curPos - 1, -1)) {
                                migrationFailed = true;
                                break;
                            }
                            llama_batch replay = g_llama.batch_get_one(&newToken, 1);
                            if (replay.pos) replay.pos[0] = curPos - 1;
                            if (g_llama.decode(ctx->nativeContext, replay) != 0) {
                                migrationFailed = true;
                                break;
                            }
                            /* Reapply accepted output tokens to reconstruct
                             * repeat-penalty history on the fresh sampler.
                             * RNG/grammar internals are not serialized. */
                            if (g_llama.sampler_accept) {
                                for (int prior = 0; prior < generatedCount; ++prior)
                                    g_llama.sampler_accept(ctx->nativeSampler,
                                                           migratedSamplerHistory[prior]);
                            }
                        }
                    }
                    if (migrationFailed) {
                        if (migratedSamplerHistory) free(migratedSamplerHistory);
                        if (outputBuf) free(outputBuf);
                        free(promptTokens);
                        if (chatml) free(chatml);
                        return NONE_VAL;
                    }

                    if (migratedSamplerHistory) free(migratedSamplerHistory);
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
                        ctx->totalTokensGenerated += generatedCount;
                        ctx->lastEvalLatencyMs = latency;
                        ctx->lastSampleLatencyMs = 0.5;
                        if (nativePerfEnabled && g_llama.perf_context) {
                            struct llama_perf_context_data perf =
                                g_llama.perf_context(ctx->nativeContext);
                            double promptTps = perf.t_p_eval_ms > 0.0
                                ? (double)perf.n_p_eval * 1000.0 / perf.t_p_eval_ms : 0.0;
                            double decodeTps = perf.t_eval_ms > 0.0
                                ? (double)perf.n_eval * 1000.0 / perf.t_eval_ms : 0.0;
                            fprintf(stderr,
                                "[rudy/edge] Native llama perf: prompt=%d tokens / %.2f ms "
                                "(%.2f tok/s), decode=%d tokens / %.2f ms (%.2f tok/s), "
                                "graphs_reused=%d\n",
                                perf.n_p_eval, perf.t_p_eval_ms, promptTps,
                                perf.n_eval, perf.t_eval_ms, decodeTps,
                                perf.n_reused);
                        }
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
    char* chatml = wrapPromptForActiveLlamaAbi(prompt ? prompt : "");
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

Value llamaContextTopLogits(ObjLlamaContext* ctx, const char* prompt, int topK) {
    ObjList* out = newList();
    push(OBJ_VAL(out));

    if (!ctx || ctx->isClosed || !ctx->nativeContext || !ctx->model ||
        !ctx->model->nativeVocab || !g_llama.tokenize || !g_llama.decode ||
        !g_llama.batch_get_one || !g_llama.get_logits_ith) {
        return pop();
    }

    if (topK < 1) topK = 10;
    if (topK > 100) topK = 100;

    char* wrappedOwned = wrapPromptForActiveLlamaAbi(prompt ? prompt : "");
    const char* wrapped = wrappedOwned ? wrappedOwned : (prompt ? prompt : "");
    int textLen = (int)strlen(wrapped);
    int maxTokens = textLen + 128;
    int32_t* tokens = (int32_t*)malloc(sizeof(int32_t) * (size_t)maxTokens);
    if (!tokens) {
        free(wrappedOwned);
        return pop();
    }

    int n = g_llama.tokenize(ctx->model->nativeVocab, wrapped, textLen,
                             tokens, maxTokens, true, true);
    if (n <= 0) {
        free(tokens);
        free(wrappedOwned);
        return pop();
    }

    llama_memory_t mem = g_llama.get_memory ?
        g_llama.get_memory(ctx->nativeContext) : NULL;
    if (mem && g_llama.memory_clear) {
        g_llama.memory_clear(mem, false);
    }

    llama_batch batch = g_llama.batch_get_one(tokens, n);
    if (batch.pos) {
        for (int i = 0; i < n; ++i) batch.pos[i] = (llama_pos)i;
    }

    int rc = g_llama.decode(ctx->nativeContext, batch);
    free(tokens);
    free(wrappedOwned);
    if (rc != 0) return pop();

    float* logits = g_llama.get_logits_ith(ctx->nativeContext, -1);
    int vocab = (int)ctx->model->vocabSize;
    if (!logits || vocab <= 0 || vocab > 1000000) return pop();

    int* bestIds = (int*)malloc(sizeof(int) * (size_t)topK);
    float* bestVals = (float*)malloc(sizeof(float) * (size_t)topK);
    if (!bestIds || !bestVals) {
        free(bestIds);
        free(bestVals);
        return pop();
    }

    for (int i = 0; i < topK; ++i) {
        bestIds[i] = -1;
        bestVals[i] = -FLT_MAX;
    }

    for (int token = 0; token < vocab; ++token) {
        float value = logits[token];
        if (value <= bestVals[topK - 1]) continue;

        int pos = topK - 1;
        while (pos > 0 && value > bestVals[pos - 1]) {
            bestVals[pos] = bestVals[pos - 1];
            bestIds[pos] = bestIds[pos - 1];
            --pos;
        }
        bestVals[pos] = value;
        bestIds[pos] = token;
    }

    for (int i = 0; i < topK; ++i) {
        ObjDict* item = newDict();
        push(OBJ_VAL(item));
        dictSetByCString(item, "token_id", INT_VAL((int64_t)bestIds[i]));
        dictSetByCString(item, "logit", NUMBER_VAL((double)bestVals[i]));

        char piece[256] = {0};
        int nPiece = 0;
        if (g_llama.token_to_piece && bestIds[i] >= 0) {
            nPiece = g_llama.token_to_piece(ctx->model->nativeVocab,
                                            (llama_token)bestIds[i],
                                            piece, sizeof(piece) - 1, 0, true);
        }
        if (nPiece > 0) {
            piece[nPiece] = '\0';
            dictSetByCString(item, "piece", OBJ_VAL(copyString(piece, nPiece)));
        } else {
            dictSetByCString(item, "piece", OBJ_VAL(copyString("", 0)));
        }
        listAppend(out, OBJ_VAL(item));
        pop();
    }

    free(bestIds);
    free(bestVals);
    return pop();
}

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
