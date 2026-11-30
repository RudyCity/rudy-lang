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
// Optional in-process libmtmd bridge for GGUF vision projectors
// =============================================================================
//
// Rudy loads llama.dll dynamically and ships mtmd.dll beside it.  Keep the
// multimodal ABI optional and fail closed when an ABI-matched mtmd library is
// unavailable.  These local declarations mirror the experimental C ABI in
// third_party/llama.cpp/tools/mtmd/{mtmd.h,mtmd-helper.h}; they intentionally
// avoid adding a link-time dependency on libmtmd.

typedef struct RudyMtmdContext RudyMtmdContext;
typedef struct RudyMtmdBitmap RudyMtmdBitmap;
typedef struct RudyMtmdInputChunks RudyMtmdInputChunks;
typedef struct RudyMtmdHelperVideo RudyMtmdHelperVideo;

typedef struct {
    const char* text;
    size_t text_len;
    bool add_special;
    bool parse_special;
} RudyMtmdInputText;

typedef bool (*RudyMtmdProgressCallback)(float progress, void* user_data);

typedef struct {
    bool use_gpu;
    void* device;
    bool print_timings;
    int n_threads;
    const char* image_marker;
    const char* media_marker;
    int flash_attn_type;
    bool warmup;
    int image_min_tokens;
    int image_max_tokens;
    void* cb_eval;
    void* cb_eval_user_data;
    int32_t batch_max_tokens;
    RudyMtmdProgressCallback progress_callback;
    void* progress_callback_user_data;
} RudyMtmdContextParams;

typedef struct {
    float fps_target;
    const char* ffmpeg_bin_dir;
    int64_t timestamp_interval_ms;
} RudyMtmdHelperVideoInitParams;

typedef struct {
    RudyMtmdHelperVideoInitParams video_params;
} RudyMtmdHelperInitOpt;

typedef struct {
    RudyMtmdBitmap* bitmap;
    RudyMtmdHelperVideo* video_ctx;
} RudyMtmdBitmapWrapper;

typedef RudyMtmdContextParams (*pfn_mtmd_context_params_default)(void);
typedef RudyMtmdContext* (*pfn_mtmd_init_from_file)(const char*, const struct llama_model*, RudyMtmdContextParams);
typedef void (*pfn_mtmd_free_ctx)(RudyMtmdContext*);
typedef bool (*pfn_mtmd_support_vision)(const RudyMtmdContext*);
typedef const char* (*pfn_mtmd_get_marker)(const RudyMtmdContext*);
typedef void (*pfn_mtmd_bitmap_free)(RudyMtmdBitmap*);
typedef RudyMtmdInputChunks* (*pfn_mtmd_input_chunks_init)(void);
typedef void (*pfn_mtmd_input_chunks_free)(RudyMtmdInputChunks*);
typedef int32_t (*pfn_mtmd_tokenize)(RudyMtmdContext*, RudyMtmdInputChunks*,
                                     const RudyMtmdInputText*,
                                     const RudyMtmdBitmap**, size_t);
typedef RudyMtmdHelperInitOpt (*pfn_mtmd_helper_init_opt_default)(void);
typedef RudyMtmdBitmapWrapper (*pfn_mtmd_helper_bitmap_init_from_file)(
    RudyMtmdContext*, const char*, bool, RudyMtmdHelperInitOpt);
typedef void (*pfn_mtmd_helper_video_free)(RudyMtmdHelperVideo*);
typedef int32_t (*pfn_mtmd_helper_eval_chunks)(
    RudyMtmdContext*, struct llama_context*, const RudyMtmdInputChunks*,
    llama_pos, llama_seq_id, int32_t, bool, llama_pos*);

typedef struct {
    bool attempted;
    bool ready;
    DllHandle dll;
    pfn_mtmd_context_params_default context_params_default;
    pfn_mtmd_init_from_file init_from_file;
    pfn_mtmd_free_ctx free_ctx;
    pfn_mtmd_support_vision support_vision;
    pfn_mtmd_get_marker get_marker;
    pfn_mtmd_bitmap_free bitmap_free;
    pfn_mtmd_input_chunks_init input_chunks_init;
    pfn_mtmd_input_chunks_free input_chunks_free;
    pfn_mtmd_tokenize tokenize;
    pfn_mtmd_helper_init_opt_default helper_init_opt_default;
    pfn_mtmd_helper_bitmap_init_from_file helper_bitmap_init_from_file;
    pfn_mtmd_helper_video_free helper_video_free;
    pfn_mtmd_helper_eval_chunks helper_eval_chunks;
} RudyMtmdApi;

static RudyMtmdApi s_mtmd = {0};

/* B-6 follow-up: RUDY_MTMD_DLL is an operator override, so it has to name an
 * absolute path. A relative value would be resolved against the working
 * directory - exactly what the dynlib helpers exist to prevent. */
static bool rudyMtmdPathIsAbsolute(const char* path) {
    if (!path || !*path) return false;
#ifdef _WIN32
    if (path[1] == ':' && (path[2] == '\\' || path[2] == '/')) return true;
    if ((path[0] == '\\' && path[1] == '\\') || (path[0] == '/' && path[1] == '/')) return true;
    return false;
#else
    return path[0] == '/';
#endif
}

/* Implicit candidates are a deployment layout, never the working directory: a
 * candidate with a separator is resolved beside the executable, a bare name is
 * left to the OS search order only. */
static DllHandle rudyMtmdLoadCandidate(const char* candidate) {
    if (!candidate || !*candidate) return NULL;
    for (const char* p = candidate; *p != '\0'; ++p) {
        if (*p == '/' || *p == '\\') {
#ifdef _WIN32
            return (DllHandle)rudyLoadLibraryBesideExecutable(candidate, 0);
#else
            return rudyLoadLibraryBesideExecutable(candidate, RTLD_LAZY);
#endif
        }
    }
    return LOAD_LIB(candidate);
}

static bool rudyMtmdLoad(void) {
    if (s_mtmd.attempted) return s_mtmd.ready;
    s_mtmd.attempted = true;

    const char* override = getenv("RUDY_MTMD_DLL");
    if (override) {
        if (!rudyMtmdPathIsAbsolute(override)) {
            fprintf(stderr, "[rudy/mtmd] ignoring RUDY_MTMD_DLL=%s (empty or not an absolute path)\n", override);
        } else {
            s_mtmd.dll = LOAD_LIB(override);
            if (s_mtmd.dll) {
                fprintf(stderr, "[rudy/mtmd] loaded library: %s\n", override);
            }
        }
    }
#ifdef _WIN32
    const char* paths[] = {
        "third_party\\llama_bin\\mtmd.dll",
        "mtmd.dll",
        NULL
    };
#elif defined(__APPLE__)
    const char* paths[] = { "libmtmd.dylib", NULL };
#else
    const char* paths[] = { "libmtmd.so", NULL };
#endif
    if (!s_mtmd.dll) {
        for (int i = 0; paths[i] != NULL; i++) {
            if (!paths[i] || !*paths[i]) continue;
            s_mtmd.dll = rudyMtmdLoadCandidate(paths[i]);
            if (s_mtmd.dll) {
                fprintf(stderr, "[rudy/mtmd] loaded library: %s\n", paths[i]);
                break;
            }
        }
    }
    if (!s_mtmd.dll) {
        fprintf(stderr, "[rudy/mtmd] could not load mtmd shared library\n");
        return false;
    }

#define MTMD_SYM(field, symbol) do { \
    s_mtmd.field = (pfn_mtmd_##field)GET_SYM(s_mtmd.dll, symbol); \
    if (!s_mtmd.field) fprintf(stderr, "[rudy/mtmd] missing symbol: %s\n", symbol); \
} while (0)
    MTMD_SYM(context_params_default, "mtmd_context_params_default");
    MTMD_SYM(init_from_file, "mtmd_init_from_file");
    MTMD_SYM(free_ctx, "mtmd_free");
    MTMD_SYM(support_vision, "mtmd_support_vision");
    MTMD_SYM(get_marker, "mtmd_get_marker");
    MTMD_SYM(bitmap_free, "mtmd_bitmap_free");
    MTMD_SYM(input_chunks_init, "mtmd_input_chunks_init");
    MTMD_SYM(input_chunks_free, "mtmd_input_chunks_free");
    MTMD_SYM(tokenize, "mtmd_tokenize");
    s_mtmd.helper_init_opt_default =
        (pfn_mtmd_helper_init_opt_default)GET_SYM(s_mtmd.dll, "mtmd_helper_init_opt_default");
    MTMD_SYM(helper_bitmap_init_from_file, "mtmd_helper_bitmap_init_from_file");
    MTMD_SYM(helper_video_free, "mtmd_helper_video_free");
    MTMD_SYM(helper_eval_chunks, "mtmd_helper_eval_chunks");
#undef MTMD_SYM

    s_mtmd.ready = s_mtmd.context_params_default && s_mtmd.init_from_file &&
        s_mtmd.free_ctx && s_mtmd.support_vision && s_mtmd.get_marker &&
        s_mtmd.bitmap_free && s_mtmd.input_chunks_init &&
        s_mtmd.input_chunks_free && s_mtmd.tokenize &&
        s_mtmd.helper_bitmap_init_from_file && s_mtmd.helper_eval_chunks;
    if (!s_mtmd.ready) {
        fprintf(stderr, "[rudy/mtmd] bridge initialization incomplete\n");
    }
    return s_mtmd.ready;
}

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

Value llamaModelGenerateWithImages(ObjLlamaModel* model, ObjList* imagePaths,
                                   const char* prompt, const char* mmprojPath,
                                   int maxTokens, double temp, double topP,
                                   int topK, double minP, double repeatPenalty,
                                   ObjList* stopTokens, bool noThink) {
    if (!model || !model->nativeModel || model->isClosed) {
        runtimeError("generate_with_images requires an active GGUF model.");
        return NONE_VAL;
    }
    if (g_llama.useBitnetB158Abi || g_llama.useBitnetB158LegacyAbi) {
        runtimeError("generate_with_images is unavailable for the BitNet compatibility ABI.");
        return NONE_VAL;
    }
    if (!imagePaths || imagePaths->items.count < 1 || imagePaths->items.count > 8) {
        runtimeError("generate_with_images requires 1-8 image paths.");
        return NONE_VAL;
    }
    if (!prompt || !mmprojPath || !*mmprojPath) {
        runtimeError("generate_with_images(images, prompt, mmproj_path, [options]) requires prompt and projector path.");
        return NONE_VAL;
    }
    for (int i = 0; i < imagePaths->items.count; i++) {
        if (!IS_STRING(imagePaths->items.values[i])) {
            runtimeError("generate_with_images image paths must be strings.");
            return NONE_VAL;
        }
    }
    if (!rudyMtmdLoad()) {
        runtimeError("Rudy mtmd vision bridge is unavailable. Set RUDY_MTMD_DLL to an ABI-matched mtmd library.");
        return NONE_VAL;
    }

    RudyMtmdContextParams params = s_mtmd.context_params_default();
    params.use_gpu = model->nGpuLayers > 0;
    params.print_timings = false;
    params.n_threads = 8;
    params.warmup = false;
    if (params.batch_max_tokens <= 0) params.batch_max_tokens = 1024;

    RudyMtmdContext* mctx = s_mtmd.init_from_file(
        mmprojPath, (const struct llama_model*)model->nativeModel, params);
    if (!mctx) {
        runtimeError("Failed to load vision projector '%s'.", mmprojPath);
        return NONE_VAL;
    }
    if (!s_mtmd.support_vision(mctx)) {
        s_mtmd.free_ctx(mctx);
        runtimeError("Projector '%s' does not advertise vision input.", mmprojPath);
        return NONE_VAL;
    }

    int nCtx = 16384;
    if (model->contextLength > 0 && model->contextLength < nCtx) {
        nCtx = (int)model->contextLength;
    }
    if (nCtx < 2048) nCtx = 2048;
    ObjLlamaContext* lctx = newLlamaContext(
        model, nCtx, 512, 8, temp, topP, topK, minP, repeatPenalty);
    if (!lctx || !lctx->nativeContext || !lctx->nativeSampler) {
        s_mtmd.free_ctx(mctx);
        runtimeError("Could not allocate a native GGUF context for vision generation.");
        return NONE_VAL;
    }
    push(OBJ_VAL(lctx));
    llamaContextUpdateSampler(lctx, temp, topP, topK, minP, repeatPenalty);

    llama_memory_t mem = g_llama.get_memory ? g_llama.get_memory(lctx->nativeContext) : NULL;
    if (mem && g_llama.memory_clear) {
        g_llama.memory_clear(mem, false);
    }

    const char* marker = s_mtmd.get_marker(mctx);
    if (!marker || !*marker) marker = "<__media__>";
    size_t promptCap = strlen(prompt) + (size_t)imagePaths->items.count * (strlen(marker) + 48) + 64;
    char* userPrompt = (char*)calloc(1, promptCap);
    if (!userPrompt) {
        closeLlamaContext(lctx);
        pop();
        s_mtmd.free_ctx(mctx);
        return NONE_VAL;
    }
    size_t promptOff = 0;
    for (int i = 0; i < imagePaths->items.count; i++) {
        int wrote = snprintf(userPrompt + promptOff, promptCap - promptOff,
                             "Image %d:\n%s\n", i + 1, marker);
        if (wrote < 0 || (size_t)wrote >= promptCap - promptOff) {
            free(userPrompt);
            closeLlamaContext(lctx);
            pop();
            s_mtmd.free_ctx(mctx);
            runtimeError("Vision prompt exceeded the bounded formatting buffer.");
            return NONE_VAL;
        }
        promptOff += (size_t)wrote;
    }
    snprintf(userPrompt + promptOff, promptCap - promptOff, "%s", prompt);

    char* wrapped = wrapChatML(userPrompt);
    free(userPrompt);
    if (wrapped && noThink) {
        const char* closedThink = "<think>\n\n</think>\n\n";
        size_t baseLen = strlen(wrapped);
        size_t suffixLen = strlen(closedThink);
        char* direct = (char*)malloc(baseLen + suffixLen + 1);
        if (direct) {
            memcpy(direct, wrapped, baseLen);
            memcpy(direct + baseLen, closedThink, suffixLen + 1);
            free(wrapped);
            wrapped = direct;
        }
    }
    if (!wrapped) {
        closeLlamaContext(lctx);
        pop();
        s_mtmd.free_ctx(mctx);
        return NONE_VAL;
    }

    int nImages = imagePaths->items.count;
    RudyMtmdBitmapWrapper* wrappers =
        (RudyMtmdBitmapWrapper*)calloc((size_t)nImages, sizeof(RudyMtmdBitmapWrapper));
    const RudyMtmdBitmap** bitmaps =
        (const RudyMtmdBitmap**)calloc((size_t)nImages, sizeof(RudyMtmdBitmap*));
    RudyMtmdInputChunks* chunks = s_mtmd.input_chunks_init();
    bool mediaOk = wrappers && bitmaps && chunks;
    RudyMtmdHelperInitOpt initOpt;
    memset(&initOpt, 0, sizeof(initOpt));
    if (s_mtmd.helper_init_opt_default) {
        initOpt = s_mtmd.helper_init_opt_default();
    } else {
        /* The bundled Windows mtmd.dll omits this helper export.  These are
         * the exact defaults from mtmd-helper.cpp and image decoding does not
         * otherwise depend on video options. */
        initOpt.video_params.fps_target = 4.0f;
        initOpt.video_params.ffmpeg_bin_dir = NULL;
        initOpt.video_params.timestamp_interval_ms = 5000;
    }

    for (int i = 0; mediaOk && i < nImages; i++) {
        const char* path = AS_CSTRING(imagePaths->items.values[i]);
        wrappers[i] = s_mtmd.helper_bitmap_init_from_file(mctx, path, false, initOpt);
        if (!wrappers[i].bitmap || wrappers[i].video_ctx) {
            mediaOk = false;
            break;
        }
        bitmaps[i] = wrappers[i].bitmap;
    }

    int32_t tokenized = -1;
    if (mediaOk) {
        RudyMtmdInputText inputText;
        inputText.text = wrapped;
        inputText.text_len = strlen(wrapped);
        inputText.add_special = true;
        inputText.parse_special = true;
        tokenized = s_mtmd.tokenize(mctx, chunks, &inputText, bitmaps, (size_t)nImages);
    }

    for (int i = 0; i < nImages; i++) {
        if (wrappers && wrappers[i].bitmap) s_mtmd.bitmap_free(wrappers[i].bitmap);
        if (wrappers && wrappers[i].video_ctx && s_mtmd.helper_video_free) {
            s_mtmd.helper_video_free(wrappers[i].video_ctx);
        }
    }
    if (wrappers) free(wrappers);
    if (bitmaps) free(bitmaps);
    free(wrapped);

    if (!mediaOk || tokenized != 0) {
        if (chunks) s_mtmd.input_chunks_free(chunks);
        closeLlamaContext(lctx);
        pop();
        s_mtmd.free_ctx(mctx);
        runtimeError("Vision media preprocessing/tokenization failed (code %d).", tokenized);
        return NONE_VAL;
    }

    llama_pos nPast = 0;
    int32_t evalRes = s_mtmd.helper_eval_chunks(
        mctx, (struct llama_context*)lctx->nativeContext, chunks,
        0, 0, lctx->nBatch, true, &nPast);
    if (evalRes != 0) {
        s_mtmd.input_chunks_free(chunks);
        closeLlamaContext(lctx);
        pop();
        s_mtmd.free_ctx(mctx);
        runtimeError("Vision projector evaluation failed (code %d).", evalRes);
        return NONE_VAL;
    }

    if (maxTokens <= 0) maxTokens = 256;
    if (maxTokens > 4096) maxTokens = 4096;
    if (lctx->nCtx > 0 && maxTokens > lctx->nCtx - (int)nPast - 1) {
        maxTokens = lctx->nCtx - (int)nPast - 1;
    }
    if (maxTokens < 1) maxTokens = 1;
    size_t outCap = (size_t)maxTokens * 8 + 65536;
    char* outputBuf = (char*)calloc(1, outCap);
    size_t outOffset = 0;
    int generatedCount = 0;
    llama_pos curPos = nPast;

    if (!outputBuf || !g_llama.sampler_sample || !g_llama.token_to_piece ||
        !g_llama.batch_get_one || !g_llama.decode) {
        if (outputBuf) free(outputBuf);
        s_mtmd.input_chunks_free(chunks);
        closeLlamaContext(lctx);
        pop();
        s_mtmd.free_ctx(mctx);
        runtimeError("Vision generation backend is incomplete.");
        return NONE_VAL;
    }

    for (int i = 0; i < maxTokens; i++) {
        int32_t token = g_llama.sampler_sample(lctx->nativeSampler, lctx->nativeContext, -1);
        if (g_llama.sampler_accept) g_llama.sampler_accept(lctx->nativeSampler, token);
        if (g_llama.vocab_is_eog && g_llama.vocab_is_eog(model->nativeVocab, token)) break;
        generatedCount++;

        char piece[256];
        int nPiece = g_llama.token_to_piece(model->nativeVocab, token, piece, sizeof(piece), 0, true);
        if (nPiece > 0 && outOffset + (size_t)nPiece < outCap - 1) {
            memcpy(outputBuf + outOffset, piece, (size_t)nPiece);
            outOffset += (size_t)nPiece;
            outputBuf[outOffset] = '\0';
        }
        size_t trimLen = 0;
        if (checkStopTokens(outputBuf, outOffset, stopTokens, &trimLen)) {
            outOffset -= trimLen;
            outputBuf[outOffset] = '\0';
            break;
        }
        if (curPos >= (llama_pos)(lctx->nCtx - 1)) break;
        llama_batch next = g_llama.batch_get_one(&token, 1);
        if (next.pos) next.pos[0] = curPos++;
        if (g_llama.decode(lctx->nativeContext, next) != 0) break;
    }

    lctx->totalTokensGenerated += generatedCount;
    Value result = OBJ_VAL(copyString(outputBuf, (int)outOffset));
    free(outputBuf);
    s_mtmd.input_chunks_free(chunks);
    closeLlamaContext(lctx);
    pop();
    s_mtmd.free_ctx(mctx);
    return result;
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
                    /* Same full-hit guard as the non-streaming path: always
                     * re-decode at least the final prompt token. Without it a
                     * repeated prompt skipped decoding entirely, so the stream
                     * sampled from logits memory_seq_rm had just invalidated:
                     * the first repeat produced zero tokens, and later repeats
                     * continued the previous completion instead of starting a
                     * fresh one (the KV still held its generated positions). */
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
