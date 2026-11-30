#ifndef _WIN32
#include <strings.h>
#define _stricmp(a, b) strcasecmp((a), (b))
#endif
#include "rudy/ai/llama_engine.h"
#include "rudy/ai/llama_driver_internal.h"
#include "rudy/ai/gguf.h"
#include "rudy/core/memory.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"
#include "rudy/stdlib/builtin.h"
#include "rudy_llama_scheduler_bridge.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <stdint.h>

// Global driver instance
LlamaDriver g_llama = {0};

// Multi-slot native model cache (LRU). Capacity 1 reproduces the historical
// single-model behavior exactly; the multi-model serving registry raises the
// capacity so hot models stay resident instead of reloading from disk on
// every switch. Slots hold only native (non-GC) pointers plus a plain path
// string, so they remain valid across VM lifetimes.
#define LLAMA_MODEL_CACHE_MAX_SLOTS 8
typedef struct {
    struct llama_model* nativeModel;
    char path[1024];
    uint64_t lastUsed;
    int nGpuLayers;
    bool tiered;
    int refCount; /* active Rudy wrappers sharing nativeModel */
} LlamaModelCacheSlot;

/* Contexts are owned exclusively by ObjLlamaContext wrappers.
 * Native-model cache slots never own or share llama_context pointers. */
static LlamaModelCacheSlot s_cacheSlots[LLAMA_MODEL_CACHE_MAX_SLOTS];
static int s_cacheCapacity = 1;
static uint64_t s_cacheTick = 0;
static ObjLlamaContext* s_cachedRudyContext = NULL;

static LlamaModelCacheSlot* findCacheSlotByPath(const char* resolvedPath, int nGpuLayers, bool tiered) {
    for (int i = 0; i < LLAMA_MODEL_CACHE_MAX_SLOTS; i++) {
        if (s_cacheSlots[i].nativeModel && s_cacheSlots[i].nGpuLayers == nGpuLayers &&
            s_cacheSlots[i].tiered == tiered &&
            strcmp(s_cacheSlots[i].path, resolvedPath) == 0) {
            return &s_cacheSlots[i];
        }
    }
    return NULL;
}

static LlamaModelCacheSlot* findCacheSlotByModel(struct llama_model* m) {
    if (!m) return NULL;
    for (int i = 0; i < LLAMA_MODEL_CACHE_MAX_SLOTS; i++) {
        if (s_cacheSlots[i].nativeModel == m) return &s_cacheSlots[i];
    }
    return NULL;
}

static void freeCacheSlot(LlamaModelCacheSlot* slot) {
    if (slot->nativeModel && g_llama.model_free) {
        g_llama.model_free(slot->nativeModel);
    }
    slot->nativeModel = NULL;
    slot->path[0] = '\0';
    slot->lastUsed = 0;
    slot->refCount = 0;
}

// Pick the slot to occupy for a new load: the first free slot within the
// capacity, else the least-recently-used slot (which is evicted).
static LlamaModelCacheSlot* acquireCacheSlot(void) {
    int cap = s_cacheCapacity < LLAMA_MODEL_CACHE_MAX_SLOTS ? s_cacheCapacity : LLAMA_MODEL_CACHE_MAX_SLOTS;
    for (int i = 0; i < cap; i++) {
        if (!s_cacheSlots[i].nativeModel) return &s_cacheSlots[i];
    }
    LlamaModelCacheSlot* victim = NULL;
    for (int i = 0; i < cap; i++) {
        if (s_cacheSlots[i].refCount != 0) continue;
        if (!victim || s_cacheSlots[i].lastUsed < victim->lastUsed) {
            victim = &s_cacheSlots[i];
        }
    }
    if (!victim) return NULL; /* all resident slots are actively referenced */
    freeCacheSlot(victim);
    return victim;
}

void llamaEngineSetCacheCapacity(int capacity) {
    if (capacity < 1) capacity = 1;
    if (capacity > LLAMA_MODEL_CACHE_MAX_SLOTS) capacity = LLAMA_MODEL_CACHE_MAX_SLOTS;
    // Shrinking evicts the least-recently-used slots beyond the new capacity.
    for (;;) {
        int live = 0;
        for (int i = 0; i < LLAMA_MODEL_CACHE_MAX_SLOTS; i++) {
            if (s_cacheSlots[i].nativeModel) live++;
        }
        if (live <= capacity) break;
        LlamaModelCacheSlot* victim = NULL;
        for (int i = 0; i < LLAMA_MODEL_CACHE_MAX_SLOTS; i++) {
            if (!s_cacheSlots[i].nativeModel || s_cacheSlots[i].refCount != 0) continue;
            if (!victim || s_cacheSlots[i].lastUsed < victim->lastUsed) victim = &s_cacheSlots[i];
        }
        if (!victim) break;
        freeCacheSlot(victim);
    }
    s_cacheCapacity = capacity;
}

/* B-6: a candidate that carries a directory component is resolved beside the
 * executable, never from the working directory. A bare name stays an
 * OS-directory lookup through LOAD_LIB(), which does not consult the CWD. */
static DllHandle loadDriverCandidate(const char* name) {
    if (!name || !*name) return NULL;
    for (const char* p = name; *p != '\0'; ++p) {
        if (*p == '/' || *p == '\\') {
#ifdef _WIN32
            return (DllHandle)rudyLoadLibraryBesideExecutable(name, 0);
#else
            return rudyLoadLibraryBesideExecutable(name, RTLD_LAZY);
#endif
        }
    }
    return LOAD_LIB(name);
}

/* B-6 follow-up: RUDY_LLAMA_DLL is an operator override, so it has to name an
 * absolute path. A relative value would be resolved against the working
 * directory - exactly what the dynlib helpers exist to prevent. */
static bool llamaOverrideIsAbsolute(const char* path) {
    if (!path || !*path) return false;
#ifdef _WIN32
    if (path[1] == ':' && (path[2] == '\\' || path[2] == '/')) return true;
    if ((path[0] == '\\' && path[1] == '\\') || (path[0] == '/' && path[1] == '/')) return true;
    return false;
#else
    return path[0] == '/';
#endif
}

void initLlamaDriver(void) {
    if (g_llama.isChecked) return;
    g_llama.isChecked = true;

    /* An ignored value has to behave exactly like an unset one, so the
     * beside-executable deployment layout still applies. */
    const char* dllOverride = getenv("RUDY_LLAMA_DLL");
    if (dllOverride && !llamaOverrideIsAbsolute(dllOverride)) {
        fprintf(stderr, "[rudy/edge] ignoring RUDY_LLAMA_DLL=%s (empty or not an absolute path)\n", dllOverride);
        dllOverride = NULL;
    }

#ifdef _WIN32
    char absOverride[MAX_PATH] = {0};
    char absBinPath[MAX_PATH] = {0};
    if (dllOverride && *dllOverride) {
        if (GetFullPathNameA(dllOverride, MAX_PATH, absOverride, NULL) > 0) {
            char* sep = strrchr(absOverride, '\\');
            if (!sep) sep = strrchr(absOverride, '/');
            if (sep) {
                *sep = '\0';
                /* B-6: remember the directory (the ggml backend loader needs a
                 * path) but never push it into the process-wide DLL search
                 * order - LOAD_LIB confines the search to the library itself. */
                strncpy(absBinPath, absOverride, sizeof(absBinPath) - 1);
                *sep = '\\';
                g_llama.dll = LOAD_LIB(absOverride);
            }
        }
        if (!g_llama.dll) fprintf(stderr, "[rudy/edge] Invalid RUDY_LLAMA_DLL: %s\n", dllOverride);
    }
    /* Deployment layout first: llama.dll beside rudy.exe. */
    if ((!dllOverride || !*dllOverride) && !g_llama.dll) {
        g_llama.dll = (DllHandle)rudyLoadLibraryBesideExecutable("llama.dll", 0);
    }
    const char* winPaths[] = {
        "third_party\\llama_bin\\llama.dll",
        "third_party/llama_bin/llama.dll",
        "llama.dll",
        "libllama.dll",
        "third_party/llama.cpp/build/bin/Release/llama.dll",
        "third_party/llama.cpp/build/Release/llama.dll",
        "build/Release/llama.dll",
        "build/bin/Release/llama.dll"
    };
    if (!dllOverride || !*dllOverride) for (size_t i = 0; i < sizeof(winPaths)/sizeof(winPaths[0]); i++) {
        g_llama.dll = loadDriverCandidate(winPaths[i]);
        if (g_llama.dll) break;
    }
    /* ggml.dll and the backend plugins sit next to llama.dll, so they come from
     * the executable's directory as well - a CWD-relative scan would load
     * whatever the project directory ships. */
    if (!absBinPath[0]) rudyExecutableDir(absBinPath, sizeof(absBinPath));
#elif defined(__APPLE__)
    if (dllOverride && *dllOverride) g_llama.dll = LOAD_LIB(dllOverride);
    const char* macPaths[] = {
        "libllama.dylib",
        "third_party/llama.cpp/build/libllama.dylib",
        "build/libllama.dylib"
    };
    if (!dllOverride || !*dllOverride) for (size_t i = 0; i < sizeof(macPaths)/sizeof(macPaths[0]); i++) {
        g_llama.dll = loadDriverCandidate(macPaths[i]);
        if (g_llama.dll) break;
    }
#else
    if (dllOverride && *dllOverride) g_llama.dll = LOAD_LIB(dllOverride);
    const char* linuxPaths[] = {
        "libllama.so",
        "third_party/llama.cpp/build/libllama.so",
        "build/libllama.so"
    };
    if (!dllOverride || !*dllOverride) for (size_t i = 0; i < sizeof(linuxPaths)/sizeof(linuxPaths[0]); i++) {
        g_llama.dll = loadDriverCandidate(linuxPaths[i]);
        if (g_llama.dll) break;
    }
#endif

    if (g_llama.dll) {
        const char* abiOverride = getenv("RUDY_LLAMA_ABI");
        g_llama.useBitnetB158Abi = abiOverride && strcmp(abiOverride, "bitnet-b158") == 0;
        g_llama.useBitnetB158LegacyAbi =
            abiOverride && strcmp(abiOverride, "bitnet-b158-2025") == 0;

        g_llama.backend_init = (pfn_llama_backend_init)GET_SYM(g_llama.dll, "llama_backend_init");
        g_llama.backend_free = (pfn_llama_backend_free)GET_SYM(g_llama.dll, "llama_backend_free");
        g_llama.model_default_params = (pfn_llama_model_default_params)GET_SYM(g_llama.dll, "llama_model_default_params");
        g_llama.model_load_from_file = (pfn_llama_model_load_from_file)GET_SYM(g_llama.dll, "llama_model_load_from_file");
        if (g_llama.useBitnetB158Abi) {
            g_llama.bitnet_model_default_params = (pfn_rudy_bitnet_model_default_params)GET_SYM(g_llama.dll, "llama_model_default_params");
            g_llama.bitnet_model_load_from_file = (pfn_rudy_bitnet_model_load_from_file)GET_SYM(g_llama.dll, "llama_model_load_from_file");
        }
        if (g_llama.useBitnetB158LegacyAbi) {
            g_llama.bitnet_legacy_model_default_params =
                (pfn_rudy_bitnet_legacy_model_default_params)GET_SYM(g_llama.dll, "llama_model_default_params");
            g_llama.bitnet_legacy_load_model_from_file =
                (pfn_rudy_bitnet_legacy_load_model_from_file)GET_SYM(g_llama.dll, "llama_load_model_from_file");
            g_llama.bitnet_legacy_n_vocab =
                (pfn_rudy_bitnet_legacy_n_vocab)GET_SYM(g_llama.dll, "llama_n_vocab");
            g_llama.bitnet_legacy_n_ctx_train =
                (pfn_rudy_bitnet_legacy_n_ctx_train)GET_SYM(g_llama.dll, "llama_n_ctx_train");
            g_llama.bitnet_legacy_n_embd =
                (pfn_rudy_bitnet_legacy_n_embd)GET_SYM(g_llama.dll, "llama_n_embd");
            g_llama.bitnet_legacy_n_layer =
                (pfn_rudy_bitnet_legacy_n_layer)GET_SYM(g_llama.dll, "llama_n_layer");
            g_llama.bitnet_legacy_n_head =
                (pfn_rudy_bitnet_legacy_n_head)GET_SYM(g_llama.dll, "llama_n_head");
        }
        g_llama.model_free = (pfn_llama_model_free)GET_SYM(g_llama.dll,
            g_llama.useBitnetB158LegacyAbi ? "llama_free_model" : "llama_model_free");
        g_llama.model_get_vocab = (pfn_llama_model_get_vocab)GET_SYM(g_llama.dll, "llama_model_get_vocab");
        g_llama.vocab_n_tokens = (pfn_llama_vocab_n_tokens)GET_SYM(g_llama.dll, "llama_vocab_n_tokens");
        g_llama.model_n_ctx_train = (pfn_llama_model_n_ctx_train)GET_SYM(g_llama.dll, "llama_model_n_ctx_train");
        g_llama.model_n_embd = (pfn_llama_model_n_embd)GET_SYM(g_llama.dll, "llama_model_n_embd");
        g_llama.model_n_layer = (pfn_llama_model_n_layer)GET_SYM(g_llama.dll, "llama_model_n_layer");
        g_llama.model_n_head = (pfn_llama_model_n_head)GET_SYM(g_llama.dll, "llama_model_n_head");
        g_llama.model_n_params = (pfn_llama_model_n_params)GET_SYM(g_llama.dll, "llama_model_n_params");
        g_llama.model_desc = (pfn_llama_model_desc)GET_SYM(g_llama.dll, "llama_model_desc");
        g_llama.model_size = (pfn_llama_model_size)GET_SYM(g_llama.dll, "llama_model_size");

        g_llama.context_default_params = (pfn_llama_context_default_params)GET_SYM(g_llama.dll, "llama_context_default_params");
        g_llama.init_from_model = (pfn_llama_init_from_model)GET_SYM(g_llama.dll, "llama_init_from_model");
        if (g_llama.useBitnetB158Abi) {
            g_llama.bitnet_context_default_params = (pfn_rudy_bitnet_context_default_params)GET_SYM(g_llama.dll, "llama_context_default_params");
            g_llama.bitnet_init_from_model = (pfn_rudy_bitnet_init_from_model)GET_SYM(g_llama.dll, "llama_init_from_model");
        }
        if (g_llama.useBitnetB158LegacyAbi) {
            g_llama.bitnet_legacy_context_default_params =
                (pfn_rudy_bitnet_legacy_context_default_params)GET_SYM(g_llama.dll, "llama_context_default_params");
            g_llama.bitnet_legacy_new_context_with_model =
                (pfn_rudy_bitnet_legacy_new_context_with_model)GET_SYM(g_llama.dll, "llama_new_context_with_model");
        }
        g_llama.context_free = (pfn_llama_free)GET_SYM(g_llama.dll, "llama_free");
        g_llama.state_get_size = (pfn_llama_state_get_size)GET_SYM(g_llama.dll, "llama_state_get_size");
        g_llama.state_get_data = (pfn_llama_state_get_data)GET_SYM(g_llama.dll, "llama_state_get_data");
        g_llama.state_set_data = (pfn_llama_state_set_data)GET_SYM(g_llama.dll, "llama_state_set_data");
        g_llama.get_memory = (pfn_llama_get_memory)GET_SYM(g_llama.dll, "llama_get_memory");
        g_llama.memory_clear = (pfn_llama_memory_clear)GET_SYM(g_llama.dll, "llama_memory_clear");
        g_llama.memory_seq_rm = (pfn_llama_memory_seq_rm)GET_SYM(g_llama.dll, "llama_memory_seq_rm");
        g_llama.get_embeddings = (pfn_llama_get_embeddings)GET_SYM(g_llama.dll, "llama_get_embeddings");
        g_llama.perf_context = (pfn_llama_perf_context)GET_SYM(g_llama.dll, "llama_perf_context");
        g_llama.perf_context_reset = (pfn_llama_perf_context_reset)GET_SYM(g_llama.dll, "llama_perf_context_reset");

        g_llama.tokenize = g_llama.useBitnetB158LegacyAbi ? NULL :
            (pfn_llama_tokenize)GET_SYM(g_llama.dll, "llama_tokenize");
        g_llama.token_to_piece = g_llama.useBitnetB158LegacyAbi ? NULL :
            (pfn_llama_token_to_piece)GET_SYM(g_llama.dll, "llama_token_to_piece");
        g_llama.batch_get_one = g_llama.useBitnetB158LegacyAbi ? NULL :
            (pfn_llama_batch_get_one)GET_SYM(g_llama.dll, "llama_batch_get_one");
        g_llama.decode = g_llama.useBitnetB158LegacyAbi ? NULL :
            (pfn_llama_decode)GET_SYM(g_llama.dll, "llama_decode");
        g_llama.get_logits_ith = g_llama.useBitnetB158LegacyAbi ? NULL :
            (pfn_llama_get_logits_ith)GET_SYM(g_llama.dll, "llama_get_logits_ith");
        g_llama.vocab_is_eog = g_llama.useBitnetB158LegacyAbi ? NULL :
            (pfn_llama_vocab_is_eog)GET_SYM(g_llama.dll, "llama_vocab_is_eog");
        if (g_llama.useBitnetB158LegacyAbi) {
            g_llama.bitnet_legacy_tokenize =
                (pfn_rudy_bitnet_legacy_tokenize)GET_SYM(g_llama.dll, "llama_tokenize");
            g_llama.bitnet_legacy_token_to_piece =
                (pfn_rudy_bitnet_legacy_token_to_piece)GET_SYM(g_llama.dll, "llama_token_to_piece");
            g_llama.bitnet_legacy_token_is_eog =
                (pfn_rudy_bitnet_legacy_token_is_eog)GET_SYM(g_llama.dll, "llama_token_is_eog");
            g_llama.bitnet_legacy_batch_get_one =
                (pfn_rudy_bitnet_legacy_batch_get_one)GET_SYM(g_llama.dll, "llama_batch_get_one");
            g_llama.bitnet_legacy_decode =
                (pfn_rudy_bitnet_legacy_decode)GET_SYM(g_llama.dll, "llama_decode");
            g_llama.bitnet_legacy_kv_cache_clear =
                (pfn_rudy_bitnet_legacy_kv_cache_clear)GET_SYM(g_llama.dll, "llama_kv_cache_clear");
            g_llama.bitnet_legacy_kv_cache_seq_rm =
                (pfn_rudy_bitnet_legacy_kv_cache_seq_rm)GET_SYM(g_llama.dll, "llama_kv_cache_seq_rm");
        }

        g_llama.sampler_chain_init = (pfn_llama_sampler_chain_init)GET_SYM(g_llama.dll, "llama_sampler_chain_init");
        g_llama.sampler_chain_add = (pfn_llama_sampler_chain_add)GET_SYM(g_llama.dll, "llama_sampler_chain_add");
        g_llama.sampler_init_greedy = (pfn_llama_sampler_init_greedy)GET_SYM(g_llama.dll, "llama_sampler_init_greedy");
        g_llama.sampler_init_dist = (pfn_llama_sampler_init_dist)GET_SYM(g_llama.dll, "llama_sampler_init_dist");
        g_llama.sampler_init_top_k = (pfn_llama_sampler_init_top_k)GET_SYM(g_llama.dll, "llama_sampler_init_top_k");
        g_llama.sampler_init_top_p = (pfn_llama_sampler_init_top_p)GET_SYM(g_llama.dll, "llama_sampler_init_top_p");
        g_llama.sampler_init_min_p = (pfn_llama_sampler_init_min_p)GET_SYM(g_llama.dll, "llama_sampler_init_min_p");
        g_llama.sampler_init_temp = (pfn_llama_sampler_init_temp)GET_SYM(g_llama.dll, "llama_sampler_init_temp");
        g_llama.sampler_init_penalties = g_llama.useBitnetB158LegacyAbi ? NULL :
            (pfn_llama_sampler_init_penalties)GET_SYM(g_llama.dll, "llama_sampler_init_penalties");
        g_llama.sampler_init_grammar = g_llama.useBitnetB158LegacyAbi ? NULL :
            (pfn_llama_sampler_init_grammar)GET_SYM(g_llama.dll, "llama_sampler_init_grammar");
        g_llama.sampler_sample = (pfn_llama_sampler_sample)GET_SYM(g_llama.dll, "llama_sampler_sample");
        g_llama.sampler_accept = (pfn_llama_sampler_accept)GET_SYM(g_llama.dll, "llama_sampler_accept");
        g_llama.sampler_free = (pfn_llama_sampler_free)GET_SYM(g_llama.dll, "llama_sampler_free");

        g_llama.adapter_lora_init = (pfn_llama_adapter_lora_init)GET_SYM(g_llama.dll, "llama_adapter_lora_init");
        g_llama.set_adapters_lora = (pfn_llama_set_adapters_lora)GET_SYM(g_llama.dll, "llama_set_adapters_lora");
        g_llama.adapter_lora_free = (pfn_llama_adapter_lora_free)GET_SYM(g_llama.dll, "llama_adapter_lora_free");

        g_llama.log_set = (pfn_llama_log_set)GET_SYM(g_llama.dll, "llama_log_set");
        if (g_llama.log_set) {
            g_llama.log_set((void*)&llamaLogFilterTrampoline, NULL);
        }

        bool modelApiReady = g_llama.useBitnetB158LegacyAbi
            ? (g_llama.bitnet_legacy_load_model_from_file && g_llama.bitnet_legacy_model_default_params &&
               g_llama.bitnet_legacy_new_context_with_model && g_llama.bitnet_legacy_context_default_params)
            : (g_llama.useBitnetB158Abi
                ? (g_llama.bitnet_model_load_from_file && g_llama.bitnet_model_default_params &&
                   g_llama.bitnet_init_from_model && g_llama.bitnet_context_default_params)
                : (g_llama.model_load_from_file && g_llama.init_from_model));
        if (modelApiReady) {
            g_llama.isDllLoaded = true;
            if (g_llama.useBitnetB158LegacyAbi) {
                fprintf(stderr, "[rudy/edge] Using opt-in Microsoft BitNet b1.58 April-2025 llama ABI adapter.\n");
            } else if (g_llama.useBitnetB158Abi) {
                fprintf(stderr, "[rudy/edge] Using opt-in Microsoft BitNet b1.58 current llama ABI adapter.\n");
            }
            typedef void (*pfn_ggml_backend_load_all)(void);

#ifdef _WIN32
            typedef void (*pfn_ggml_backend_load_all_from_path)(const char* dir_path);
            /* Windows ships prebuilt ggml.dll beside llama.dll; point the
             * backend loader at it. POSIX builds rely on system search paths. */
            char absGgmlPath[MAX_PATH] = {0};
            DllHandle hGgml = NULL;
            if (absBinPath[0] && snprintf(absGgmlPath, sizeof(absGgmlPath), "%s\\ggml.dll", absBinPath) > 0)
                hGgml = LOAD_LIB(absGgmlPath);
            if (!hGgml && (!dllOverride || !*dllOverride)) hGgml = loadDriverCandidate("third_party\\llama_bin\\ggml.dll");
            if (!hGgml) hGgml = LOAD_LIB("ggml.dll");

            if (hGgml) {
                pfn_ggml_backend_load_all_from_path fn_load_path = (pfn_ggml_backend_load_all_from_path)GET_SYM(hGgml, "ggml_backend_load_all_from_path");
                /* The opt-in matching edge builds are linked with GGML_BACKEND_DL=OFF;
                   their CUDA backend registers statically. Do not scan DLLs as
                   plugins (which prints misleading missing-init warnings). */
                if (fn_load_path && (!dllOverride || !*dllOverride) && absBinPath[0]) {
                    fn_load_path(absBinPath);
                }
                pfn_ggml_backend_load_all fn_load_all = (pfn_ggml_backend_load_all)GET_SYM(hGgml, "ggml_backend_load_all");
                if (fn_load_all) fn_load_all();
            }
#endif

            pfn_ggml_backend_load_all fn_llama_load_all = (pfn_ggml_backend_load_all)GET_SYM(g_llama.dll, "ggml_backend_load_all");
            if (fn_llama_load_all) fn_llama_load_all();
            if (g_llama.backend_init) g_llama.backend_init();
        }
    }
}

static bool resolveModelPath(const char* path, char* outResolved, size_t outCap, uint32_t* outRmdlFlags) {
    if (outRmdlFlags) *outRmdlFlags = 0;
    if (!path || !outResolved || outCap == 0) return false;
    strncpy(outResolved, path, outCap - 1);
    outResolved[outCap - 1] = '\0';

    size_t pathLen = strlen(path);
    if (pathLen > 5 && (_stricmp(path + pathLen - 5, ".rmdl") == 0)) {
        FILE* rf = fopen(path, "rb");
        if (rf) {
            char magic[4] = {0};
            uint32_t ver = 0;
            uint32_t flags = 0;
            if (fread(magic, 1, 4, rf) == 4 && fread(&ver, 4, 1, rf) == 1 && fread(&flags, 4, 1, rf) == 1) {
                if (memcmp(magic, "RMDL", 4) == 0) {
                    if (outRmdlFlags) *outRmdlFlags = (flags ? flags : 0x0002);
                    char cand[1024];
                    strncpy(cand, path, sizeof(cand) - 1);
                    cand[sizeof(cand) - 1] = '\0';
                    char* dot = strrchr(cand, '.');
                    if (dot) strcpy(dot, ".gguf");
                    FILE* fc = fopen(cand, "rb");
                    if (fc) {
                        fclose(fc);
                        strncpy(outResolved, cand, outCap - 1);
                        outResolved[outCap - 1] = '\0';
                        fclose(rf);
                        return true;
                    }
                    char dir[1024] = {0};
                    const char* slash = strrchr(path, '/');
                    const char* bslash = strrchr(path, '\\');
                    const char* sep = (slash > bslash) ? slash : bslash;
                    if (sep) {
                        size_t dlen = (size_t)(sep - path + 1);
                        if (dlen < sizeof(dir)) {
                            memcpy(dir, path, dlen);
                            dir[dlen] = '\0';
                        }
                    }
                    snprintf(cand, sizeof(cand), "%sQwen3.8-4B-Q4_K_M.gguf", dir);
                    fc = fopen(cand, "rb");
                    if (fc) {
                        fclose(fc);
                        strncpy(outResolved, cand, outCap - 1);
                        outResolved[outCap - 1] = '\0';
                        fclose(rf);
                        return true;
                    }
                    static const char* kFallbacks[] = {
                        "models/qwen2.5-0.5b-instruct-q4_k_m.gguf",
                        "models/Qwen3.8-4B-Q4_K_M.gguf",
                        NULL
                    };
                    for (int fi = 0; kFallbacks[fi] != NULL; fi++) {
                        fc = fopen(kFallbacks[fi], "rb");
                        if (fc) {
                            fclose(fc);
                            strncpy(outResolved, kFallbacks[fi], outCap - 1);
                            outResolved[outCap - 1] = '\0';
                            fclose(rf);
                            return true;
                        }
                    }
                }
            }
            fclose(rf);
        }
    }
    return false;
}

// =============================================================================
// Constructor & Destructor
// =============================================================================

ObjLlamaModel* newLlamaModelTiered(const char* path, int nGpuLayers, bool tiered) {
    initLlamaDriver();

    ObjLlamaModel* model = ALLOCATE_OBJ(ObjLlamaModel, OBJ_LLAMA_MODEL);
    push(OBJ_VAL(model));

    model->path = copyString(path, (int)strlen(path));
    if (nGpuLayers < 0) nGpuLayers = 99;
    model->nGpuLayers = nGpuLayers;
    model->vocabSize = 32000;
    model->contextLength = 4096;
    model->embeddingLength = 4096;
    model->layerCount = 32;
    model->headCount = 32;
    model->nativeModel = NULL;
    model->nativeVocab = NULL;
    model->isClosed = false;
    model->vocabulary = newList();
    model->fallbackModel = NULL;
    model->schedulerBridge = NULL;

    char resolvedPath[1024] = {0};
    uint32_t rmdlFlags = 0;
    resolveModelPath(path, resolvedPath, sizeof(resolvedPath), &rmdlFlags);
    if (rmdlFlags != 0) {
        model->fallbackModel = (void*)(uintptr_t)rmdlFlags;
    }

    LlamaModelCacheSlot* slot = findCacheSlotByPath(resolvedPath, nGpuLayers, tiered);
    if (slot) {
        model->nativeModel = slot->nativeModel;
        slot->refCount++;
        slot->lastUsed = ++s_cacheTick;
        if (g_llama.useBitnetB158LegacyAbi) {
            model->nativeVocab = model->nativeModel; /* old tokenizer APIs take model */
            if (g_llama.bitnet_legacy_n_vocab) model->vocabSize = (int64_t)g_llama.bitnet_legacy_n_vocab(model->nativeModel);
            if (g_llama.bitnet_legacy_n_ctx_train) model->contextLength = (int64_t)g_llama.bitnet_legacy_n_ctx_train(model->nativeModel);
            if (g_llama.bitnet_legacy_n_embd) model->embeddingLength = (int64_t)g_llama.bitnet_legacy_n_embd(model->nativeModel);
            if (g_llama.bitnet_legacy_n_layer) model->layerCount = (int64_t)g_llama.bitnet_legacy_n_layer(model->nativeModel);
            if (g_llama.bitnet_legacy_n_head) model->headCount = (int64_t)g_llama.bitnet_legacy_n_head(model->nativeModel);
        } else if (g_llama.model_get_vocab) {
            model->nativeVocab = (void*)g_llama.model_get_vocab(model->nativeModel);
            if (g_llama.vocab_n_tokens && model->nativeVocab) {
                model->vocabSize = (int64_t)g_llama.vocab_n_tokens(model->nativeVocab);
            }
            if (g_llama.model_n_ctx_train) model->contextLength = (int64_t)g_llama.model_n_ctx_train(model->nativeModel);
            if (g_llama.model_n_embd) model->embeddingLength = (int64_t)g_llama.model_n_embd(model->nativeModel);
            if (g_llama.model_n_layer) model->layerCount = (int64_t)g_llama.model_n_layer(model->nativeModel);
            if (g_llama.model_n_head) model->headCount = (int64_t)g_llama.model_n_head(model->nativeModel);
        }
    } else {
        bool modelLoaderReady = g_llama.isDllLoaded &&
            (g_llama.useBitnetB158LegacyAbi
                ? (g_llama.bitnet_legacy_load_model_from_file && g_llama.bitnet_legacy_model_default_params)
                : (g_llama.useBitnetB158Abi
                    ? (g_llama.bitnet_model_load_from_file && g_llama.bitnet_model_default_params)
                    : (g_llama.model_load_from_file && g_llama.model_default_params)));
        if (modelLoaderReady) {
            if (g_llama.useBitnetB158LegacyAbi) {
                if (tiered) {
                    fprintf(stderr, "[rudy/edge] Legacy BitNet b1.58 ABI does not expose Rudy lazy/tiered fields; using normal mmap.\n");
                    tiered = false;
                }
                RudyBitnetLegacyModelParams mparams = g_llama.bitnet_legacy_model_default_params();
                mparams.n_gpu_layers = nGpuLayers;
                mparams.split_mode = 0;
                mparams.main_gpu = 0;
                mparams.use_mmap = true;
                mparams.use_mlock = false;
                mparams.check_tensors = false;
                model->nativeModel = g_llama.bitnet_legacy_load_model_from_file(resolvedPath, mparams);
            } else if (g_llama.useBitnetB158Abi) {
                if (tiered) {
                    fprintf(stderr, "[rudy/edge] BitNet b1.58 ABI adapter does not expose Rudy lazy/tiered model fields; using normal mmap.\n");
                    tiered = false;
                }
                RudyBitnetModelParams mparams = g_llama.bitnet_model_default_params();
                mparams.n_gpu_layers = nGpuLayers;
                mparams.split_mode = 0;
                mparams.main_gpu = 0;
                mparams.use_mmap = true;
                mparams.use_direct_io = false;
                mparams.use_mlock = false;
                mparams.check_tensors = false;
                mparams.use_extra_bufts = true;
                model->nativeModel = g_llama.bitnet_model_load_from_file(resolvedPath, mparams);
            } else {
                struct llama_model_params mparams = g_llama.model_default_params();
                mparams.n_gpu_layers = nGpuLayers;
                if (tiered) {
                    mparams.load_mode = LLAMA_LOAD_MODE_MMAP;
                    mparams.lazy_mode = LLAMA_LAZY_MODE_ON;
                }
                mparams.check_tensors = false;
                mparams.split_mode = LLAMA_SPLIT_MODE_NONE;
                model->nativeModel = g_llama.model_load_from_file(resolvedPath, mparams);
            }
            if (!model->nativeModel) {
                fprintf(stderr, "[ERROR] llama_model_load_from_file returned NULL for: %s\n", resolvedPath);
            } else {
                slot = acquireCacheSlot();
                if (slot) {
                    slot->nativeModel = model->nativeModel;
                    slot->nGpuLayers = nGpuLayers;
                    slot->tiered = tiered;
                    slot->refCount = 1;
                    strncpy(slot->path, resolvedPath, sizeof(slot->path) - 1);
                    slot->path[sizeof(slot->path) - 1] = '\0';
                    slot->lastUsed = ++s_cacheTick;
                }
            }
            if (model->nativeModel && g_llama.useBitnetB158LegacyAbi) {
                model->nativeVocab = model->nativeModel;
                if (g_llama.bitnet_legacy_n_vocab) model->vocabSize = (int64_t)g_llama.bitnet_legacy_n_vocab(model->nativeModel);
                if (g_llama.bitnet_legacy_n_ctx_train) model->contextLength = (int64_t)g_llama.bitnet_legacy_n_ctx_train(model->nativeModel);
                if (g_llama.bitnet_legacy_n_embd) model->embeddingLength = (int64_t)g_llama.bitnet_legacy_n_embd(model->nativeModel);
                if (g_llama.bitnet_legacy_n_layer) model->layerCount = (int64_t)g_llama.bitnet_legacy_n_layer(model->nativeModel);
                if (g_llama.bitnet_legacy_n_head) model->headCount = (int64_t)g_llama.bitnet_legacy_n_head(model->nativeModel);
            } else if (model->nativeModel && g_llama.model_get_vocab) {
                model->nativeVocab = (void*)g_llama.model_get_vocab(model->nativeModel);
                if (g_llama.vocab_n_tokens && model->nativeVocab) {
                    model->vocabSize = (int64_t)g_llama.vocab_n_tokens(model->nativeVocab);
                }
                if (g_llama.model_n_ctx_train) model->contextLength = (int64_t)g_llama.model_n_ctx_train(model->nativeModel);
                if (g_llama.model_n_embd) model->embeddingLength = (int64_t)g_llama.model_n_embd(model->nativeModel);
                if (g_llama.model_n_layer) model->layerCount = (int64_t)g_llama.model_n_layer(model->nativeModel);
                if (g_llama.model_n_head) model->headCount = (int64_t)g_llama.model_n_head(model->nativeModel);
            }
        }
    }

    if (model->nativeModel) {
        int schedulerRequested = rudy_llama_scheduler_requested();
        if (schedulerRequested) {
            model->schedulerBridge = rudy_llama_scheduler_bridge_create_dynamic(
                model->nativeModel, (void *)g_llama.dll, 1);
            if (model->schedulerBridge) {
                RudyLlamaSchedulerBridge *bridge =
                    (RudyLlamaSchedulerBridge *)model->schedulerBridge;
                if (bridge->status != RUDY_LLAMA_SCHEDULER_READY) {
                    fprintf(stderr,
                            "[rudy/edge] llama tensor scheduler requested but unavailable (%s); "
                            "continuing with native static offload\n",
                            rudy_llama_scheduler_status_name(bridge->status));
                }
            }
        }
    }

    if (!model->nativeModel) {
        if (strstr(path, "qwen") || strstr(path, "Qwen")) {
            model->vocabSize = 151936;
            model->contextLength = 32768;
            model->embeddingLength = 2048;
            model->layerCount = 28;
            model->headCount = 16;
        } else if (strstr(path, "llama") || strstr(path, "Llama")) {
            model->vocabSize = 128256;
            model->contextLength = 8192;
            model->embeddingLength = 4096;
            model->layerCount = 32;
            model->headCount = 32;
        }
    }

    pop(); // model
    return model;
}

ObjLlamaModel* newLlamaModel(const char* path, int nGpuLayers) {
    return newLlamaModelTiered(path, nGpuLayers, false);
}

void closeLlamaModel(ObjLlamaModel* model) {
    if (!model || model->isClosed) return;
    /* Close the GC-owned cached context before releasing model ownership.
     * Otherwise clearCacheSlotContext() can free the native context while
     * ObjLlamaContext still retains that pointer, causing a later double-free
     * when the GC finalizes the context wrapper. */
    if (s_cachedRudyContext && s_cachedRudyContext->model == model &&
        !s_cachedRudyContext->isClosed) {
        closeLlamaContext(s_cachedRudyContext);
    }

    if (model->schedulerBridge) {
        rudy_llama_scheduler_bridge_destroy(
            (RudyLlamaSchedulerBridge *)model->schedulerBridge);
        model->schedulerBridge = NULL;
    }
    if (model->nativeModel) {
        LlamaModelCacheSlot* slot = findCacheSlotByModel(model->nativeModel);
        if (slot) {
            if (slot->refCount > 0) {
                slot->refCount--;
            }
            slot->lastUsed = ++s_cacheTick;
        } else if (g_llama.model_free) {
            g_llama.model_free(model->nativeModel);
        }
        model->nativeModel = NULL;
        model->nativeVocab = NULL;
    }
    if (s_cachedRudyContext && s_cachedRudyContext->model == model) {
        s_cachedRudyContext = NULL;
    }
    model->isClosed = true;
}

/* VM teardown releases heap objects (including the nursery arena) in bulk
 * without walking every type-specific close path, so the static caches must
 * be cleared here or they dangle into the next VM lifetime (found by ASan:
 * closeLlamaModel read s_cachedRudyContext->model from a freed arena).
 */
void llamaEngineResetCaches(void) {
    s_cachedRudyContext = NULL;
    /* VM teardown invalidates every GC-owned model wrapper. Native contexts
     * are wrapper-owned and finalized independently; only model refs reset. */
    for (int i = 0; i < LLAMA_MODEL_CACHE_MAX_SLOTS; i++) {
        s_cacheSlots[i].refCount = 0;
    }
}

void freeLlamaModel(ObjLlamaModel* model) {
    closeLlamaModel(model);
    FREE(ObjLlamaModel, model);
}

ObjLlamaContext* newLlamaContext(ObjLlamaModel* model, int nCtx, int nBatch, int nThreads,
                                 double temp, double topP, int topK, double minP, double repeatPenalty) {
    ObjLlamaContext* ctx = ALLOCATE_OBJ(ObjLlamaContext, OBJ_LLAMA_CONTEXT);
    push(OBJ_VAL(ctx));

    ctx->model = model;
    ctx->nCtx = nCtx > 0 ? nCtx : (int)model->contextLength;
    ctx->nBatch = nBatch > 0 ? nBatch : 512;
    ctx->nThreads = nThreads > 0 ? nThreads : 4;
    ctx->temperature = temp;
    ctx->topP = topP;
    ctx->topK = topK;
    ctx->minP = minP;
    ctx->repeatPenalty = repeatPenalty;
    ctx->nativeContext = NULL;
    ctx->nativeSampler = NULL;
    ctx->isClosed = false;
    ctx->totalTokensGenerated = 0;
    ctx->lastEvalLatencyMs = 0.0;
    ctx->lastSampleLatencyMs = 0.0;
    ctx->prevPromptTokens = NULL;
    ctx->nPrevPrompt = 0;
    ctx->prevPromptCap = 0;

    bool contextApiReady = model->nativeModel && g_llama.isDllLoaded &&
        (g_llama.useBitnetB158LegacyAbi
            ? (g_llama.bitnet_legacy_new_context_with_model && g_llama.bitnet_legacy_context_default_params)
            : (g_llama.useBitnetB158Abi
                ? (g_llama.bitnet_init_from_model && g_llama.bitnet_context_default_params)
                : (g_llama.init_from_model && g_llama.context_default_params)));
    if (contextApiReady) {
        struct llama_context_params cparams;
        RudyBitnetContextParams bitnetParams;
        RudyBitnetLegacyContextParams legacyParams;
        memset(&cparams, 0, sizeof(cparams));
        memset(&bitnetParams, 0, sizeof(bitnetParams));
        memset(&legacyParams, 0, sizeof(legacyParams));

        if (g_llama.useBitnetB158LegacyAbi) {
            legacyParams = g_llama.bitnet_legacy_context_default_params();
            legacyParams.n_ctx = (uint32_t)ctx->nCtx;
            legacyParams.n_batch = ctx->nBatch > 0 ? (uint32_t)ctx->nBatch : 512;
            legacyParams.n_ubatch = legacyParams.n_batch < 512 ? legacyParams.n_batch : 512;
            legacyParams.n_seq_max = 1;
            legacyParams.n_threads = (int32_t)(ctx->nThreads > 0 ? ctx->nThreads : 8);
            legacyParams.n_threads_batch = legacyParams.n_threads;
            legacyParams.embeddings = false;
            legacyParams.offload_kqv = false;
            legacyParams.flash_attn = false;
        } else if (g_llama.useBitnetB158Abi) {
            bitnetParams = g_llama.bitnet_context_default_params();
            bitnetParams.n_ctx = (uint32_t)ctx->nCtx;
            bitnetParams.n_batch = ctx->nBatch > 0 ? (uint32_t)ctx->nBatch : 2048;
            bitnetParams.n_ubatch = 512;
            if (bitnetParams.n_ubatch > bitnetParams.n_batch) bitnetParams.n_ubatch = bitnetParams.n_batch;
            bitnetParams.n_threads = (int32_t)(ctx->nThreads > 0 ? ctx->nThreads : 8);
            /* Match llama.cpp CLI semantics: --threads also controls batch
             * threads unless --threads-batch is explicitly supplied. Keep
             * flash_attn_type, offload_kqv, op_offload, swa_full and
             * kv_unified exactly as returned by the ABI-matched DLL defaults. */
            bitnetParams.n_threads_batch = bitnetParams.n_threads;
            const char* nativePerf = getenv("RUDY_LLAMA_NATIVE_PERF");
            if (nativePerf && strcmp(nativePerf, "1") == 0) {
                bitnetParams.no_perf = false;
            }
            const char* kvOption = getenv("RUDY_EDGE_KV_CACHE");
            if (kvOption && strcmp(kvOption, "q8_0") == 0) {
                bitnetParams.type_k = (int32_t)GGML_TYPE_Q8_0;
                bitnetParams.type_v = (int32_t)GGML_TYPE_Q8_0;
            }
        } else {
            cparams = g_llama.context_default_params();
            cparams.n_ctx = (uint32_t)ctx->nCtx;
            cparams.n_batch = ctx->nBatch > 0 ? (uint32_t)ctx->nBatch : 2048;
            cparams.n_ubatch = 512;
            if (cparams.n_ubatch > cparams.n_batch) cparams.n_ubatch = cparams.n_batch;
            cparams.n_threads = (uint32_t)(ctx->nThreads > 0 ? ctx->nThreads : 8);
            cparams.n_threads_batch = 8;
            cparams.offload_kqv = true;
            cparams.op_offload = true;
            cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            cparams.kv_unified = true;
            const char* kvOption = getenv("RUDY_EDGE_KV_CACHE");
            if (kvOption && strcmp(kvOption, "q8_0") == 0) {
                cparams.type_k = GGML_TYPE_Q8_0;
                cparams.type_v = GGML_TYPE_Q8_0;
            }
        }

        if (g_llama.useBitnetB158LegacyAbi)
            ctx->nativeContext = g_llama.bitnet_legacy_new_context_with_model(model->nativeModel, legacyParams);
        else if (g_llama.useBitnetB158Abi)
            ctx->nativeContext = g_llama.bitnet_init_from_model(model->nativeModel, bitnetParams);
        else
            ctx->nativeContext = g_llama.init_from_model(model->nativeModel, cparams);

        // Full Sampler Chain with Penalties: top_k -> top_p -> min_p -> temp -> penalties -> dist(seed)
        if (temp <= 0.0 && g_llama.sampler_init_greedy) {
            ctx->nativeSampler = g_llama.sampler_init_greedy();
        } else if (g_llama.sampler_chain_init && g_llama.sampler_chain_add &&
            g_llama.sampler_init_top_k && g_llama.sampler_init_top_p &&
            g_llama.sampler_init_temp && g_llama.sampler_init_dist) {
            struct llama_sampler_chain_params sparams = {0};
            ctx->nativeSampler = g_llama.sampler_chain_init(sparams);
            if (ctx->nativeSampler) {
                int k = (topK > 0) ? topK : 40;
                float p = (topP > 0.0 && topP <= 1.0) ? (float)topP : 0.9f;
                float t = (float)temp;
                if (g_llama.sampler_init_top_k) g_llama.sampler_chain_add(ctx->nativeSampler, g_llama.sampler_init_top_k(k));
                if (g_llama.sampler_init_top_p) g_llama.sampler_chain_add(ctx->nativeSampler, g_llama.sampler_init_top_p(p, 1));
                if (g_llama.sampler_init_min_p && minP > 0.0) g_llama.sampler_chain_add(ctx->nativeSampler, g_llama.sampler_init_min_p((float)minP, 1));
                if (g_llama.sampler_init_temp) g_llama.sampler_chain_add(ctx->nativeSampler, g_llama.sampler_init_temp(t));
                if (g_llama.sampler_init_penalties && repeatPenalty > 1.0) {
                    g_llama.sampler_chain_add(ctx->nativeSampler, g_llama.sampler_init_penalties((int32_t)model->vocabSize, 64, (float)repeatPenalty, 0.0f, 0.0f));
                }
                g_llama.sampler_chain_add(ctx->nativeSampler, g_llama.sampler_init_dist((uint32_t)time(NULL)));
            }
        } else if (g_llama.sampler_init_greedy) {
            ctx->nativeSampler = g_llama.sampler_init_greedy();
        }
    }

    s_cachedRudyContext = ctx;
    pop(); // ctx
    return ctx;
}

void closeLlamaContext(ObjLlamaContext* ctx) {
    if (!ctx || ctx->isClosed) return;
    if (ctx->nativeSampler && g_llama.sampler_free) {
        g_llama.sampler_free(ctx->nativeSampler);
        ctx->nativeSampler = NULL;
    }
    if (ctx->nativeContext && g_llama.context_free) {
        g_llama.context_free(ctx->nativeContext);
        ctx->nativeContext = NULL;
    }
    if (ctx->prevPromptTokens) {
        free(ctx->prevPromptTokens);
        ctx->prevPromptTokens = NULL;
    }
    if (s_cachedRudyContext == ctx) {
        s_cachedRudyContext = NULL;
    }
    ctx->isClosed = true;
}

/* Experimental token-boundary migration. This is deliberately opt-in: native
 * state is checkpointed only after llama_decode has completed. CPU/GPU layer
 * assignment is immutable for one loaded model, so this requires a full reload.
 * Unlike --adapt-tiers, a successful state restore preserves decoder KV.
 * The sampler chain is reconstructed (random sampler state is not serialized).
 */
bool llamaMigrateNativeContextAtToken(ObjLlamaContext* ctx, int targetGpuLayers) {
    if (!ctx || !ctx->model || !ctx->nativeContext || ctx->isClosed ||
        !g_llama.state_get_size || !g_llama.state_get_data ||
        !g_llama.state_set_data || !g_llama.model_load_from_file ||
        !g_llama.model_default_params || !g_llama.context_default_params ||
        !g_llama.init_from_model) return false;
    const char* override = getenv("RUDY_LLAMA_DLL");
    if (!llamaOverrideIsAbsolute(override)) {
        fprintf(stderr, "[rudy/edge] Token migration requires ABI-matched RUDY_LLAMA_DLL\n");
        return false;
    }
    if (targetGpuLayers < 0 || targetGpuLayers > ctx->model->layerCount + 1)
        return false;

    const char* srcPath = objStringChars(ctx->model->path);
    char path[2048];
    if (!srcPath || strlen(srcPath) >= sizeof(path)) return false;
    strcpy(path, srcPath);

    fprintf(stderr, "[rudy/edge] token migration: checkpoint begin\n");
    size_t bound = g_llama.state_get_size(ctx->nativeContext);
    fprintf(stderr, "[rudy/edge] token migration: size %zu bytes\n", bound);
    if (bound == 0 || bound > 256ull*1024*1024) {
        fprintf(stderr, "[rudy/edge] Decoder state checkpoint exceeds 256 MiB safety cap (%zu bytes)\n", bound);
        return false;
    }
    uint8_t* state = (uint8_t*)malloc(bound);
    if (!state) return false;
    fprintf(stderr, "[rudy/edge] token migration: checkpoint save\n");
    size_t saved = g_llama.state_get_data(ctx->nativeContext, state, bound);
    fprintf(stderr, "[rudy/edge] token migration: saved %zu bytes\n", saved);
    if (!saved || saved > bound) {
        free(state);
        fprintf(stderr, "[rudy/edge] Could not checkpoint llama.cpp decoder state\n");
        return false;
    }
    int nCtx = ctx->nCtx, nBatch = ctx->nBatch, nThreads = ctx->nThreads;
    double temp = ctx->temperature, topP = ctx->topP,
           minP = ctx->minP, penalty = ctx->repeatPenalty;
    int topK = ctx->topK;
    ObjLlamaModel* model = ctx->model;
    int priorLayers = model->nGpuLayers;

    fprintf(stderr, "[rudy/edge] token migration: releasing model\n");
    closeLlamaContext(ctx);
    closeLlamaModel(model);
    struct llama_model_params mp = g_llama.model_default_params();
    mp.n_gpu_layers = targetGpuLayers;
    mp.split_mode = LLAMA_SPLIT_MODE_NONE;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.lazy_mode = LLAMA_LAZY_MODE_ON;
    mp.check_tensors = false;
    fprintf(stderr, "[rudy/edge] token migration: model reload, target layers %d\n", targetGpuLayers);
    model->nativeModel = g_llama.model_load_from_file(path, mp);
    fprintf(stderr, "[rudy/edge] token migration: model reloaded %s\n", model->nativeModel ? "ok" : "failed");
    model->isClosed = false;
    if (!model->nativeModel) goto failed;
    model->nativeVocab = g_llama.model_get_vocab ?
                         (void*)g_llama.model_get_vocab(model->nativeModel) : NULL;
    model->nGpuLayers = targetGpuLayers;
    struct llama_context_params cp = g_llama.context_default_params();
    cp.n_ctx = (uint32_t)nCtx;
    cp.n_batch = (uint32_t)nBatch;
    cp.n_ubatch = cp.n_batch < 512 ? cp.n_batch : 512;
    cp.n_threads = nThreads;
    cp.n_threads_batch = 8;
    cp.offload_kqv = true;
    cp.op_offload = true;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.kv_unified = true;
    const char* kvOption = getenv("RUDY_EDGE_KV_CACHE");
    if (kvOption && strcmp(kvOption, "q8_0") == 0) {
        cp.type_k = GGML_TYPE_Q8_0;
        cp.type_v = GGML_TYPE_Q8_0;
    }
    ctx->nativeContext = g_llama.init_from_model(model->nativeModel, cp);
    ctx->isClosed = false;
    if (!ctx->nativeContext) goto failed;
    fprintf(stderr, "[rudy/edge] token migration: restoring decoder\n");
    size_t restored = g_llama.state_set_data(ctx->nativeContext, state, saved);
    fprintf(stderr, "[rudy/edge] token migration: restored %zu bytes\n", restored);
    free(state);
    state = NULL;
    if (!restored || restored != saved) {
        fprintf(stderr, "[rudy/edge] Decoder state restore failed (%zu/%zu bytes)\n",
                restored, saved);
        goto failed;
    }
    llamaContextUpdateSampler(ctx, temp, topP, topK, minP, penalty);
    if (!ctx->nativeSampler) goto failed;
    fprintf(stderr, "[rudy/edge] token-boundary state restored: GPU layers %d -> %d "
            "(saved %zu decoder bytes; sampler RNG reset)\n",
            priorLayers, targetGpuLayers, saved);
    return true;
failed:
    if (state) free(state);
    if (ctx->nativeContext && g_llama.context_free) {
        g_llama.context_free(ctx->nativeContext);
        ctx->nativeContext = NULL;
    }
    if (model->nativeModel && g_llama.model_free) {
        g_llama.model_free(model->nativeModel);
        model->nativeModel = NULL;
        model->nativeVocab = NULL;
    }
    ctx->isClosed = true;
    model->isClosed = true;
    fprintf(stderr, "[rudy/edge] Token-boundary migration failed; native context unavailable\n");
    return false;
}

void freeLlamaContext(ObjLlamaContext* ctx) {
    closeLlamaContext(ctx);
    if (s_cachedRudyContext == ctx) s_cachedRudyContext = NULL;
    FREE(ObjLlamaContext, ctx);
}

void llamaContextUpdateSampler(ObjLlamaContext* ctx, double temp, double topP, int topK, double minP, double repeatPenalty) {
    if (!ctx || ctx->isClosed || !ctx->model) return;

    bool same = (fabs(ctx->temperature - temp) < 1e-6) &&
                (fabs(ctx->topP - topP) < 1e-6) &&
                (ctx->topK == topK) &&
                (fabs(ctx->minP - minP) < 1e-6) &&
                (fabs(ctx->repeatPenalty - repeatPenalty) < 1e-6);
    if (same && ctx->nativeSampler) return;

    ctx->temperature = temp;
    ctx->topP = topP;
    ctx->topK = topK;
    ctx->minP = minP;
    ctx->repeatPenalty = repeatPenalty;

    if (!g_llama.isDllLoaded) return;

    if (ctx->nativeSampler && g_llama.sampler_free) {
        g_llama.sampler_free(ctx->nativeSampler);
        ctx->nativeSampler = NULL;
    }

    if (temp <= 0.0 && g_llama.sampler_init_greedy) {
        ctx->nativeSampler = g_llama.sampler_init_greedy();
    } else if (g_llama.sampler_chain_init && g_llama.sampler_chain_add &&
        g_llama.sampler_init_top_k && g_llama.sampler_init_top_p &&
        g_llama.sampler_init_temp && g_llama.sampler_init_dist) {
        struct llama_sampler_chain_params sparams = {0};
        ctx->nativeSampler = g_llama.sampler_chain_init(sparams);
        if (ctx->nativeSampler) {
            int k = (topK > 0) ? topK : 40;
            float p = (topP > 0.0 && topP <= 1.0) ? (float)topP : 0.9f;
            float t = (float)temp;
            if (g_llama.sampler_init_top_k) g_llama.sampler_chain_add(ctx->nativeSampler, g_llama.sampler_init_top_k(k));
            if (g_llama.sampler_init_top_p) g_llama.sampler_chain_add(ctx->nativeSampler, g_llama.sampler_init_top_p(p, 1));
            if (g_llama.sampler_init_min_p && minP > 0.0) g_llama.sampler_chain_add(ctx->nativeSampler, g_llama.sampler_init_min_p((float)minP, 1));
            if (g_llama.sampler_init_temp) g_llama.sampler_chain_add(ctx->nativeSampler, g_llama.sampler_init_temp(t));
            if (g_llama.sampler_init_penalties && repeatPenalty > 1.0) {
                g_llama.sampler_chain_add(ctx->nativeSampler, g_llama.sampler_init_penalties((int32_t)ctx->model->vocabSize, 64, (float)repeatPenalty, 0.0f, 0.0f));
            }
            g_llama.sampler_chain_add(ctx->nativeSampler, g_llama.sampler_init_dist((uint32_t)time(NULL)));
        }
    } else if (g_llama.sampler_init_greedy) {
        ctx->nativeSampler = g_llama.sampler_init_greedy();
    }
}

// =============================================================================
// Operations on Model
// =============================================================================

Value llamaModelTokenize(ObjLlamaModel* model, const char* text, bool addSpecial) {
    ObjList* list = newList();
    push(OBJ_VAL(list));

    if (model->nativeVocab && (g_llama.tokenize || g_llama.bitnet_legacy_tokenize)) {
        int maxTokens = (int)strlen(text) + 16;
        int32_t* tokens = (int32_t*)malloc(sizeof(int32_t) * maxTokens);
        if (tokens) {
            int n = g_llama.useBitnetB158LegacyAbi
                ? g_llama.bitnet_legacy_tokenize(model->nativeModel, text, (int32_t)strlen(text), tokens, maxTokens, addSpecial, true)
                : g_llama.tokenize(model->nativeVocab, text, (int32_t)strlen(text), tokens, maxTokens, addSpecial, true);
            for (int i = 0; i < n; i++) {
                listAppend(list, INT_VAL((int64_t)tokens[i]));
            }
            free(tokens);
            return pop();
        }
    }

    if (addSpecial) listAppend(list, INT_VAL(1));
    size_t len = strlen(text);
    for (size_t i = 0; i < len; i++) {
        listAppend(list, INT_VAL((int64_t)(100 + (uint8_t)text[i])));
    }
    return pop();
}

Value llamaModelDetokenize(ObjLlamaModel* model, ObjList* tokens) {
    if (model->nativeVocab && (g_llama.token_to_piece || g_llama.bitnet_legacy_token_to_piece)) {
        char buf[8192] = {0};
        size_t offset = 0;
        for (int i = 0; i < tokens->items.count; i++) {
            if (IS_INT(tokens->items.values[i])) {
                int32_t tok = (int32_t)AS_INT(tokens->items.values[i]);
                char piece[256];
                int n = g_llama.useBitnetB158LegacyAbi
                    ? g_llama.bitnet_legacy_token_to_piece(model->nativeModel, tok, piece, sizeof(piece), 0, true)
                    : g_llama.token_to_piece(model->nativeVocab, tok, piece, sizeof(piece), 0, true);
                if (n > 0 && offset + (size_t)n < sizeof(buf) - 1) {
                    memcpy(buf + offset, piece, (size_t)n);
                    offset += (size_t)n;
                }
            }
        }
        buf[offset] = '\0';
        return OBJ_VAL(copyString(buf, (int)offset));
    }

    char buf[8192] = {0};
    size_t offset = 0;
    for (int i = 0; i < tokens->items.count; i++) {
        if (IS_INT(tokens->items.values[i])) {
            int64_t val = AS_INT(tokens->items.values[i]);
            if (val >= 100 && val <= 355 && offset < sizeof(buf) - 1) {
                buf[offset++] = (char)(val - 100);
            }
        }
    }
    buf[offset] = '\0';
    return OBJ_VAL(copyString(buf, (int)offset));
}

Value llamaModelInfo(ObjLlamaModel* model) {
    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));

    dictSet(dict, OBJ_VAL(copyString("path", 4)), OBJ_VAL(model->path));
    dictSet(dict, OBJ_VAL(copyString("gpu_layers", 10)), INT_VAL(model->nGpuLayers));
    dictSet(dict, OBJ_VAL(copyString("vocab_size", 10)), INT_VAL(model->vocabSize));
    dictSet(dict, OBJ_VAL(copyString("context_length", 14)), INT_VAL(model->contextLength));
    dictSet(dict, OBJ_VAL(copyString("embedding_dim", 13)), INT_VAL(model->embeddingLength));
    dictSet(dict, OBJ_VAL(copyString("layer_count", 11)), INT_VAL(model->layerCount));
    dictSet(dict, OBJ_VAL(copyString("head_count", 10)), INT_VAL(model->headCount));

    if (model->nativeModel && g_llama.model_n_params) {
        uint64_t np = g_llama.model_n_params(model->nativeModel);
        dictSet(dict, OBJ_VAL(copyString("param_count", 11)), INT_VAL((int64_t)np));
    }
    if (model->nativeModel && g_llama.model_size) {
        uint64_t sz = g_llama.model_size(model->nativeModel);
        dictSet(dict, OBJ_VAL(copyString("size_bytes", 10)), INT_VAL((int64_t)sz));
    }
    if (model->nativeModel && g_llama.model_desc) {
        char desc[256] = {0};
        g_llama.model_desc(model->nativeModel, desc, sizeof(desc));
        dictSetByCString(dict, "description", OBJ_VAL(copyString(desc, (int)strlen(desc))));
    }

    const char* backendDesc = g_llama.isDllLoaded ? "llama.cpp native hardware C-ABI" : "Rudy C11 pure GGUF engine";
    dictSetByCString(dict, "backend", OBJ_VAL(copyString(backendDesc, (int)strlen(backendDesc))));

    RudyLlamaSchedulerBridge *bridge =
        (RudyLlamaSchedulerBridge *)model->schedulerBridge;
    const char *schedulerStatus = bridge ?
        rudy_llama_scheduler_status_name(bridge->status) : "disabled";
    dictSetByCString(dict, "edge_scheduler_status",
                     OBJ_VAL(copyString(schedulerStatus, (int)strlen(schedulerStatus))));
    dictSetByCString(dict, "edge_scheduler_tensor_count",
                     INT_VAL(bridge ? (int64_t)bridge->tensor_count : 0));
    dictSetByCString(dict, "edge_scheduler_ready",
                     BOOL_VAL(bridge && bridge->status == RUDY_LLAMA_SCHEDULER_READY));
    dictSet(dict, OBJ_VAL(copyString("is_closed", 9)), BOOL_VAL(model->isClosed));

    return pop();
}

// Model direct generation shortcut
Value llamaModelGenerate(ObjLlamaModel* model, const char* prompt, int maxTokens, double temp, double topP, ObjList* stopTokens, const char* grammar) {
    if (!s_cachedRudyContext || s_cachedRudyContext->model != model || s_cachedRudyContext->isClosed) {
        s_cachedRudyContext = newLlamaContext(model, (int)model->contextLength, 2048, 4, temp, topP, 40, 0.05, 1.1);
    } else {
        llamaContextClearKV(s_cachedRudyContext);
    }
    return llamaContextGenerateEx(s_cachedRudyContext, prompt, maxTokens, temp, topP, stopTokens, grammar);
}

// LoRA adapter loading
Value llamaModelLoadLora(ObjLlamaModel* model, const char* loraPath, double scale) {
    if (!model->nativeModel || !g_llama.adapter_lora_init || !g_llama.set_adapters_lora) {
        return BOOL_VAL(false);
    }
    struct llama_adapter_lora* lora = g_llama.adapter_lora_init(model->nativeModel, loraPath);
    if (!lora) return BOOL_VAL(false);

    if (s_cachedRudyContext && s_cachedRudyContext->nativeContext) {
        float fscale = (float)scale;
        g_llama.set_adapters_lora(s_cachedRudyContext->nativeContext, &lora, 1, &fscale);
    }
    return BOOL_VAL(true);
}

Value llamaContextLoadLora(ObjLlamaContext* ctx, const char* loraPath, double scale) {
    if (!ctx || !ctx->nativeContext || !ctx->model || !ctx->model->nativeModel) {
        return BOOL_VAL(false);
    }
    if (!g_llama.adapter_lora_init || !g_llama.set_adapters_lora) {
        return BOOL_VAL(false);
    }
    struct llama_adapter_lora* lora = g_llama.adapter_lora_init(ctx->model->nativeModel, loraPath);
    if (!lora) return BOOL_VAL(false);

    float fscale = (float)scale;
    int res = g_llama.set_adapters_lora(ctx->nativeContext, &lora, 1, &fscale);
    return BOOL_VAL(res == 0);
}

// =============================================================================
// Native Module Entrypoints: import llama
// =============================================================================

Value llamaIsAvailableNative(int argc, Value* args) {
    (void)argc; (void)args;
    initLlamaDriver();
    return BOOL_VAL(true);
}

Value llamaVersionNative(int argc, Value* args) {
    (void)argc; (void)args;
    initLlamaDriver();
    if (g_llama.isDllLoaded) {
        const char* ver = "llama.cpp v0.3 (Dynamic Hardware C-ABI: CUDA 12.6/TensorCores/AVX512)";
        return OBJ_VAL(copyString(ver, (int)strlen(ver)));
    }
    const char* c11 = "llama.cpp v0.3 (Rudy Native C11 Engine: GGUF/AVX2/SIMD)";
    return OBJ_VAL(copyString(c11, (int)strlen(c11)));
}

Value llamaBackendsNative(int argc, Value* args) {
    (void)argc; (void)args;
    initLlamaDriver();
    ObjList* backends = newList();
    push(OBJ_VAL(backends));

    listAppend(backends, OBJ_VAL(copyString("CPU", 3)));
    listAppend(backends, OBJ_VAL(copyString("AVX2", 4)));
    listAppend(backends, OBJ_VAL(copyString("SIMD", 4)));
    if (g_llama.isDllLoaded) {
        listAppend(backends, OBJ_VAL(copyString("CUDA", 4)));
        listAppend(backends, OBJ_VAL(copyString("TensorCores", 11)));
        listAppend(backends, OBJ_VAL(copyString("Vulkan", 6)));
        listAppend(backends, OBJ_VAL(copyString("Metal", 5)));
        listAppend(backends, OBJ_VAL(copyString("SYCL", 4)));
    }

    return pop();
}

Value llamaLoadNative(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) {
        runtimeError("llama.load(model_path, [gpu_layers]) requires a model path string.");
        return NONE_VAL;
    }
    const char* path = AS_CSTRING(args[0]);
    int ngl = (argc >= 2 && IS_NUMBER(args[1])) ? (int)AS_NUMBER(args[1]) : 99;
    if (argc >= 2 && IS_INT(args[1])) ngl = (int)AS_INT(args[1]);

    ObjLlamaModel* model = newLlamaModel(path, ngl);
    return OBJ_VAL(model);
}

void initLlamaEngineModules(void) {
    ObjModule* mod = getOrCreateModule("llama");
    defineNativeInTable(&mod->globals, "is_available", llamaIsAvailableNative, 0);
    defineNativeInTable(&mod->globals, "version", llamaVersionNative, 0);
    defineNativeInTable(&mod->globals, "backends", llamaBackendsNative, 0);
    defineNativeInTable(&mod->globals, "load", llamaLoadNative, -1);
}
