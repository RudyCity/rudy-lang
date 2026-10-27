#include "rudy/ai/ai_gguf_cli.h"
#include "rudy/ai/ai_gguf_converter.h"
#include "rudy/ai/ai_rmdl_topic_index.h"
#include "rudy/ai/gguf.h"
#include "rudy/ai/llama_engine.h"
#include "rudy/core/memory.h"
#include "rudy/runtime/vm.h"
#include "rudy/polyglot/python_bridge.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#ifdef _WIN32
#include <windows.h>
#include <io.h>
#define FSEEK64 _fseeki64
#define FTELL64 _ftelli64
#else
#include <sys/stat.h>
#include <dirent.h>
#define FSEEK64 fseeko
#define FTELL64 ftello
#endif

bool resolveModelPath(const char* inputPath, char* outPath, size_t outSize) {
    if (!inputPath || !outPath || outSize == 0) return false;
    strncpy(outPath, inputPath, outSize - 1);
    outPath[outSize - 1] = '\0';

#ifdef _WIN32
    DWORD attr = GetFileAttributesA(inputPath);
    if (attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY)) {
        char pattern[1024];
        WIN32_FIND_DATAA fd;
        // 1. Search for .gguf files
        snprintf(pattern, sizeof(pattern), "%s\\*.gguf", inputPath);
        HANDLE hFind = FindFirstFileA(pattern, &fd);
        if (hFind != INVALID_HANDLE_VALUE) {
            snprintf(outPath, outSize, "%s\\%s", inputPath, fd.cFileName);
            FindClose(hFind);
            return true;
        }
        // 2. Search for .rmdl files
        snprintf(pattern, sizeof(pattern), "%s\\*.rmdl", inputPath);
        hFind = FindFirstFileA(pattern, &fd);
        if (hFind != INVALID_HANDLE_VALUE) {
            snprintf(outPath, outSize, "%s\\%s", inputPath, fd.cFileName);
            FindClose(hFind);
            return true;
        }
        // 3. Search for .safetensors files
        snprintf(pattern, sizeof(pattern), "%s\\*.safetensors", inputPath);
        hFind = FindFirstFileA(pattern, &fd);
        if (hFind != INVALID_HANDLE_VALUE) {
            snprintf(outPath, outSize, "%s\\%s", inputPath, fd.cFileName);
            FindClose(hFind);
            return true;
        }
    }
#else
    struct stat st;
    if (stat(inputPath, &st) == 0 && S_ISDIR(st.st_mode)) {
        DIR* d = opendir(inputPath);
        if (d) {
            struct dirent* dir;
            while ((dir = readdir(d)) != NULL) {
                if (strstr(dir->d_name, ".gguf")) {
                    snprintf(outPath, outSize, "%s/%s", inputPath, dir->d_name);
                    closedir(d);
                    return true;
                }
            }
            rewinddir(d);
            while ((dir = readdir(d)) != NULL) {
                if (strstr(dir->d_name, ".rmdl") || strstr(dir->d_name, ".safetensors")) {
                    snprintf(outPath, outSize, "%s/%s", inputPath, dir->d_name);
                    closedir(d);
                    return true;
                }
            }
            closedir(d);
        }
    }
#endif
    return true;
}

bool isGgufFile(const char* filePath) {
    if (!filePath) return false;
    const char* ext = strrchr(filePath, '.');
    if (ext && (strcmp(ext, ".gguf") == 0 || strcmp(ext, ".GGUF") == 0)) {
        return true;
    }
    FILE* f = fopen(filePath, "rb");
    if (!f) return false;
    uint32_t magic = 0;
    size_t rd = fread(&magic, sizeof(uint32_t), 1, f);
    fclose(f);
    return (rd == 1 && magic == GGUF_MAGIC);
}

static const char* getGgufQuantName(uint32_t fileType) {
    switch (fileType) {
        case 0: return "ALL_F32";
        case 1: return "MOSTLY_F16";
        case 2: return "MOSTLY_Q4_0";
        case 3: return "MOSTLY_Q4_1";
        case 7: return "MOSTLY_Q8_0";
        case 8: return "MOSTLY_Q5_0";
        case 9: return "MOSTLY_Q5_1";
        case 10: return "MOSTLY_Q2_K";
        case 11: return "MOSTLY_Q3_K_S";
        case 12: return "MOSTLY_Q3_K_M";
        case 13: return "MOSTLY_Q3_K_L";
        case 14: return "MOSTLY_Q4_K_S";
        case 15: return "MOSTLY_Q4_K_M (Recommended Baseline)";
        case 16: return "MOSTLY_Q5_K_S";
        case 17: return "MOSTLY_Q5_K_M";
        case 18: return "MOSTLY_Q6_K";
        case 19: return "MOSTLY_IQ2_XXS";
        case 20: return "MOSTLY_IQ2_XS";
        default: return "unknown/unrecognized GGUF quantization";
    }
}

/* Size-limited GGUF metadata reader. Unlike the previous inspector, every
 * reported architecture attribute must be present in the file. */
static bool inspectU32(FILE* f, uint32_t* v) {
    return fread(v, sizeof(*v), 1, f) == 1;
}
static bool inspectU64(FILE* f, uint64_t* v) {
    return fread(v, sizeof(*v), 1, f) == 1;
}
static bool inspectSkip(FILE* f, uint64_t n, int64_t end) {
    int64_t pos = FTELL64(f);
    if (pos < 0 || pos > end || n > (uint64_t)(end - pos)) return false;
    return FSEEK64(f, (int64_t)n, SEEK_CUR) == 0;
}
static bool inspectText(FILE* f, char* out, size_t cap, int64_t end) {
    uint64_t len;
    if (!inspectU64(f, &len) || !cap) return false;
    int64_t pos = FTELL64(f);
    if (pos < 0 || pos > end || len > (uint64_t)(end - pos)) return false;
    size_t take = len < cap - 1 ? (size_t)len : cap - 1;
    if (fread(out, 1, take, f) != take) return false;
    out[take] = '\0';
    return inspectSkip(f, len - take, end);
}
static unsigned inspectScalarSize(uint32_t type) {
    switch (type) {
        case 0: case 1: case 7: return 1; /* u8, i8, bool */
        case 2: case 3: return 2;         /* u16, i16 */
        case 4: case 5: case 6: return 4; /* u32, i32, f32 */
        case 10: case 11: case 12: return 8; /* u64, i64, f64 */
        default: return 0;
    }
}
static bool inspectSkipType(FILE* f, uint32_t type, int64_t end, int depth) {
    if (depth > 8) return false;
    unsigned bytes = inspectScalarSize(type);
    if (bytes) return inspectSkip(f, bytes, end);
    if (type == 8) {
        uint64_t len;
        return inspectU64(f, &len) && inspectSkip(f, len, end);
    }
    if (type == 9) {
        uint32_t elementType;
        uint64_t count;
        if (!inspectU32(f, &elementType) || !inspectU64(f, &count)) return false;
        if (count > 10000000ULL) return false;
        unsigned each = inspectScalarSize(elementType);
        if (each) return count <= UINT64_MAX / each &&
                          inspectSkip(f, count * each, end);
        for (uint64_t i = 0; i < count; ++i) {
            if (!inspectSkipType(f, elementType, end, depth + 1)) return false;
        }
        return true;
    }
    return false; /* Unknown types cannot safely be skipped. */
}

static int ggufInspectCliInternal(const char* filePath, GgufModelStats* stats, bool quiet) {
    FILE* f = fopen(filePath, "rb");
    if (!f) {
        fprintf(stderr, "[ERROR] Cannot open GGUF model '%s'\n", filePath);
        return 1;
    }
    if (FSEEK64(f, 0, SEEK_END) != 0) { fclose(f); return 1; }
    int64_t fileSize = FTELL64(f);
    if (fileSize < 24 || FSEEK64(f, 0, SEEK_SET) != 0) {
        fprintf(stderr, "[ERROR] Invalid or truncated GGUF header\n");
        fclose(f);
        return 1;
    }
    uint32_t magic, version;
    uint64_t tensorCount, metadataCount;
    if (!inspectU32(f, &magic) || magic != GGUF_MAGIC ||
        !inspectU32(f, &version) || version < 2 || version > 3 ||
        !inspectU64(f, &tensorCount) || !inspectU64(f, &metadataCount) ||
        tensorCount > 10000000ULL || metadataCount > 10000000ULL) {
        fprintf(stderr, "[ERROR] Invalid or unsupported GGUF header\n");
        fclose(f);
        return 1;
    }

    char arch[128] = "unknown", name[256] = "unknown";
    uint64_t blocks = 0, heads = 0, embedding = 0, context = 0;
    uint32_t fileType = UINT32_MAX;
    bool valid = true;
    for (uint64_t i = 0; i < metadataCount && valid; ++i) {
        char key[256], value[512];
        uint32_t type;
        if (!inspectText(f, key, sizeof(key), fileSize) ||
            !inspectU32(f, &type)) { valid = false; break; }
        if (type == 8) {
            if (!inspectText(f, value, sizeof(value), fileSize)) { valid = false; break; }
            if (strcmp(key, "general.architecture") == 0) {
                snprintf(arch, sizeof(arch), "%s", value);
            } else if (strcmp(key, "general.name") == 0) {
                snprintf(name, sizeof(name), "%s", value);
            }
        } else if (type == 4 || type == 5 || type == 10 || type == 11) {
            uint64_t n = 0;
            if (type == 4 || type == 5) {
                uint32_t v;
                if (!inspectU32(f, &v)) { valid = false; break; }
                n = v;
            } else if (!inspectU64(f, &n)) { valid = false; break; }
            if (strcmp(key, "general.file_type") == 0) fileType = (uint32_t)n;
            const char* suffix = NULL;
            size_t archLen = strlen(arch);
            if (archLen && strcmp(arch, "unknown") != 0 &&
                strncmp(key, arch, archLen) == 0 && key[archLen] == '.') {
                suffix = key + archLen + 1;
            }
            if (suffix) {
                if (strcmp(suffix, "block_count") == 0) blocks = n;
                if (strcmp(suffix, "attention.head_count") == 0) heads = n;
                if (strcmp(suffix, "embedding_length") == 0) embedding = n;
                if (strcmp(suffix, "context_length") == 0) context = n;
            }
        } else {
            valid = inspectSkipType(f, type, fileSize, 0);
        }
    }
    /* Tensor-info table is part of GGUF v3, and is needed for the ACTUAL
     * number of parameters. File size / quantization cannot yield that. */
    uint64_t params = 0;
    for (uint64_t i = 0; i < tensorCount && valid; ++i) {
        char tensorName[256];
        uint32_t ndim, quant;
        uint64_t offset, count = 1;
        if (!inspectText(f, tensorName, sizeof(tensorName), fileSize) ||
            !inspectU32(f, &ndim) || ndim == 0 || ndim > 8) {
            valid = false; break;
        }
        for (uint32_t j = 0; j < ndim; ++j) {
            uint64_t dim;
            if (!inspectU64(f, &dim) || dim == 0 || count > UINT64_MAX / dim) {
                valid = false; break;
            }
            count *= dim;
        }
        if (!valid || !inspectU32(f, &quant) || !inspectU64(f, &offset) ||
            params > UINT64_MAX - count) { valid = false; break; }
        params += count;
    }
    fclose(f);
    if (!valid) {
        fprintf(stderr, "[ERROR] Malformed or truncated GGUF metadata/tensor table: %s\n", filePath);
        return 1;
    }

    if (stats) {
        memset(stats, 0, sizeof(*stats));
        snprintf(stats->architecture, sizeof(stats->architecture), "%s", arch);
        snprintf(stats->name, sizeof(stats->name), "%s", name);
        stats->fileBytes = (uint64_t)fileSize;
        stats->parameters = params;
        stats->layers = blocks;
        stats->embedding = embedding;
        stats->context = context;
        stats->attentionHeads = heads;
    }
    if (quiet) return 0;
    double availableGB = -1.0;
#ifdef _WIN32
    MEMORYSTATUSEX mem;
    mem.dwLength = sizeof(mem);
    if (GlobalMemoryStatusEx(&mem)) {
        availableGB = (double)mem.ullAvailPhys / (1024.0 * 1024.0 * 1024.0);
    }
#endif
    double modelGB = (double)fileSize / (1024.0 * 1024.0 * 1024.0);
    printf("======================================================================\n"
           "                 Rudy GGUF Model Inspector (verified metadata)        \n"
           "======================================================================\n"
           "  Model File       : %s\n"
           "  Model Name       : %s\n"
           "  Architecture     : %s\n"
           "  GGUF Version     : %u\n"
           "  Tensor Count     : %llu\n"
           "  Parameters       : %llu (%.3f B)\n"
           "  Quantization     : %s\n"
           "  Model File Size  : %.3f GiB (%lld bytes)\n",
           filePath, name, arch, version,
           (unsigned long long)tensorCount,
           (unsigned long long)params, (double)params / 1e9,
           fileType == UINT32_MAX ? "not specified" : getGgufQuantName(fileType),
           modelGB, (long long)fileSize);
    if (blocks) printf("  Transformer Blks : %llu\n", (unsigned long long)blocks);
    if (heads) printf("  Attention Heads  : %llu\n", (unsigned long long)heads);
    if (embedding) printf("  Embedding Dim    : %llu\n", (unsigned long long)embedding);
    if (context) printf("  Context Length   : %llu\n", (unsigned long long)context);
    if (availableGB >= 0.0) {
        printf("  Available RAM    : %.2f GiB (weights-only file comparison)\n", availableGB);
        printf("  RAM Assessment   : %s\n",
               availableGB > modelGB ? "file bytes may fit; runtime/KV overhead not included"
                                     : "file exceeds free RAM; swapping/offload may be slow");
    } else {
        printf("  Available RAM    : not measured on this platform\n");
    }
    printf("  GPU Offload      : not measured by inspector\n"
           "  Status           : metadata parsed (NOT a guarantee of executable inference)\n"
           "======================================================================\n");
    return 0;
}

bool ggufReadModelStats(const char* filePath, GgufModelStats* stats) {
    if (!stats) return false;
    memset(stats, 0, sizeof(*stats));
    return ggufInspectCliInternal(filePath, stats, true) == 0;
}
int ggufInspectCli(const char* filePath) {
    return ggufInspectCliInternal(filePath, NULL, false);
}
/* Query NVIDIA NVML directly: legacy gpuGetMemoryInfo() is hardcoded,
 * so it must not be used for real offload decisions. */
bool ggufQueryGpuMemory(uint64_t* freeBytes, uint64_t* totalBytes) {
    if (freeBytes) *freeBytes = 0;
    if (totalBytes) *totalBytes = 0;
#ifdef _WIN32
    HMODULE dll = LoadLibraryA("nvml.dll");
    if (!dll) return false;
    typedef int (__cdecl *NvInit)(void);
    typedef int (__cdecl *NvShutdown)(void);
    typedef int (__cdecl *NvGetDevice)(unsigned int, void**);
    typedef struct { unsigned long long total, free, used; } NvMemory;
    typedef int (__cdecl *NvGetMemory)(void*, NvMemory*);
    NvInit init = (NvInit)GetProcAddress(dll, "nvmlInit_v2");
    NvShutdown shutdown = (NvShutdown)GetProcAddress(dll, "nvmlShutdown");
    NvGetDevice dev = (NvGetDevice)GetProcAddress(dll, "nvmlDeviceGetHandleByIndex_v2");
    NvGetMemory memory = (NvGetMemory)GetProcAddress(dll, "nvmlDeviceGetMemoryInfo");
    bool ok = false;
    if (init && shutdown && dev && memory && init() == 0) {
        void* gpu = NULL;
        NvMemory mem = {0};
        if (dev(0, &gpu) == 0 && gpu && memory(gpu, &mem) == 0 &&
            mem.total && mem.free <= mem.total) {
            if (freeBytes) *freeBytes = (uint64_t)mem.free;
            if (totalBytes) *totalBytes = (uint64_t)mem.total;
            ok = true;
        }
        shutdown();
    }
    FreeLibrary(dll);
    return ok;
#else
    return false;
#endif
}

int ggufRecommendGpuLayers(const GgufModelStats* stats, int nCtx, double freeVramGiB) {
    if (!stats || !stats->layers || stats->layers > 100000 ||
        !stats->fileBytes || nCtx <= 0 || freeVramGiB <= 0.0) return 0;
    const double weightsGiB = (double)stats->fileBytes / 1073741824.0;
    const double kvProxyGiB = stats->embedding ?
        4.0 * (double)stats->layers * (double)stats->embedding *
        (double)nCtx / 1073741824.0 : 0.5;
    /* Reserve for KV, compute, compositor, OS and fragmentation.
       Input weights are file bytes, not measured model allocation. */
    double budgetGiB = (freeVramGiB - 0.75 - kvProxyGiB) * 0.75;
    if (budgetGiB <= 0.0) return 0;
    double layers = budgetGiB / (weightsGiB * 1.20) * (double)stats->layers;
    if (layers >= (double)stats->layers) return (int)stats->layers;
    if (layers < 1.0) return 0;
    return (int)layers;
}

static double inspectNowSeconds(void) {
#ifdef _WIN32
    return (double)GetTickCount64() / 1000.0;
#else
    struct timespec ts;
    if (timespec_get(&ts, TIME_UTC) == TIME_UTC)
        return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
    return (double)clock() / (double)CLOCKS_PER_SEC;
#endif
}

int ggufRunModelCli(const char* filePath, const char* prompt, bool benchMode, int iters,
                    int gpuLayers, int nCtx, int maxTokens) {
    if (!filePath) return 1;
    GgufModelStats stats;
    if (!ggufReadModelStats(filePath, &stats)) {
        fprintf(stderr, "[ERROR] GGUF header or tensor table invalid.\n");
        return 1;
    }
    if (nCtx < 128 || nCtx > 1048576) {
        fprintf(stderr, "[ERROR] Context must be 128..1048576.\n"); return 1;
    }
    if (maxTokens < 1 || maxTokens > 4096) {
        fprintf(stderr, "[ERROR] Max tokens must be 1..4096.\n"); return 1;
    }
    uint64_t freeVram = 0, totalVram = 0;
    bool measured = ggufQueryGpuMemory(&freeVram, &totalVram);
    const char* noGpu = getenv("RUDY_NO_GPU");
    bool forceCpu = noGpu && strcmp(noGpu, "1") == 0;
    bool isAuto = gpuLayers < 0;
    if (forceCpu) gpuLayers = 0;
    else if (isAuto) {
        gpuLayers = ggufRecommendGpuLayers(&stats, nCtx,
                     measured ? (double)freeVram / 1073741824.0 : 0.0);
    }
    if (gpuLayers > (int)stats.layers) gpuLayers = (int)stats.layers;
    if (gpuLayers < 0) gpuLayers = 0;
    if (benchMode && (iters < 1 || iters > 1000)) {
        fprintf(stderr, "[ERROR] Benchmark iterations must be 1..1000.\n"); return 1;
    }

    printf("======================================================================\n");
    printf("         Rudy AI Direct GGUF Model Runtime Engine (Zero Convert)      \n");
    printf("======================================================================\n");
    printf("  Model Source     : %s\n", filePath);
    printf("  Offload Backend  : llama.cpp Hardware Direct Memory-Mapped (mmap)\n");
    printf("  VRAM measured    : %s", measured ? "NVML" : "unavailable");
    if (measured) printf(" (%.2f GiB free / %.2f GiB total)",
                         (double)freeVram / 1073741824.0,
                         (double)totalVram / 1073741824.0);
    printf("\n  GPU layer budget : %d / %llu (%s; actual backend may still use CPU)\n",
           gpuLayers, (unsigned long long)stats.layers,
           forceCpu ? "RUDY_NO_GPU=1" : (isAuto ? "automatic" : "explicit"));

    const char* effectivePrompt = (prompt && strlen(prompt) > 0) ? prompt : "Halo, siapa kamu?";
    printf("  Prompt           : \"%s\"\n", effectivePrompt);
    printf("----------------------------------------------------------------------\n");

    double t0 = inspectNowSeconds();
    ObjLlamaModel* model = newLlamaModel(filePath, gpuLayers);
    if (!model || !model->nativeModel) {
        fprintf(stderr, "[ERROR] Failed to load GGUF model from '%s'.\n", filePath);
        return 1;
    }
    double loadSec = inspectNowSeconds() - t0;
    printf("[+] GGUF loaded in-place in %.2f s (Zero conversion, zero temp files)\n\n", loadSec);

    ObjLlamaContext* ctx = newLlamaContext(model, nCtx, 512, 8, 0.7, 0.9, 40, 0.05, 1.1);
    if (!ctx || !ctx->nativeContext) {
        fprintf(stderr, "[ERROR] Failed to create inference context for '%s'.\n", filePath);
        return 1;
    }

    char formattedPrompt[4096];
    if (strstr(effectivePrompt, "<|im_start|>") == NULL) {
        snprintf(formattedPrompt, sizeof(formattedPrompt),
                 "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n", effectivePrompt);
    } else {
        strncpy(formattedPrompt, effectivePrompt, sizeof(formattedPrompt) - 1);
        formattedPrompt[sizeof(formattedPrompt) - 1] = '\0';
    }

    int passes = benchMode ? iters : 1;
    int generatedTokens = 0;
    double genSec = 0.0, minSec = 1e100, maxSec = 0.0;
    Value resVal = NONE_VAL;
    for (int pass = 0; pass < passes; ++pass) {
        int beforeTokens = ctx->totalTokensGenerated;
        double started = inspectNowSeconds();
        resVal = llamaContextGenerate(ctx, formattedPrompt, maxTokens, 0.7, 0.9, NULL);
        double elapsed = inspectNowSeconds() - started;
        if (!IS_STRING(resVal)) {
            fprintf(stderr, "[ERROR] Model generation failed during pass %d.\n", pass + 1);
            return 1;
        }
        genSec += elapsed;
        if (elapsed < minSec) minSec = elapsed;
        if (elapsed > maxSec) maxSec = elapsed;
        int n = ctx->totalTokensGenerated - beforeTokens;
        if (n > 0) generatedTokens += n;
    }

    if (IS_STRING(resVal)) {
        const char* outText = AS_CSTRING(resVal);
        printf("%s\n", outText);

        double tps = (genSec > 0) ? ((double)generatedTokens / genSec) : 0.0;
        printf("\n----------------------------------------------------------------------\n");
        printf("  Generation Metrics:\n");
        printf("    * Generated Tokens : %d sampled tokens\n", generatedTokens);
        printf("    * Generation Time  : %.2f s\n", genSec);
        printf("    * Inference Speed  : %.1f tok/s\n", tps);
        if (benchMode) {
            printf("    * Measured Passes  : %d real autoregressive runs\n", passes);
            printf("    * Wall Time/Pass   : %.3f s avg (%.3f min / %.3f max)\n",
                   genSec / passes, minSec, maxSec);
            printf("    * Load Time        : %.3f s (not included in generation tps)\n", loadSec);
        }
        printf("    * Status           : COMPLETED DIRECTLY IN-PLACE (ZERO CONVERT)\n");
        printf("======================================================================\n");
    }

    return 0;
}

int handleGgufToRmdlCommand(int argc, const char** argv) {
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            argc = 2;
            break;
        }
    }

    if (argc < 3) {
        printf("Usage: rudy gguf-to-rmdl <input.gguf> -o <output.rmdl> [options]\n");
        printf("       rudy convert <input.gguf> -o <output.rmdl> [options]\n\n");
        printf("High-Performance GGUF to Native Rudy Binary Model (.rmdl) Converter.\n\n");
        printf("Options:\n");
        printf("  -o, --output FILE    Output .rmdl file path (required)\n");
        printf("  -q, --quant TYPE     Quantization precision: q4_k_m (k_m) [default], bit1, ternary, int2..int8, q8_0, fp16, bf16, fp32\n");
        printf("  -l, --layers N       Convert first N layers (default: 0 = all layers; aliases: --max-layers, -n)\n");
        printf("  --opt-noise          Enable advanced noise reduction (mixed-precision sensitive layer preservation & optimal scale search)\n");
        printf("  --preserve-sensitive Keep embeddings, lm_head, and norm layers at INT8/FP16\n");
        printf("  --topic-index        Enable semantic topic/category indexing & Sparse FFN partition\n");
        printf("  --cerebellum         Enable cerebellar micro-router low-rank dynamic block gating\n");
        printf("  --gate-rank R        Cerebellar bottleneck rank (default: 16)\n");
        printf("  --num-topics N       Number of semantic topic categories (default: 8, max: 72)\n");
        printf("  --core-ratio R       Universal core neuron ratio (default: 0.25)\n");
        printf("  --top-k K            Active specialist topics count (default: 2)\n");
        printf("  --threshold T        Topic activation affinity threshold (default: 0.05)\n");
        printf("  --dendritic          Enable biologically inspired dendritic micro-neuron compartmental FFN\n");
        printf("  --num-dendrites N    Number of dendritic branches per macro-neuron (default: 4)\n");
        printf("  --prune RATIO        Apply magnitude weight pruning (e.g. 0.25 = 25%% zeroed weights)\n");
        printf("  --low-rank RANK      Apply matrix low-rank factorization (Truncated SVD rank, e.g. 16, 32)\n");
        printf("  --kv-quant TYPE      KV cache activation compression precision (int8, int4, fp16)\n");
        printf("  --distill TEACHER    Student distillation teacher model reference or path\n");
        printf("  -v, --verbose        Show detailed tensor conversion progress\n");
        printf("  -h, --help           Show this help message\n");
        return 0;
    }

    const char* inputPath = argv[2];
    const char* outputPath = NULL;
    const char* precision = "q4_k_m";
    int maxLayers = 0;
    bool optNoiseCli = false;
    bool topicIndexCli = false;
    bool cerebellumCli = false;
    bool dendriticCli = false;
    int numDendritesCli = 8;
    int gateRankCli = RMDL_CEREBELLUM_DEFAULT_RANK;
    int numTopicsCli = 8, topKCli = 0;
    float coreRatioCli = 0.0f, thresholdCli = 0.05f;
    float pruneRatioCli = 0.0f;
    int lowRankCli = 0;
    const char* kvQuantCli = NULL;
    const char* distillCli = NULL;

    /* NOTE: the loop starts at i = 3 because argv[2] is ALWAYS the input
     * model path. Previously it started at i = 2, so the input path itself
     * was parsed as a positional argument and silently became the default
     * output path — which overwrote (destroyed) the source GGUF file. */
    for (int i = 3; i < argc; i++) {
        if (strcmp(argv[i], "-o") == 0 || strcmp(argv[i], "--output") == 0) {
            if (i + 1 < argc) outputPath = argv[++i];
        } else if (strcmp(argv[i], "-q") == 0 || strcmp(argv[i], "--quant") == 0) {
            if (i + 1 < argc) precision = argv[++i];
        } else if (strcmp(argv[i], "-l") == 0 || strcmp(argv[i], "--layers") == 0 ||
                   strcmp(argv[i], "--max-layers") == 0 || strcmp(argv[i], "--num-layers") == 0 ||
                   strcmp(argv[i], "-n") == 0) {
            if (i + 1 < argc) maxLayers = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--opt-noise") == 0 || strcmp(argv[i], "--noise-reduced") == 0 || strcmp(argv[i], "--preserve-sensitive") == 0) {
            optNoiseCli = true;
        } else if (strcmp(argv[i], "--topic-index") == 0 || strcmp(argv[i], "--enable-topic-index") == 0) {
            topicIndexCli = true;
        } else if (strcmp(argv[i], "--cerebellum") == 0 || strcmp(argv[i], "--micro-router") == 0) {
            cerebellumCli = true;
        } else if (strcmp(argv[i], "--gate-rank") == 0) {
            if (i + 1 < argc) gateRankCli = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--num-topics") == 0 || strcmp(argv[i], "--topics") == 0) {
            if (i + 1 < argc) numTopicsCli = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--core-ratio") == 0) {
            if (i + 1 < argc) coreRatioCli = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--top-k") == 0) {
            if (i + 1 < argc) topKCli = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--threshold") == 0) {
            if (i + 1 < argc) thresholdCli = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--dendritic") == 0 || strcmp(argv[i], "--micro-neuron") == 0 || strcmp(argv[i], "--dendrite") == 0) {
            dendriticCli = true;
        } else if (strcmp(argv[i], "--num-dendrites") == 0 || strcmp(argv[i], "--dendrites") == 0) {
            dendriticCli = true;
            if (i + 1 < argc) numDendritesCli = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--prune") == 0 || strcmp(argv[i], "--prune-ratio") == 0) {
            if (i + 1 < argc) pruneRatioCli = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--low-rank") == 0 || strcmp(argv[i], "--svd-rank") == 0) {
            if (i + 1 < argc) lowRankCli = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--kv-quant") == 0) {
            if (i + 1 < argc) kvQuantCli = argv[++i];
        } else if (strcmp(argv[i], "--distill") == 0 || strcmp(argv[i], "--distilled") == 0) {
            if (i + 1 < argc) distillCli = argv[++i];
        } else if (argv[i][0] == '-') {
            fprintf(stderr, "[WARN] Unrecognized option '%s' ignored. Run 'rudy gguf-to-rmdl --help' for valid flags.\n", argv[i]);
        } else if (outputPath == NULL) {
            /* Guard: a bare number is almost certainly a swallowed flag value
             * (e.g. "--unknown 4"), never an intended output path. */
            bool numericOnly = true;
            for (const char* p = argv[i]; *p; p++) {
                if (*p < '0' || *p > '9') { numericOnly = false; break; }
            }
            if (numericOnly) {
                fprintf(stderr, "[WARN] Refusing numeric-only argument '%s' as output path; use -o <file.rmdl>.\n", argv[i]);
            } else {
                outputPath = argv[i];
            }
        } else {
            fprintf(stderr, "[WARN] Unexpected argument '%s' ignored (output already set to '%s').\n", argv[i], outputPath);
        }
    }

    char defaultOut[512];
    if (!outputPath) {
        snprintf(defaultOut, sizeof(defaultOut), "%s.rmdl", inputPath);
        outputPath = defaultOut;
    }

    /* Data-loss guard: never write the converted model over its own source. */
    if (strcmp(inputPath, outputPath) == 0) {
        fprintf(stderr, "[ERROR] Refusing to overwrite the input GGUF '%s'. Pass a distinct output path via -o <file.rmdl>.\n", inputPath);
        return 1;
    }

    char fullPrecision[256];
    snprintf(fullPrecision, sizeof(fullPrecision), "%s", precision);
    if (optNoiseCli && !strstr(fullPrecision, "opt") && !strstr(fullPrecision, "noise")) {
        snprintf(fullPrecision + strlen(fullPrecision), sizeof(fullPrecision) - strlen(fullPrecision), ";opt-noise");
    }
    if (topicIndexCli) {
        if (coreRatioCli <= 0.0f) coreRatioCli = (numTopicsCli >= 32) ? 0.45f : 0.25f;
        if (topKCli <= 0) topKCli = (numTopicsCli >= 48) ? 8 : ((numTopicsCli >= 16) ? 4 : 2);
        snprintf(fullPrecision + strlen(fullPrecision), sizeof(fullPrecision) - strlen(fullPrecision),
                 ";topic-index;num-topics=%d;core-ratio=%.2f;top_k=%d;threshold=%.2f",
                 numTopicsCli, coreRatioCli, topKCli, thresholdCli);
    }
    if (cerebellumCli) {
        snprintf(fullPrecision + strlen(fullPrecision), sizeof(fullPrecision) - strlen(fullPrecision),
                 ";cerebellum;gate-rank=%d", gateRankCli);
    }
    if (dendriticCli) {
        snprintf(fullPrecision + strlen(fullPrecision), sizeof(fullPrecision) - strlen(fullPrecision),
                 ";dendritic;num-dendrites=%d", numDendritesCli);
    }
    if (pruneRatioCli > 0.0f) {
        snprintf(fullPrecision + strlen(fullPrecision), sizeof(fullPrecision) - strlen(fullPrecision),
                 ";prune=%.2f", pruneRatioCli);
    }
    if (lowRankCli > 0) {
        snprintf(fullPrecision + strlen(fullPrecision), sizeof(fullPrecision) - strlen(fullPrecision),
                 ";low-rank=%d", lowRankCli);
    }
    if (kvQuantCli && strlen(kvQuantCli) > 0) {
        snprintf(fullPrecision + strlen(fullPrecision), sizeof(fullPrecision) - strlen(fullPrecision),
                 ";kv-quant=%s", kvQuantCli);
    }
    if (distillCli && strlen(distillCli) > 0) {
        snprintf(fullPrecision + strlen(fullPrecision), sizeof(fullPrecision) - strlen(fullPrecision),
                 ";distill=%s", distillCli);
    }
    precision = fullPrecision;

    printf("======================================================================\n");
    printf("         Rudy AI — High-Performance GGUF to .rmdl Converter           \n");
    printf("======================================================================\n");
    printf("  Input GGUF File  : %s\n", inputPath);
    printf("  Target RMDL File : %s\n", outputPath);
    printf("  Precision Format : %s\n", precision);
    if (optNoiseCli) printf("  Noise Reduction  : ENABLED (Sensitive Layer Preservation & Optimal L2 Scaling)\n");
    if (topicIndexCli) printf("  Topic Indexing   : STAGED (%d categories, %.0f%% universal core, Sparse FFN - router UNTRAINED, dense fallback until calibrated)\n", numTopicsCli, coreRatioCli * 100.0f);
    if (cerebellumCli) printf("  Cerebellum Gate  : STAGED (Rank %d, block gating - router UNTRAINED, dense fallback until calibrated)\n", gateRankCli);
    if (dendriticCli) printf("  Dendritic Neurons: ENABLED (%d branches/macro-neuron, sub-cellular non-linear integration)\n", numDendritesCli);
    if (pruneRatioCli > 0.0f) printf("  Pruning Ratio    : ENABLED (%.1f%% magnitude threshold zeroing)\n", pruneRatioCli * 100.0f);
    if (lowRankCli > 0) printf("  Low-Rank Factor  : ENABLED (Truncated SVD Rank %d)\n", lowRankCli);
    if (kvQuantCli) printf("  KV Cache Quant   : ENABLED (%s runtime compression)\n", kvQuantCli);
    if (distillCli) printf("  Knowledge Distill: ENABLED (Teacher: %s)\n", distillCli);
    if (maxLayers > 0) printf("  Layers Limit     : %d layers\n", maxLayers);
    else printf("  Layers Limit     : Full Architecture (all layers)\n");
    printf("----------------------------------------------------------------------\n");
    printf("Streaming & converting neural layers, attention heads and weights...\n");

    GgufConvertStats st;
    memset(&st, 0, sizeof(st));
    bool ok = convertGgufToRmdl(inputPath, outputPath, precision, maxLayers, &st);
    if (!ok) {
        fprintf(stderr, "\n[FAIL] GGUF to RMDL conversion failed!\n");
        return 1;
    }

    double ratio = (st.inputBytes > 0) ? (1.0 - (double)st.outputBytes / (double)st.inputBytes) * 100.0 : 0.0;
    printf("\n[✓] CONVERSION SUCCESSFUL:\n");
    printf("  * Model Architecture : %s (GGUF v%u -> RMDL v1)\n", st.architecture, st.version);
    printf("  * Transformer Layers : %u layers\n", st.convertedLayers);
    printf("  * Converted Tensors  : %u / %u tensors\n", st.convertedTensors, st.totalTensors);
    printf("  * Total Parameters   : %.2f Million (%.0f total elements)\n", (double)st.totalParameters / 1e6, (double)st.totalParameters);
    printf("  * Vocabulary Size    : %u tokens\n", st.vocabSize);
    printf("  * Embedding Dim      : %u\n", st.embeddingDim);
    printf("  * Context Window     : %u tokens\n", st.contextLength);
    printf("  * Input GGUF Size    : %.2f MB (%llu bytes)\n", (double)st.inputBytes / (1024.0 * 1024.0), (unsigned long long)st.inputBytes);
    printf("  * Output RMDL Size   : %.2f MB (%llu bytes)\n", (double)st.outputBytes / (1024.0 * 1024.0), (unsigned long long)st.outputBytes);
    if (ratio >= 0.0) {
        printf("  * Size Compression   : %.2f%% reduction\n", ratio);
    } else {
        printf("  * Size Compression   : %.2f%% increase (architecture metadata & router overhead)\n", -ratio);
    }
    if (optNoiseCli || strstr(precision, "opt")) {
        printf("  * Noise Reduction    : ENABLED (Optimal Reconstruction & Protected Sensitive Logits)\n");
    }
    if (st.topicIndexed) {
        printf("  * Topic Indexing     : %u Categories (%.0f%% Universal Core, STAGED - router untrained, dense fallback at inference)\n",
               st.numTopics, st.coreRatio * 100.0f);
    }
    if (st.dendritic) {
        printf("  * Dendritic Units    : %u Branches per Macro-Neuron (Sub-Cellular Non-Linear FFN)\n", st.numDendrites);
    }
    if (st.pruned) {
        printf("  * Weight Pruning     : ENABLED (%.1f%% Sparsity achieved)\n", st.pruneRatio * 100.0f);
    }
    if (st.lowRank) {
        printf("  * Low-Rank Factor    : ENABLED (Rank %u SVD Projection)\n", st.lowRankDim);
    }
    if (st.kvCompressed) {
        printf("  * KV Cache Quant     : ENABLED (%s Runtime Activation Compression)\n", st.kvQuant);
    }
    if (st.distilled) {
        printf("  * Distilled Student  : ENABLED (Teacher: %s)\n", st.teacherModel);
    }
    printf("  * Conversion Time    : %.2f ms (%.2f seconds)\n", st.durationMs, st.durationMs / 1000.0);
    printf("======================================================================\n");
    return 0;
}
