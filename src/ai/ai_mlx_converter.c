#include "rudy/ai/ai_mlx_converter.h"
#include "rudy/ai/ai_mlx_dequant.h"
#include "rudy/ai/ai_model_format.h"
#include "rudy/ai/ai_quant_pack.h"
#include "rudy/ai/ai_rmdl_block_quant.h"
#include "rudy/ai/ai_rmdl_topic_index.h"
#include "rudy/core/memory.h"
#include "rudy/core/safe_arith.h"
#include "rudy/core/tempfile.h"
#include "rudy/runtime/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <ctype.h>
#ifdef _WIN32
#include <sys/types.h>
#include <sys/stat.h>
#else
#include <sys/stat.h>
#endif

#ifdef _WIN32
#define FSEEK64 _fseeki64
#define FTELL64 _ftelli64
#else
#define FSEEK64 fseeko
#define FTELL64 ftello
#endif

#define MLX_MAX_SHARDS 64
#define MLX_MAX_TENSORS 4096
/* Metadata sanity bounds. These do not restrict real models (the largest
 * transformers have < 200 layers); they stop a crafted config.json or tensor
 * name from driving the per-layer tables and the graph-length arithmetic. */
#define MLX_MAX_LAYERS 4096
#define MLX_MAX_DIM 0x7FFFFFFF
#define MLX_MAX_BITS 8
#define MLX_MAX_GROUP_SIZE 4096

typedef struct {
    char typeName[64];
    int32_t inFeatures;
    int32_t outFeatures;
    uint8_t hasBias;
    double eps;
    double momentum;
    double dropoutP;
    int32_t weightTensorIdx;
    int32_t biasTensorIdx;
    int32_t meanTensorIdx;
    int32_t varTensorIdx;
} MlxSerializedLayer;

typedef struct {
    char name[128];
    char dtype[16];
    uint32_t ndim;
    uint64_t shape[8];
    uint64_t totalElements;
    uint64_t dataOffsetStart;
    uint64_t dataOffsetEnd;
    int shardIdx;
    int companionScalesIdx;
    int companionBiasesIdx;
    bool isCompanion;
    bool isMlxQuantized;
    uint32_t rmdlCols;
    uint32_t rmdlRows;
} MlxTensorEntry;

typedef struct {
    char paths[MLX_MAX_SHARDS][512];
    FILE* files[MLX_MAX_SHARDS];
    int64_t baseOffsets[MLX_MAX_SHARDS];
    int count;
} MlxShardSet;

static uint32_t adler32Checksum(const void* data, size_t len) {
    const uint8_t* bytes = (const uint8_t*)data;
    uint32_t a = 1, b = 0;
    for (size_t i = 0; i < len; i++) {
        a = (a + bytes[i]) % 65521;
        b = (b + a) % 65521;
    }
    return (b << 16) | a;
}

/* The RMDL metadata section is a flat ";key=value" stream and the reader splits
 * it on ';', so a ';' (or CR/LF) inside a value would start an extra record and
 * inject metadata. architecture here comes from config.json, so it is copied
 * through this filter before formatting. Ordinary names contain none of those
 * bytes and stay byte-identical; the filter is lossy by design and truncates at
 * cap-1 rather than risk a partial record. */
static void sanitizeMetaValue(const char* src, char* dst, size_t cap) {
    size_t i = 0;
    for (; src[i] != '\0' && i + 1 < cap; i++) {
        char c = src[i];
        dst[i] = (c == ';' || c == '\r' || c == '\n') ? ' ' : c;
    }
    dst[i] = '\0';
}

static const char* skipWs(const char* s, const char* end) {
    while (s < end && ((unsigned char)*s <= ' ' || *s == ',')) s++;
    return s;
}

static bool parseJsonStringVal(const char** p, const char* end, char* out, size_t maxLen) {
    const char* s = skipWs(*p, end);
    if (s >= end || *s != '"') return false;
    s++;
    size_t i = 0;
    while (s < end && *s != '"') {
        if (*s == '\\' && s + 1 < end) s++;
        if (i + 1 < maxLen) out[i++] = *s;
        s++;
    }
    out[i] = '\0';
    if (s < end && *s == '"') s++;
    *p = s;
    return true;
}

static bool parseJsonIntVal(const char** p, const char* end, int64_t* out) {
    const char* s = skipWs(*p, end);
    if (s >= end) return false;
    bool neg = false;
    if (*s == '-') { neg = true; s++; }
    if (!isdigit((unsigned char)*s)) return false;
    int64_t v = 0;
    while (s < end && isdigit((unsigned char)*s)) {
        int digit = *s - '0';
        if (v > (INT64_MAX - (int64_t)digit) / 10) return false; /* would overflow */
        v = v * 10 + digit;
        s++;
    }
    *out = neg ? -v : v;
    *p = s;
    return true;
}

static void parseConfigJson(const char* json, size_t len, char* arch, uint32_t* layers,
                            uint32_t* dim, uint32_t* heads, uint32_t* vocab,
                            int* quantBits, int* groupSize) {
    if (!json || len == 0) return;
    const char* p = json;
    const char* end = json + len;

    while (p < end) {
        const char* keyStart = strstr(p, "\"");
        if (!keyStart || keyStart >= end) break;
        p = keyStart;
        char key[64];
        if (!parseJsonStringVal(&p, end, key, sizeof(key))) break;
        p = skipWs(p, end);
        if (p < end && *p == ':') p++;
        p = skipWs(p, end);

        if (strcmp(key, "architectures") == 0 && *p == '[') {
            p++;
            char a[64];
            if (parseJsonStringVal(&p, end, a, sizeof(a))) {
                if (strstr(a, "Llama") || strstr(a, "llama")) strcpy(arch, "llama");
                else if (strstr(a, "Qwen2") || strstr(a, "qwen2")) strcpy(arch, "qwen2");
                else if (strstr(a, "Mistral") || strstr(a, "mistral")) strcpy(arch, "mistral");
                else if (strstr(a, "Phi") || strstr(a, "phi")) strcpy(arch, "phi");
                else if (strstr(a, "Gemma") || strstr(a, "gemma")) strcpy(arch, "gemma");
                else strncpy(arch, a, 63);
            }
        } else if (strcmp(key, "num_hidden_layers") == 0 || strcmp(key, "n_layer") == 0) {
            int64_t val = 0;
            if (parseJsonIntVal(&p, end, &val) && val > 0 && val <= MLX_MAX_LAYERS) *layers = (uint32_t)val;
        } else if (strcmp(key, "hidden_size") == 0 || strcmp(key, "d_model") == 0) {
            int64_t val = 0;
            if (parseJsonIntVal(&p, end, &val) && val > 0 && val <= MLX_MAX_DIM) *dim = (uint32_t)val;
        } else if (strcmp(key, "num_attention_heads") == 0 || strcmp(key, "n_head") == 0) {
            int64_t val = 0;
            if (parseJsonIntVal(&p, end, &val) && val > 0 && val <= MLX_MAX_DIM) *heads = (uint32_t)val;
        } else if (strcmp(key, "vocab_size") == 0) {
            int64_t val = 0;
            if (parseJsonIntVal(&p, end, &val) && val > 0 && val <= MLX_MAX_DIM) *vocab = (uint32_t)val;
        } else if (strcmp(key, "bits") == 0) {
            int64_t val = 0;
            if (parseJsonIntVal(&p, end, &val) && val > 0 && val <= MLX_MAX_BITS) *quantBits = (int)val;
        } else if (strcmp(key, "group_size") == 0) {
            int64_t val = 0;
            if (parseJsonIntVal(&p, end, &val) && val > 0 && val <= MLX_MAX_GROUP_SIZE) *groupSize = (int)val;
        } else {
            p++;
        }
    }
}

/* Byte width of the safetensors dtypes this converter understands. Unknown
 * dtypes return 0: the shape-vs-payload cross-check is then skipped because the
 * element decoder would read zeros anyway (mlxDecodeFloatFast default). */
static size_t mlxDtypeByteSize(const char* dtype) {
    if (!dtype) return 0;
    if (strcmp(dtype, "F32") == 0 || strcmp(dtype, "I32") == 0 || strcmp(dtype, "U32") == 0) return 4;
    if (strcmp(dtype, "F16") == 0 || strcmp(dtype, "BF16") == 0 ||
        strcmp(dtype, "I16") == 0 || strcmp(dtype, "U16") == 0) return 2;
    if (strcmp(dtype, "U8") == 0 || strcmp(dtype, "I8") == 0 || strcmp(dtype, "BOOL") == 0) return 1;
    if (strcmp(dtype, "F64") == 0 || strcmp(dtype, "I64") == 0 || strcmp(dtype, "U64") == 0) return 8;
    return 0;
}

/* Byte width of an MlxDType, used to size scale/bias rows from the declared
 * number of scales instead of assuming 2 bytes. Returns 0 for dtypes the
 * dequantizer cannot decode. */
static size_t mlxTypeByteSize(MlxDType t) {
    switch (t) {
        case MLX_DTYPE_F32: return 4;
        case MLX_DTYPE_F16: return 2;
        case MLX_DTYPE_BF16: return 2;
        case MLX_DTYPE_I32: return 4;
        case MLX_DTYPE_U8: return 1;
        case MLX_DTYPE_I8: return 1;
        case MLX_DTYPE_U32: return 4;
        default: return 0;
    }
}

/* Parses one safetensors JSON header into tensors[]. Returns the new tensor
 * count, or -1 when the header is malformed — a bad shape, dtype or offset pair
 * must abort the conversion instead of leaving a half-filled entry whose
 * arithmetic later looks plausible.
 *
 * `dataBytes` is the payload length that follows the header, so every declared
 * data_offsets range is checked against the bytes actually present in the shard,
 * and the declared element count must exactly match the declared byte range for
 * every dtype we decode. */
static int parseSafeTensorsHeader(const char* json, size_t len, int shardIdx, uint64_t dataBytes,
                                  MlxTensorEntry* tensors, int currentCount, int maxTensors) {
    if (!json || len == 0 || !tensors) return -1;
    const char* p = json;
    const char* end = json + len;
    int count = currentCount;

    p = skipWs(p, end);
    if (p < end && *p == '{') p++;

    while (p < end && count < maxTensors) {
        p = skipWs(p, end);
        if (p >= end || *p == '}') break;

        char tensorName[128];
        if (!parseJsonStringVal(&p, end, tensorName, sizeof(tensorName))) {
            p++;
            continue;
        }

        p = skipWs(p, end);
        if (p < end && *p == ':') p++;
        p = skipWs(p, end);

        if (strcmp(tensorName, "__metadata__") == 0) {
            int depth = 0;
            while (p < end) {
                if (*p == '{') depth++;
                else if (*p == '}') {
                    depth--;
                    if (depth <= 0) { p++; break; }
                }
                p++;
            }
            continue;
        }

        if (p >= end || *p != '{') return -1;
        p++;

        MlxTensorEntry* t = &tensors[count];
        memset(t, 0, sizeof(MlxTensorEntry));
        strncpy(t->name, tensorName, sizeof(t->name) - 1);
        t->shardIdx = shardIdx;
        t->companionScalesIdx = -1;
        t->companionBiasesIdx = -1;
        bool hasShape = false, hasOffsets = false;

        while (p < end && *p != '}') {
            p = skipWs(p, end);
            char prop[32];
            if (!parseJsonStringVal(&p, end, prop, sizeof(prop))) { p++; continue; }
            p = skipWs(p, end);
            if (p < end && *p == ':') p++;
            p = skipWs(p, end);

            if (strcmp(prop, "dtype") == 0) {
                if (!parseJsonStringVal(&p, end, t->dtype, sizeof(t->dtype))) return -1;
            } else if (strcmp(prop, "shape") == 0 && *p == '[') {
                p++;
                t->ndim = 0;
                uint64_t total = 1;
                while (p < end && *p != ']') {
                    int64_t dimVal = 0;
                    if (!parseJsonIntVal(&p, end, &dimVal)) return -1;
                    if (dimVal < 0 || t->ndim >= 8) return -1;
                    t->shape[t->ndim++] = (uint64_t)dimVal;
                    if (!rudy_ck_mul_u64(total, (uint64_t)dimVal, &total)) return -1;
                    p = skipWs(p, end);
                }
                if (p >= end || *p != ']') return -1;
                p++;
                t->totalElements = total;
                hasShape = true;
            } else if (strcmp(prop, "data_offsets") == 0 && *p == '[') {
                p++;
                int64_t oStart = 0, oEnd = 0;
                if (!parseJsonIntVal(&p, end, &oStart)) return -1;
                p = skipWs(p, end);
                if (!parseJsonIntVal(&p, end, &oEnd)) return -1;
                p = skipWs(p, end);
                if (p >= end || *p != ']') return -1;
                p++;
                if (oStart < 0 || oEnd < oStart || (uint64_t)oEnd > dataBytes) return -1;
                t->dataOffsetStart = (uint64_t)oStart;
                t->dataOffsetEnd = (uint64_t)oEnd;
                hasOffsets = true;
            } else {
                while (p < end && *p != ',' && *p != '}') p++;
            }
        }
        if (p < end && *p == '}') p++;
        if (!hasShape || !hasOffsets) return -1;

        /* Declared element count == declared payload bytes for this dtype. This
         * is the invariant every later row read and weight-byte count relies on. */
        size_t dtSize = mlxDtypeByteSize(t->dtype);
        if (dtSize != 0) {
            uint64_t payloadBytes = t->dataOffsetEnd - t->dataOffsetStart;
            uint64_t expectedBytes = 0;
            if (!rudy_ck_mul_u64(t->totalElements, (uint64_t)dtSize, &expectedBytes) ||
                expectedBytes != payloadBytes) {
                return -1;
            }
        }
        count++;
    }
    return count;
}

static bool resolveShardsAndConfig(const char* inPath, MlxShardSet* shards, char* outConfigPath, size_t outConfigLen) {
    shards->count = 0;
    outConfigPath[0] = '\0';

    // 1. Check if inPath is directly a .safetensors file.
    // fopen() on a directory SUCCEEDS on POSIX, so require a regular file first.
    bool inIsRegular = false;
#ifdef _WIN32
    struct _stat stInfo;
    if (_stat(inPath, &stInfo) == 0) inIsRegular = (stInfo.st_mode & _S_IFREG) != 0;
#else
    struct stat stInfo;
    if (stat(inPath, &stInfo) == 0) inIsRegular = S_ISREG(stInfo.st_mode);
#endif
    FILE* fDirect = inIsRegular ? fopen(inPath, "rb") : NULL;
    if (fDirect) {
        fclose(fDirect);
        strncpy(shards->paths[0], inPath, sizeof(shards->paths[0]) - 1);
        shards->count = 1;

        char dirBuf[512];
        strncpy(dirBuf, inPath, sizeof(dirBuf) - 1);
        char* lastSlash = strrchr(dirBuf, '/');
        if (!lastSlash) lastSlash = strrchr(dirBuf, '\\');
        if (lastSlash) {
            *lastSlash = '\0';
            snprintf(outConfigPath, outConfigLen, "%s/config.json", dirBuf);
        } else {
            snprintf(outConfigPath, outConfigLen, "config.json");
        }
        return true;
    }

    // 2. Check if inPath has model.safetensors.index.json (Sharded SafeTensors)
    char indexPath[512];
    snprintf(indexPath, sizeof(indexPath), "%s/model.safetensors.index.json", inPath);
    FILE* fIndex = fopen(indexPath, "rb");
    if (fIndex) {
        snprintf(outConfigPath, outConfigLen, "%s/config.json", inPath);
        FSEEK64(fIndex, 0, SEEK_END);
        long idxLen = (long)FTELL64(fIndex);
        FSEEK64(fIndex, 0, SEEK_SET);

        if (idxLen > 0 && idxLen < 10 * 1024 * 1024) {
            char* idxBuf = (char*)malloc((size_t)idxLen + 1);
            if (idxBuf && fread(idxBuf, 1, (size_t)idxLen, fIndex) == (size_t)idxLen) {
                idxBuf[idxLen] = '\0';
                const char* cur = idxBuf;
                const char* end = idxBuf + idxLen;

                while (cur < end && shards->count < MLX_MAX_SHARDS) {
                    const char* stMatch = strstr(cur, ".safetensors");
                    if (!stMatch) break;
                    const char* quoteStart = stMatch;
                    while (quoteStart > cur && *(quoteStart - 1) != '"') quoteStart--;
                    size_t fnLen = (size_t)(stMatch + 12 - quoteStart);
                    if (fnLen > 0 && fnLen < 256) {
                        char shardFn[256];
                        strncpy(shardFn, quoteStart, fnLen);
                        shardFn[fnLen] = '\0';

                        char fullShardPath[512];
                        snprintf(fullShardPath, sizeof(fullShardPath), "%s/%s", inPath, shardFn);

                        bool already = false;
                        for (int s = 0; s < shards->count; s++) {
                            if (strcmp(shards->paths[s], fullShardPath) == 0) { already = true; break; }
                        }
                        if (!already) {
                            strncpy(shards->paths[shards->count++], fullShardPath, sizeof(shards->paths[0]) - 1);
                        }
                    }
                    cur = stMatch + 12;
                }
            }
            if (idxBuf) free(idxBuf);
        }
        fclose(fIndex);
        if (shards->count > 0) return true;
    }

    // 3. Check single model.safetensors in directory
    char safePath[512];
    snprintf(safePath, sizeof(safePath), "%s/model.safetensors", inPath);
    FILE* fCheck = fopen(safePath, "rb");
    if (fCheck) {
        fclose(fCheck);
        strncpy(shards->paths[0], safePath, sizeof(shards->paths[0]) - 1);
        shards->count = 1;
        snprintf(outConfigPath, outConfigLen, "%s/config.json", inPath);
        return true;
    }
    return false;
}

bool convertMlxToRmdl(const char* inputPath, const char* rmdlPath, const char* precision, int maxLayers, MlxConvertStats* stats) {
    if (!inputPath || !rmdlPath) return false;
    clock_t cStart = clock();

    /* All owned resources start NULL so every failure path can cascade through
     * the cleanup labels at the bottom without touching uninitialised state. */
    MlxTensorEntry* rawTensors = NULL;
    MlxTensorEntry* convTensors = NULL;
    float* fp32Buf = NULL;
    uint8_t* writeBuf = NULL;
    FILE* fOut = NULL;

    MlxShardSet shards;
    memset(&shards, 0, sizeof(shards));
    char configPath[512];
    if (!resolveShardsAndConfig(inputPath, &shards, configPath, sizeof(configPath))) {
        fprintf(stderr, "[MLX Converter] Error: Could not locate SafeTensors shards for '%s'\n", inputPath);
        return false;
    }

    size_t totalInputBytes = 0;
    rawTensors = (MlxTensorEntry*)calloc(MLX_MAX_TENSORS, sizeof(MlxTensorEntry));
    if (!rawTensors) {
        fprintf(stderr, "[MLX Converter] Error: out of memory allocating tensor table\n");
        return false;
    }
    int rawCount = 0;

    for (int s = 0; s < shards.count; s++) {
        shards.files[s] = fopen(shards.paths[s], "rb");
        if (!shards.files[s]) {
            fprintf(stderr, "[MLX Converter] Error: Failed to open shard '%s'\n", shards.paths[s]);
            for (int k = 0; k < s; k++) if (shards.files[k]) fclose(shards.files[k]);
            free(rawTensors);
            return false;
        }
        setvbuf(shards.files[s], NULL, _IOFBF, 2 * 1024 * 1024);

        FSEEK64(shards.files[s], 0, SEEK_END);
        int64_t shardSize = (int64_t)FTELL64(shards.files[s]);
        FSEEK64(shards.files[s], 0, SEEK_SET);
        size_t newInputBytes = 0;
        if (shardSize < 0 || !rudy_ck_add(totalInputBytes, (size_t)shardSize, &newInputBytes)) {
            fprintf(stderr, "[MLX Converter] Error: Cannot size shard '%s'\n", shards.paths[s]);
            for (int k = 0; k <= s; k++) if (shards.files[k]) fclose(shards.files[k]);
            free(rawTensors);
            return false;
        }
        totalInputBytes = newInputBytes;

        uint64_t headerLen = 0;
        if (fread(&headerLen, sizeof(uint64_t), 1, shards.files[s]) != 1 || headerLen == 0 || headerLen > 64 * 1024 * 1024) {
            fprintf(stderr, "[MLX Converter] Error: Invalid header length in shard '%s'\n", shards.paths[s]);
            for (int k = 0; k <= s; k++) if (shards.files[k]) fclose(shards.files[k]);
            free(rawTensors);
            return false;
        }
        /* The header must leave the declared tensor payload inside the file. */
        if ((uint64_t)shardSize < 8 || headerLen > (uint64_t)shardSize - 8) {
            fprintf(stderr, "[MLX Converter] Error: Header length exceeds shard size in '%s'\n", shards.paths[s]);
            for (int k = 0; k <= s; k++) if (shards.files[k]) fclose(shards.files[k]);
            free(rawTensors);
            return false;
        }
        uint64_t shardDataBytes = (uint64_t)shardSize - 8 - headerLen;

        char* hBuf = (char*)malloc((size_t)headerLen + 1);
        if (!hBuf || fread(hBuf, 1, (size_t)headerLen, shards.files[s]) != headerLen) {
            if (hBuf) free(hBuf);
            for (int k = 0; k <= s; k++) if (shards.files[k]) fclose(shards.files[k]);
            free(rawTensors);
            return false;
        }
        hBuf[headerLen] = '\0';
        shards.baseOffsets[s] = 8 + (int64_t)headerLen;

        int prevCount = rawCount;
        rawCount = parseSafeTensorsHeader(hBuf, (size_t)headerLen, s, shardDataBytes,
                                          rawTensors, rawCount, MLX_MAX_TENSORS);
        free(hBuf);
        if (rawCount < prevCount) {
            fprintf(stderr, "[MLX Converter] Error: Malformed SafeTensors header in shard '%s'\n", shards.paths[s]);
            for (int k = 0; k <= s; k++) if (shards.files[k]) fclose(shards.files[k]);
            free(rawTensors);
            return false;
        }
    }

    if (rawCount <= 0) {
        fprintf(stderr, "[MLX Converter] Error: No tensors parsed from SafeTensors header(s)\n");
        for (int s = 0; s < shards.count; s++) if (shards.files[s]) fclose(shards.files[s]);
        free(rawTensors);
        return false;
    }

    char arch[64] = "transformer";
    uint32_t blockCount = 16;
    uint32_t embeddingLength = 2048;
    uint32_t headCount = 16;
    uint32_t vocabSize = 32000;
    int quantBits = 4;
    int groupSize = 32;

    FILE* fCfg = fopen(configPath, "rb");
    if (fCfg) {
        FSEEK64(fCfg, 0, SEEK_END);
        long cfgLen = (long)FTELL64(fCfg);
        FSEEK64(fCfg, 0, SEEK_SET);
        if (cfgLen > 0 && cfgLen < 1024 * 1024) {
            char* cfgBuf = (char*)malloc((size_t)cfgLen + 1);
            if (cfgBuf && fread(cfgBuf, 1, (size_t)cfgLen, fCfg) == (size_t)cfgLen) {
                cfgBuf[cfgLen] = '\0';
                parseConfigJson(cfgBuf, (size_t)cfgLen, arch, &blockCount, &embeddingLength,
                                &headCount, &vocabSize, &quantBits, &groupSize);
            }
            if (cfgBuf) free(cfgBuf);
        }
        fclose(fCfg);
    }

    int maxLayerIdx = -1;
    for (int i = 0; i < rawCount; i++) {
        if (strstr(rawTensors[i].name, "embed_tokens") || strstr(rawTensors[i].name, "token_embd")) {
            if (rawTensors[i].ndim >= 2) {
                if (rawTensors[i].shape[0] > (uint64_t)MLX_MAX_DIM ||
                    rawTensors[i].shape[1] > (uint64_t)MLX_MAX_DIM) {
                    fprintf(stderr, "[MLX Converter] Error: embedding tensor '%s' has out-of-range dims\n",
                            rawTensors[i].name);
                    for (int s = 0; s < shards.count; s++) if (shards.files[s]) fclose(shards.files[s]);
                    free(rawTensors);
                    return false;
                }
                vocabSize = (uint32_t)rawTensors[i].shape[0];
                embeddingLength = (uint32_t)rawTensors[i].shape[1];
            }
        }
        const char* lptr = strstr(rawTensors[i].name, "layers.");
        if (!lptr) lptr = strstr(rawTensors[i].name, "blk.");
        if (lptr) {
            int lidx = -1;
            if (sscanf(lptr, "layers.%d.", &lidx) == 1 || sscanf(lptr, "blk.%d.", &lidx) == 1) {
                if (lidx > maxLayerIdx) maxLayerIdx = lidx;
            }
        }
    }
    if (maxLayerIdx >= (int)MLX_MAX_LAYERS) {
        fprintf(stderr, "[MLX Converter] Error: layer index %d exceeds the supported maximum (%d)\n",
                maxLayerIdx, MLX_MAX_LAYERS - 1);
        for (int s = 0; s < shards.count; s++) if (shards.files[s]) fclose(shards.files[s]);
        free(rawTensors);
        return false;
    }
    if (maxLayerIdx >= 0) blockCount = (uint32_t)(maxLayerIdx + 1);
    if (headCount == 0 && embeddingLength > 0) headCount = embeddingLength / 128;
    if (headCount == 0) headCount = 16;
    uint32_t origBlockCount = blockCount;
    int keptLayerMap[1024];
    memset(keptLayerMap, -1, sizeof(keptLayerMap));
    bool doPrune = (maxLayers > 0 && (uint32_t)maxLayers < blockCount);
    if (doPrune) {
        for (int k = 0; k < maxLayers; k++) {
            int origIdx = (maxLayers > 1) ? (int)(((int64_t)k * (origBlockCount - 1) + (maxLayers - 1) / 2) / (maxLayers - 1)) : 0;
            if (origIdx >= 0 && origIdx < (int)origBlockCount && origIdx < 1024) keptLayerMap[origIdx] = k;
        }
        blockCount = (uint32_t)maxLayers;
    }

    // Pair MLX Quantized linear layers (.weight + .scales + .biases)
    bool hasMlxQuant = false;
    for (int i = 0; i < rawCount; i++) {
        char* wPos = strstr(rawTensors[i].name, ".weight");
        if (wPos && (wPos[7] == '\0')) {
            char baseName[128];
            size_t baseLen = (size_t)(wPos - rawTensors[i].name);
            strncpy(baseName, rawTensors[i].name, baseLen);
            baseName[baseLen] = '\0';

            char scalesName[128], biasesName[128];
            snprintf(scalesName, sizeof(scalesName), "%s.scales", baseName);
            snprintf(biasesName, sizeof(biasesName), "%s.biases", baseName);

            int sIdx = -1, bIdx = -1;
            for (int j = 0; j < rawCount; j++) {
                if (strcmp(rawTensors[j].name, scalesName) == 0) sIdx = j;
                else if (strcmp(rawTensors[j].name, biasesName) == 0) bIdx = j;
            }

            if (sIdx >= 0) {
                hasMlxQuant = true;
                rawTensors[i].companionScalesIdx = sIdx;
                rawTensors[i].companionBiasesIdx = bIdx;
                rawTensors[i].isMlxQuantized = true;
                rawTensors[sIdx].isCompanion = true;
                if (bIdx >= 0) rawTensors[bIdx].isCompanion = true;

                /* Shape/strides are what the streaming loop trusts for row sizes,
                 * weight byte counts and the scale-row bound below, so a tensor
                 * whose declared shapes cannot be consistent is rejected here. */
                bool shapeOk = rawTensors[i].ndim >= 2 && rawTensors[sIdx].ndim >= 1;
                uint64_t outFeatures = shapeOk ? rawTensors[i].shape[0] : 0;
                uint64_t packedCols = shapeOk ? rawTensors[i].shape[1] : 0;
                uint64_t scalesCols = shapeOk ? rawTensors[sIdx].shape[rawTensors[sIdx].ndim - 1] : 0;
                uint64_t inFeatures = 0;
                if (shapeOk && outFeatures > 0 && outFeatures <= (uint64_t)MLX_MAX_DIM &&
                    packedCols > 0 && scalesCols > 0) {
                    if (strcmp(rawTensors[i].dtype, "U32") == 0) {
                        shapeOk = rudy_ck_mul_u64(packedCols, 8, &inFeatures);
                    } else if (strcmp(rawTensors[i].dtype, "U8") == 0) {
                        shapeOk = rudy_ck_mul_u64(packedCols, (quantBits == 8) ? 1u : 2u, &inFeatures);
                    } else {
                        shapeOk = rudy_ck_mul_u64(scalesCols, (uint64_t)groupSize, &inFeatures);
                    }
                } else {
                    shapeOk = false;
                }
                if (!shapeOk || inFeatures == 0 || inFeatures > (uint64_t)MLX_MAX_DIM) {
                    fprintf(stderr, "[MLX Converter] Error: quantized tensor '%s' has inconsistent shape/scales\n",
                            rawTensors[i].name);
                    goto fail_raw_tensors;
                }
                groupSize = (int)(inFeatures / scalesCols);
                /* The dequantizer will read ceil(inFeatures / groupSize) scales
                 * and biases from each row; those reads must stay inside the
                 * declared scale row. */
                if (groupSize <= 0 ||
                    (inFeatures + (uint64_t)groupSize - 1) / (uint64_t)groupSize > scalesCols) {
                    fprintf(stderr, "[MLX Converter] Error: tensor '%s' scale row cannot cover %llu columns\n",
                            rawTensors[i].name, (unsigned long long)inFeatures);
                    goto fail_raw_tensors;
                }
                if (!rudy_ck_mul_u64(outFeatures, inFeatures, &rawTensors[i].totalElements)) {
                    fprintf(stderr, "[MLX Converter] Error: tensor '%s' element count overflows\n",
                            rawTensors[i].name);
                    goto fail_raw_tensors;
                }
                rawTensors[i].rmdlRows = (uint32_t)outFeatures; rawTensors[i].rmdlCols = (uint32_t)inFeatures;
                rawTensors[i].ndim = 2;
                rawTensors[i].shape[0] = outFeatures; rawTensors[i].shape[1] = inFeatures;
            }
        }
    }

    convTensors = (MlxTensorEntry*)calloc((size_t)rawCount, sizeof(MlxTensorEntry));
    if (!convTensors) {
        fprintf(stderr, "[MLX Converter] Error: out of memory allocating converted tensor table\n");
        goto fail_raw_tensors;
    }
    uint32_t convertedTensors = 0;
    uint64_t totalParams = 0;

    for (int i = 0; i < rawCount; i++) {
        if (rawTensors[i].isCompanion) continue;
        if (doPrune) {
            const char* lptr = strstr(rawTensors[i].name, "layers.");
            if (!lptr) lptr = strstr(rawTensors[i].name, "blk.");
            if (lptr) {
                int lidx = -1;
                bool isLayers = (strncmp(lptr, "layers.", 7) == 0);
                if (sscanf(lptr, isLayers ? "layers.%d." : "blk.%d.", &lidx) == 1) {
                    if (lidx < 0 || lidx >= (int)origBlockCount || lidx >= 1024 || keptLayerMap[lidx] < 0) continue;
                    int newIdx = keptLayerMap[lidx];
                    const char* d1 = strchr(lptr, '.');
                    const char* d2 = d1 ? strchr(d1 + 1, '.') : NULL;
                    if (d2) {
                        char renamed[128];
                        size_t prefixLen = (size_t)(lptr - rawTensors[i].name);
                        snprintf(renamed, sizeof(renamed), "%.*s%s%d%s", (int)prefixLen, rawTensors[i].name, isLayers ? "layers." : "blk.", newIdx, d2);
                        strncpy(rawTensors[i].name, renamed, sizeof(rawTensors[i].name) - 1);
                        rawTensors[i].name[sizeof(rawTensors[i].name) - 1] = '\0';
                    }
                }
            }
        }
        if (rawTensors[i].totalElements > UINT64_MAX - totalParams) {
            fprintf(stderr, "[MLX Converter] Error: total parameter count overflows\n");
            goto fail_conv_tensors;
        }
        convTensors[convertedTensors] = rawTensors[i];
        totalParams += rawTensors[i].totalElements;
        convertedTensors++;
    }

    uint32_t rmdlFlags = rmdlStringToFlag(precision);
    bool optNoise = false;
    uint32_t cleanBase = rmdlFlags & ~RMDL_FLAG_OPTIMIZED_MASK;
    bool isLowBit = (cleanBase & (RMDL_FLAG_Q4_0 | RMDL_FLAG_Q3_0 | RMDL_FLAG_Q2_0 | RMDL_FLAG_Q1_58_0 |
                                 RMDL_FLAG_Q1_0 | RMDL_FLAG_INT4 | RMDL_FLAG_INT3 | RMDL_FLAG_INT2 |
                                 RMDL_FLAG_TERNARY | RMDL_FLAG_BIT1)) != 0;
    if (isLowBit || (precision && (strstr(precision, "opt") || strstr(precision, "noise") || strstr(precision, "preserve")))) {
        optNoise = true;
        rmdlFlags |= (RMDL_FLAG_NOISE_OPTIMIZED | RMDL_FLAG_MIXED_PRECISION);
    }
    bool enableTopicIndex = precision && (strstr(precision, "topic-index") || strstr(precision, "topic_index") || strstr(precision, "indexed"));
    int numTopics = 8, topK = 2;
    float coreRatio = 0.25f, threshold = 0.05f;
    if (enableTopicIndex) {
        rmdlFlags |= RMDL_FLAG_TOPIC_INDEXED;
        const char* ntStr = strstr(precision, "num-topics=");
        if (!ntStr) ntStr = strstr(precision, "num_topics=");
        if (ntStr) { int val = atoi(ntStr + 11); if (val > 0 && val <= RMDL_MAX_TOPICS) numTopics = val; }
        if (numTopics >= 32) { coreRatio = 0.45f; topK = 8; }
        const char* crStr = strstr(precision, "core-ratio=");
        if (!crStr) crStr = strstr(precision, "core_ratio=");
        if (crStr) { float val = (float)atof(crStr + 11); if (val >= 0.10f && val <= 0.80f) coreRatio = val; }
        const char* tkStr = strstr(precision, "top-k=");
        if (!tkStr) tkStr = strstr(precision, "top_k=");
        if (tkStr) { int val = atoi(tkStr + 6); if (val > 0 && val <= numTopics) topK = val; }
        const char* thStr = strstr(precision, "threshold=");
        if (thStr) threshold = (float)atof(thStr + 10);
    }
    bool enableCerebellum = precision && (strstr(precision, "cerebellum") || strstr(precision, "micro-router"));
    int gateRank = RMDL_CEREBELLUM_DEFAULT_RANK;
    if (enableCerebellum) {
        rmdlFlags |= RMDL_FLAG_CEREBELLUM;
        const char* grStr = strstr(precision, "gate-rank=");
        if (!grStr) grStr = strstr(precision, "gate_rank=");
        if (grStr) { int val = atoi(grStr + 10); if (val > 0 && val <= 64) gateRank = val; }
    }

    fOut = rudyOpenReservedForWrite(rmdlPath);
    if (!fOut) {
        fprintf(stderr, "[MLX Converter] Error: Failed to open output '%s'\n", rmdlPath);
        for (int s = 0; s < shards.count; s++) if (shards.files[s]) fclose(shards.files[s]);
        free(convTensors); free(rawTensors);
        return false;
    }
    setvbuf(fOut, NULL, _IOFBF, 2 * 1024 * 1024);

    char metaBuf[1024];
    /* architecture comes from config.json; sanitise it before it reaches the
     * ";key=value" metadata stream (see sanitizeMetaValue) and keep the raw
     * value for stats reporting. */
    char metaArch[64];
    sanitizeMetaValue(arch, metaArch, sizeof(metaArch));
    int metaLen = snprintf(metaBuf, sizeof(metaBuf),
        "framework=RudyLang;version=%s;architecture=%s;layers=%u;dim=%u;heads=%u;vocab_size=%u;source=MLX;format=RMDL_V1;noise_opt=%s;topic_index=%s;cerebellum=%s;gate_rank=%d;num_topics=%d;core_ratio=%.2f;top_k=%d;threshold=%.2f",
        RUDY_VERSION, metaArch, blockCount, embeddingLength, headCount, vocabSize, optNoise ? "true" : "false",
        enableTopicIndex ? "true" : "false", enableCerebellum ? "true" : "false", gateRank, numTopics, coreRatio, topK, threshold);
    /* Router (topic-index/cerebellum) weights are deterministic noise until trained. */
    /* Clamp snprintf's would-be length to the actual buffer content first. */
    if (metaLen < 0) metaLen = 0;
    if (metaLen >= (int)sizeof(metaBuf)) metaLen = (int)sizeof(metaBuf) - 1;
    {
        const char* rtTag = ";router_trained=false";
        int rtLen = (int)strlen(rtTag);
        if (metaLen + rtLen < (int)sizeof(metaBuf)) {
            memcpy(metaBuf + metaLen, rtTag, (size_t)rtLen + 1);
            metaLen += rtLen;
        }
    }

    uint32_t totalRmdlLayers = blockCount + 2;
    MlxSerializedLayer* sLayers = (MlxSerializedLayer*)rudy_ck_calloc(totalRmdlLayers, sizeof(MlxSerializedLayer));
    if (!sLayers) {
        fprintf(stderr, "[MLX Converter] Error: out of memory allocating layer table\n");
        goto fail_io;
    }
    strcpy(sLayers[0].typeName, "Embedding"); sLayers[0].inFeatures = (int32_t)vocabSize; sLayers[0].outFeatures = (int32_t)embeddingLength; sLayers[0].weightTensorIdx = 0;
    for (uint32_t b = 1; b <= blockCount; b++) {
        strcpy(sLayers[b].typeName, "TransformerBlock"); sLayers[b].inFeatures = sLayers[b].outFeatures = (int32_t)embeddingLength; sLayers[b].weightTensorIdx = (int32_t)b;
    }
    strcpy(sLayers[totalRmdlLayers - 1].typeName, "Linear"); sLayers[totalRmdlLayers - 1].inFeatures = (int32_t)embeddingLength; sLayers[totalRmdlLayers - 1].outFeatures = (int32_t)vocabSize;
    sLayers[totalRmdlLayers - 1].weightTensorIdx = (int32_t)(convertedTensors > 0 ? convertedTensors - 1 : 0);

    /* graphLen is written into a uint32 header field: build it with checked
     * arithmetic and refuse anything that would truncate. */
    size_t layerTableBytes = 0;
    size_t perTensorGraphBytes = (sizeof(uint32_t) * 2 + 128 + 8 * 8 + 8 * 2);
    size_t tensorGraphBytes = 0;
    size_t graphLenSz = 0;
    if (!rudy_ck_mul((size_t)totalRmdlLayers, sizeof(MlxSerializedLayer), &layerTableBytes) ||
        !rudy_ck_mul((size_t)convertedTensors, perTensorGraphBytes, &tensorGraphBytes) ||
        !rudy_ck_add(layerTableBytes, tensorGraphBytes, &graphLenSz) ||
        graphLenSz > (size_t)UINT32_MAX) {
        fprintf(stderr, "[MLX Converter] Error: graph length overflows\n");
        free(sLayers);
        goto fail_io;
    }
    uint32_t graphLen = (uint32_t)graphLenSz;
    uint64_t weightsLen = 0;
    for (uint32_t t = 0; t < convertedTensors; t++) {
        int layerIdx = -1;
        const char* lptr = strstr(convTensors[t].name, "layers.");
        if (!lptr) lptr = strstr(convTensors[t].name, "blk.");
        if (lptr) sscanf(lptr + 7, "%d.", &layerIdx);

        uint32_t tFlags = (rmdlFlags & RMDL_FLAG_MIXED_PRECISION) ?
            rmdlGetTensorPrecisionEx(convTensors[t].name, rmdlFlags, convTensors[t].ndim, convTensors[t].totalElements, layerIdx, (int)blockCount) :
            (rmdlFlags & ~RMDL_FLAG_OPTIMIZED_MASK);
        uint64_t tensorBytes = rmdlCalculateTensorWeightBytes(convTensors[t].totalElements, tFlags);
        if (tensorBytes > UINT64_MAX - weightsLen) {
            fprintf(stderr, "[MLX Converter] Error: weight byte count overflows\n");
            free(sLayers);
            goto fail_io;
        }
        weightsLen += tensorBytes;
    }

    RmdlHeader header;
    memset(&header, 0, sizeof(header));
    memcpy(header.magic, RMDL_MAGIC, 4);
    header.version = RMDL_VERSION;
    header.flags = rmdlFlags;
    header.timestamp = (uint64_t)time(NULL);
    header.layerCount = totalRmdlLayers;
    header.tensorCount = convertedTensors;
    header.totalElements = totalParams;
    header.metadataLen = (uint32_t)metaLen;
    header.graphLen = graphLen;
    header.weightsLen = weightsLen;
    header.checksum = adler32Checksum(metaBuf, (size_t)metaLen);

    fwrite(&header, sizeof(RmdlHeader), 1, fOut);
    fwrite(metaBuf, 1, (size_t)metaLen, fOut);
    fwrite(sLayers, sizeof(MlxSerializedLayer), (size_t)totalRmdlLayers, fOut);
    free(sLayers);

    uint64_t curRmdlOffset = 0;
    for (uint32_t t = 0; t < convertedTensors; t++) {
        uint32_t nameLen = (uint32_t)strlen(convTensors[t].name);
        fwrite(&nameLen, sizeof(uint32_t), 1, fOut);
        fwrite(convTensors[t].name, 1, (size_t)nameLen, fOut);
        fwrite(&convTensors[t].ndim, sizeof(uint32_t), 1, fOut);
        fwrite(convTensors[t].shape, sizeof(uint64_t), 8, fOut);
        fwrite(&convTensors[t].totalElements, sizeof(uint64_t), 1, fOut);
        fwrite(&curRmdlOffset, sizeof(uint64_t), 1, fOut);
        if (convTensors[t].totalElements > UINT64_MAX - curRmdlOffset) {
            fprintf(stderr, "[MLX Converter] Error: tensor offset table overflows\n");
            goto fail_io;
        }
        curRmdlOffset += convTensors[t].totalElements;
    }

    const size_t kChunkElems = 262144;
    fp32Buf = (float*)malloc(kChunkElems * sizeof(float));
    writeBuf = (uint8_t*)malloc(kChunkElems * 2 + 8192);
    uint16_t* halfBuf = (uint16_t*)writeBuf;
    if (!fp32Buf || !writeBuf) {
        fprintf(stderr, "[MLX Converter] Error: out of memory allocating streaming buffers\n");
        goto fail_io;
    }

    // High-performance streaming row-by-row & chunked dequantization loop
    for (uint32_t t = 0; t < convertedTensors; t++) {
        uint64_t elems = convTensors[t].totalElements;
        int layerIdx = -1;
        const char* lptr = strstr(convTensors[t].name, "layers.");
        if (!lptr) lptr = strstr(convTensors[t].name, "blk.");
        if (lptr) sscanf(lptr + 7, "%d.", &layerIdx);

        uint32_t tFlags = (rmdlFlags & RMDL_FLAG_MIXED_PRECISION) ?
            rmdlGetTensorPrecisionEx(convTensors[t].name, rmdlFlags, convTensors[t].ndim, convTensors[t].totalElements, layerIdx, (int)blockCount) :
            (rmdlFlags & ~RMDL_FLAG_OPTIMIZED_MASK);

        if (convTensors[t].isMlxQuantized) {
            int sIdx = convTensors[t].companionScalesIdx;
            int bIdx = convTensors[t].companionBiasesIdx;

            uint8_t* sAll = NULL;
            uint8_t* bAll = NULL;
            uint8_t* wRow = NULL;
            uint8_t* sRow = NULL;
            uint8_t* bRow = NULL;
            uint8_t* rowWork = NULL;
            float* rowFp32 = NULL;

            if (sIdx < 0 || sIdx >= rawCount || bIdx >= rawCount) {
                fprintf(stderr, "[MLX Converter] Error: tensor '%s' lost its scale/bias companion\n",
                        convTensors[t].name);
                goto fail_quant_rows;
            }

            MlxDType wDType = mlxParseDType(convTensors[t].dtype);
            MlxDType sDType = mlxParseDType(rawTensors[sIdx].dtype);
            MlxDType bDType = (bIdx >= 0) ? mlxParseDType(rawTensors[bIdx].dtype) : MLX_DTYPE_UNKNOWN;

            uint32_t rows = convTensors[t].rmdlRows;
            uint32_t cols = convTensors[t].rmdlCols;
            if (rows == 0 || cols == 0 || rawTensors[sIdx].ndim < 1) {
                fprintf(stderr, "[MLX Converter] Error: quantized tensor '%s' has an empty shape\n",
                        convTensors[t].name);
                goto fail_quant_rows;
            }
            uint32_t scalesCols = (uint32_t)rawTensors[sIdx].shape[rawTensors[sIdx].ndim - 1];
            if (scalesCols == 0 || scalesCols > cols) {
                fprintf(stderr, "[MLX Converter] Error: quantized tensor '%s' has an invalid scale row\n",
                        convTensors[t].name);
                goto fail_quant_rows;
            }
            int gSize = (int)(cols / scalesCols);
            /* mlxDequantRowAffine() reads one scale/bias per ceil(cols/gSize)
             * group; that must not run past the declared scale row. */
            if (gSize <= 0 || ((uint64_t)cols + (uint64_t)gSize - 1) / (uint64_t)gSize > (uint64_t)scalesCols) {
                fprintf(stderr, "[MLX Converter] Error: tensor '%s' scale row cannot cover %u columns\n",
                        convTensors[t].name, cols);
                goto fail_quant_rows;
            }
            size_t sBpe = (sIdx >= 0) ? mlxTypeByteSize(sDType) : 0;
            size_t bBpe = (bIdx >= 0) ? mlxTypeByteSize(bDType) : 0;
            if ((sIdx >= 0 && sBpe == 0) || (bIdx >= 0 && bBpe == 0)) {
                fprintf(stderr, "[MLX Converter] Error: unsupported scale/bias dtype on tensor '%s'\n",
                        convTensors[t].name);
                goto fail_quant_rows;
            }

            /* Weight row bytes exactly as mlxDequantRowAffine() indexes them:
             * 4-bit U32 packs 8 values/u32, U32 2-bit packs 16/u32, 8-bit reads
             * bytes, 4-bit U8 packs two values/byte, and any other bit count
             * falls into the 4-bit U32 path. */
            size_t wRowNeedBytes = 0;
            if (quantBits == 8) {
                wRowNeedBytes = (size_t)cols;
            } else if (quantBits == 2) {
                if (!rudy_ck_mul(((size_t)cols + 15) / 16, sizeof(uint32_t), &wRowNeedBytes)) goto fail_quant_rows;
            } else if (quantBits != 4) {
                if (!rudy_ck_mul(((size_t)cols + 7) / 8, sizeof(uint32_t), &wRowNeedBytes)) goto fail_quant_rows;
            } else if (wDType == MLX_DTYPE_U32) {
                if (!rudy_ck_mul(((size_t)cols + 7) / 8, sizeof(uint32_t), &wRowNeedBytes)) goto fail_quant_rows;
            } else {
                wRowNeedBytes = ((size_t)cols + 1) / 2;
            }
            size_t sRowBytes = 0, bRowBytes = 0;
            if (!rudy_ck_mul((size_t)scalesCols, sBpe, &sRowBytes)) goto fail_quant_rows;
            if (bIdx >= 0 && !rudy_ck_mul((size_t)scalesCols, bBpe, &bRowBytes)) goto fail_quant_rows;

            /* Declared payloads are the authority for how many bytes each row may
             * actually read; the weight payload must be divisible by the row
             * count so the row stride is well defined. */
            uint64_t wPayloadBytes = convTensors[t].dataOffsetEnd - convTensors[t].dataOffsetStart;
            uint64_t sPayloadBytes = rawTensors[sIdx].dataOffsetEnd - rawTensors[sIdx].dataOffsetStart;
            uint64_t bPayloadBytes = (bIdx >= 0) ? rawTensors[bIdx].dataOffsetEnd - rawTensors[bIdx].dataOffsetStart : 0;
            if (wPayloadBytes == 0 || sPayloadBytes == 0 || wPayloadBytes % rows != 0 ||
                sPayloadBytes % rows != 0 || (bIdx >= 0 && bPayloadBytes % rows != 0)) {
                fprintf(stderr, "[MLX Converter] Error: tensor '%s' payload is empty or not row aligned\n",
                        convTensors[t].name);
                goto fail_quant_rows;
            }
            size_t wRowBytes = (size_t)(wPayloadBytes / rows);
            size_t wRowAllocBytes = (wRowBytes > wRowNeedBytes) ? wRowBytes : wRowNeedBytes;
            size_t sTotalBytes = 0;
            size_t bTotalBytes = 0;
            if (!rudy_ck_mul((size_t)rows, sRowBytes, &sTotalBytes) ||
                sTotalBytes != (size_t)sPayloadBytes) {
                fprintf(stderr, "[MLX Converter] Error: tensor '%s' scale payload does not match its shape\n",
                        convTensors[t].name);
                goto fail_quant_rows;
            }
            if (bIdx >= 0) {
                if (!rudy_ck_mul((size_t)rows, bRowBytes, &bTotalBytes) ||
                    bTotalBytes != (size_t)bPayloadBytes) {
                    fprintf(stderr, "[MLX Converter] Error: tensor '%s' bias payload does not match its shape\n",
                            convTensors[t].name);
                    goto fail_quant_rows;
                }
            }

            FILE* fW = shards.files[convTensors[t].shardIdx];
            FILE* fS = shards.files[rawTensors[sIdx].shardIdx];
            FILE* fB = (bIdx >= 0) ? shards.files[rawTensors[bIdx].shardIdx] : NULL;

            int64_t wBase = shards.baseOffsets[convTensors[t].shardIdx] + (int64_t)convTensors[t].dataOffsetStart;
            int64_t sBase = shards.baseOffsets[rawTensors[sIdx].shardIdx] + (int64_t)rawTensors[sIdx].dataOffsetStart;
            int64_t bBase = (bIdx >= 0) ? shards.baseOffsets[rawTensors[bIdx].shardIdx] + (int64_t)rawTensors[bIdx].dataOffsetStart : 0;

            // Pre-cache scales and biases per layer into contiguous RAM (typically 1-2 MB total).
            // This completely eliminates thousands of interleaved disk seeks across rows and allows pure sequential streaming of weights.
            if (sTotalBytes > 0) {
                sAll = (uint8_t*)malloc(sTotalBytes);
                if (sAll) {
                    FSEEK64(fS, sBase, SEEK_SET);
                    size_t sGot = fread(sAll, 1, sTotalBytes, fS);
                    if (sGot < sTotalBytes) memset(sAll + sGot, 0, sTotalBytes - sGot);
                }
            }
            if (bIdx >= 0 && bTotalBytes > 0) {
                bAll = (uint8_t*)malloc(bTotalBytes);
                if (bAll) {
                    FSEEK64(fB, bBase, SEEK_SET);
                    size_t bGot = fread(bAll, 1, bTotalBytes, fB);
                    if (bGot < bTotalBytes) memset(bAll + bGot, 0, bTotalBytes - bGot);
                }
            }

            /* Zero-filled: when the dequantizer indexes more of the row than the
             * file declares (mismatched packing), the tail stays 0 instead of
             * reading uninitialised heap. */
            wRow = (uint8_t*)rudy_ck_calloc(1, wRowAllocBytes);
            sRow = (!sAll) ? (uint8_t*)malloc(sRowBytes) : NULL;
            bRow = (bIdx >= 0 && !bAll) ? (uint8_t*)malloc(bRowBytes) : NULL;
            size_t rowFp32Bytes = 0;
            size_t rowWorkBytes = 0;
            if (!rudy_ck_mul((size_t)cols, sizeof(float), &rowFp32Bytes) ||
                !rudy_ck_mul((size_t)cols, 2, &rowWorkBytes) ||
                !rudy_ck_add(rowWorkBytes, 8192, &rowWorkBytes)) {
                goto fail_quant_rows;
            }
            rowFp32 = (float*)malloc(rowFp32Bytes);
            rowWork = (uint8_t*)malloc(rowWorkBytes);
            uint16_t* rowHalf = (uint16_t*)rowWork;
            if (!wRow || !rowFp32 || !rowWork || (!sAll && !sRow) || (bIdx >= 0 && !bAll && !bRow)) {
                fprintf(stderr, "[MLX Converter] Error: out of memory in row buffers for tensor '%s'\n",
                        convTensors[t].name);
                goto fail_quant_rows;
            }

            // Seek weights once and read sequentially with maximum disk bandwidth
            FSEEK64(fW, wBase, SEEK_SET);

            for (uint32_t r = 0; r < rows; r++) {
                size_t wGot = fread(wRow, 1, wRowBytes, fW);
                if (wGot < wRowBytes) memset(wRow + wGot, 0, wRowBytes - wGot);

                const uint8_t* sRowPtr = sAll ? (sAll + (r * sRowBytes)) : sRow;
                const uint8_t* bRowPtr = bAll ? (bAll + (r * bRowBytes)) : bRow;

                if (!sAll) {
                    FSEEK64(fS, sBase + (int64_t)(r * sRowBytes), SEEK_SET);
                    size_t sRowGot = fread(sRow, 1, sRowBytes, fS);
                    if (sRowGot < sRowBytes) memset(sRow + sRowGot, 0, sRowBytes - sRowGot);
                }
                if (bRow && !bAll) {
                    FSEEK64(fB, bBase + (int64_t)(r * bRowBytes), SEEK_SET);
                    size_t bRowGot = fread(bRow, 1, bRowBytes, fB);
                    if (bRowGot < bRowBytes) memset(bRow + bRowGot, 0, bRowBytes - bRowGot);
                }

                mlxDequantRowAffine(wRow, rowFp32, cols, sRowPtr, bRowPtr, wDType, sDType, bDType, quantBits, gSize);

                if (tFlags & RMDL_FLAG_FP32) {
                    fwrite(rowFp32, sizeof(float), cols, fOut);
                } else if (tFlags & (RMDL_FLAG_FP16 | RMDL_FLAG_BF16)) {
                    for (uint32_t k = 0; k < cols; k++) {
                        rowHalf[k] = (tFlags & RMDL_FLAG_FP16) ? rmdlFloatToFp16(rowFp32[k]) : rmdlFloatToBf16(rowFp32[k]);
                    }
                    fwrite(rowHalf, sizeof(uint16_t), cols, fOut);
                } else if (rmdlIsBlockQuantized(tFlags)) {
                    int bSize = rmdlBlockSize(tFlags);
                    size_t bBytesOut = rmdlBlockBytes(tFlags);
                    int64_t numBlocks = (cols + (uint64_t)bSize - 1) / (uint64_t)bSize;
                    /* rowWork holds cols*2+8192 bytes: enough for any 32-element
                     * block layout (<= ~1.1 bytes/element) and for FP16. */
                    quantizeRowBlock(tFlags, rowFp32, rowWork, cols);
                    fwrite(rowWork, bBytesOut, (size_t)numBlocks, fOut);
                } else {
                    fwrite(rowFp32, sizeof(float), cols, fOut);
                }
            }

            if (sAll) free(sAll);
            if (bAll) free(bAll);
            free(wRow);
            if (sRow) free(sRow);
            if (bRow) free(bRow);
            free(rowFp32);
            free(rowWork);
            continue;

        fail_quant_rows:
            if (sAll) free(sAll);
            if (bAll) free(bAll);
            if (wRow) free(wRow);
            if (sRow) free(sRow);
            if (bRow) free(bRow);
            if (rowFp32) free(rowFp32);
            if (rowWork) free(rowWork);
            goto fail_io;
        } else {
            // Unquantized raw tensor (F16, BF16, F32, etc.) streaming in constant-memory chunks
            FILE* fRaw = shards.files[convTensors[t].shardIdx];
            int64_t tensorBase = shards.baseOffsets[convTensors[t].shardIdx] + (int64_t)convTensors[t].dataOffsetStart;
            MlxDType rawDType = mlxParseDType(convTensors[t].dtype);
            size_t elemBytes = (rawDType == MLX_DTYPE_F32 || rawDType == MLX_DTYPE_I32) ? 4 :
                               (rawDType == MLX_DTYPE_U8 || rawDType == MLX_DTYPE_I8) ? 1 : 2;

            uint8_t* rawChunkBuf = (uint8_t*)malloc(kChunkElems * elemBytes);
            if (!rawChunkBuf) {
                fprintf(stderr, "[MLX Converter] Error: out of memory allocating chunk buffer\n");
                goto fail_io;
            }
            uint64_t processed = 0;
            FSEEK64(fRaw, tensorBase, SEEK_SET);

            while (processed < elems) {
                uint64_t chunk = elems - processed;
                if (chunk > kChunkElems) chunk = kChunkElems;

                size_t rawGot = fread(rawChunkBuf, elemBytes, (size_t)chunk, fRaw);
                if (rawGot < (size_t)chunk)
                    memset(rawChunkBuf + rawGot * elemBytes, 0, ((size_t)chunk - rawGot) * elemBytes);

                for (uint64_t k = 0; k < chunk; k++) {
                    fp32Buf[k] = mlxDecodeFloatFast(rawChunkBuf, rawDType, (size_t)k);
                }

                if (tFlags & RMDL_FLAG_FP32) {
                    fwrite(fp32Buf, sizeof(float), (size_t)chunk, fOut);
                } else if (tFlags & (RMDL_FLAG_FP16 | RMDL_FLAG_BF16)) {
                    for (uint64_t k = 0; k < chunk; k++) {
                        halfBuf[k] = (tFlags & RMDL_FLAG_FP16) ? rmdlFloatToFp16(fp32Buf[k]) : rmdlFloatToBf16(fp32Buf[k]);
                    }
                    fwrite(halfBuf, sizeof(uint16_t), (size_t)chunk, fOut);
                } else if (rmdlIsBlockQuantized(tFlags)) {
                    int bSize = rmdlBlockSize(tFlags);
                    size_t bBytesOut = rmdlBlockBytes(tFlags);
                    int64_t numBlocks = (chunk + (uint64_t)bSize - 1) / (uint64_t)bSize;
                    quantizeRowBlock(tFlags, fp32Buf, writeBuf, chunk);
                    fwrite(writeBuf, bBytesOut, (size_t)numBlocks, fOut);
                } else {
                    fwrite(fp32Buf, sizeof(float), (size_t)chunk, fOut);
                }
                processed += chunk;
            }
            free(rawChunkBuf);
        }
    }

    fwrite(RMDL_TRAILER, 1, 4, fOut);

    int64_t outBytes = FTELL64(fOut);
    fclose(fOut);

    for (int s = 0; s < shards.count; s++) {
        if (shards.files[s]) fclose(shards.files[s]);
    }

    free(fp32Buf);
    free(writeBuf);
    free(convTensors);
    free(rawTensors);

    if (stats) {
        strncpy(stats->architecture, arch, sizeof(stats->architecture) - 1);
        stats->version = 1;
        stats->totalLayers = blockCount;
        stats->convertedLayers = blockCount;
        stats->totalTensors = (uint32_t)rawCount;
        stats->convertedTensors = convertedTensors;
        stats->totalParameters = totalParams;
        stats->inputBytes = totalInputBytes;
        stats->outputBytes = (uint64_t)outBytes;
        stats->vocabSize = vocabSize;
        stats->embeddingDim = embeddingLength;
        stats->contextLength = 4096;
        stats->headCount = headCount;
        stats->durationMs = ((double)(clock() - cStart) / CLOCKS_PER_SEC) * 1000.0;
        stats->isQuantized = hasMlxQuant;
        stats->quantBits = hasMlxQuant ? quantBits : 0;
        stats->groupSize = groupSize;
    }
    return true;

fail_io:
    if (fOut) {
        fclose(fOut);
        remove(rmdlPath); /* never leave a half-written model behind */
    }
    for (int s = 0; s < shards.count; s++) if (shards.files[s]) fclose(shards.files[s]);
    free(fp32Buf);
    free(writeBuf);
fail_conv_tensors:
    free(convTensors);
fail_raw_tensors:
    free(rawTensors);
    return false;
}

Value mlxToRmdlNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[0]) || !IS_STRING(args[1])) {
        runtimeError("mlx.to_rmdl(input_path, output_path, [precision, max_layers]) requires input and output paths.");
        return NONE_VAL;
    }
    const char* inPath = AS_CSTRING(args[0]);
    const char* outPath = AS_CSTRING(args[1]);
    const char* prec = (argCount >= 3 && IS_STRING(args[2])) ? AS_CSTRING(args[2]) : "q4_k_m";
    int maxLayers = (argCount >= 4 && IS_INT(args[3])) ? (int)AS_INT(args[3]) : 0;

    MlxConvertStats st;
    memset(&st, 0, sizeof(st));
    bool ok = convertMlxToRmdl(inPath, outPath, prec, maxLayers, &st);
    if (!ok) return NONE_VAL;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "status", OBJ_VAL(copyCString("ok")));
    dictSetByCString(d, "architecture", OBJ_VAL(copyCString(st.architecture)));
    dictSet(d, OBJ_VAL(copyCString("total_layers")), INT_VAL(st.totalLayers));
    dictSet(d, OBJ_VAL(copyCString("total_tensors")), INT_VAL(st.convertedTensors));
    dictSet(d, OBJ_VAL(copyCString("total_parameters")), FLOAT_VAL((double)st.totalParameters));
    dictSet(d, OBJ_VAL(copyCString("vocab_size")), INT_VAL(st.vocabSize));
    dictSet(d, OBJ_VAL(copyCString("embedding_dim")), INT_VAL(st.embeddingDim));
    dictSet(d, OBJ_VAL(copyCString("head_count")), INT_VAL(st.headCount));
    dictSet(d, OBJ_VAL(copyCString("input_bytes")), FLOAT_VAL((double)st.inputBytes));
    dictSet(d, OBJ_VAL(copyCString("output_bytes")), FLOAT_VAL((double)st.outputBytes));
    dictSet(d, OBJ_VAL(copyCString("duration_ms")), FLOAT_VAL(st.durationMs));
    dictSet(d, OBJ_VAL(copyCString("is_quantized")), BOOL_VAL(st.isQuantized));
    dictSet(d, OBJ_VAL(copyCString("quant_bits")), INT_VAL(st.quantBits));
    dictSet(d, OBJ_VAL(copyCString("group_size")), INT_VAL(st.groupSize));
    return pop();
}

Value safetensorsToRmdlNative(int argCount, Value* args) {
    return mlxToRmdlNative(argCount, args);
}

Value mlxLoadNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("mlx.load(path, [precision, gpu=True]) requires a string path.");
        return NONE_VAL;
    }
    const char* inPath = AS_CSTRING(args[0]);
    const char* prec = "q4_k_m";
    if (argCount >= 2 && IS_STRING(args[1])) {
        prec = AS_CSTRING(args[1]);
    }

    /* Reserve a fresh, exclusive temp file next to the target instead of guessing
     * a predictable "<path>.tmp_mlx_<clock>_<rand>.rmdl" name that an existing
     * file or symlink could capture. */
    char tmpRmdl[512];
    if (!rudyReserveTempPathBeside(inPath, "tmp_mlx", ".rmdl", tmpRmdl, sizeof(tmpRmdl))) {
        runtimeError("Failed to reserve a temporary RMDL file next to '%s'", inPath);
        return NONE_VAL;
    }

    MlxConvertStats st;
    memset(&st, 0, sizeof(st));
    if (!convertMlxToRmdl(inPath, tmpRmdl, prec, 0, &st)) {
        remove(tmpRmdl);
        runtimeError("Failed to load Apple MLX model from '%s'", inPath);
        return NONE_VAL;
    }

    Value model = rmdlLoadModel(tmpRmdl);
    remove(tmpRmdl);

    if (IS_DICT(model) && argCount >= 2) {
        ObjDict* dict = AS_DICT(model);
        Value lastArg = args[argCount - 1];
        if (IS_BOOL(lastArg)) {
            dictSetByCString(dict, "use_gpu", lastArg);
        } else if (IS_DICT(lastArg)) {
            ObjDict* opt = AS_DICT(lastArg);
            Value v;
            if (dictGetByCString(opt, "gpu", &v)) dictSetByCString(dict, "use_gpu", v);
            if (dictGetByCString(opt, "use_gpu", &v)) dictSetByCString(dict, "use_gpu", v);
        }
    }
    return model;
}

int handleMlxToRmdlCommand(int argc, const char** argv) {
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            argc = 2;
            break;
        }
    }

    if (argc < 3) {
        printf("Usage: rudy mlx-to-rmdl <input.safetensors|model_dir> -o <output.rmdl> [options]\n"
               "       rudy safetensors-to-rmdl <input.safetensors|model_dir> -o <output.rmdl> [options]\n\n"
               "High-Performance Apple MLX SafeTensors to Native Rudy Binary Model (.rmdl) Converter.\n\n"
               "Options:\n"
               "  -o, --output FILE    Output .rmdl file path (required)\n"
               "  -q, --quant TYPE     Quantization precision: q4_k_m (k_m) [default], bit1, ternary, int2..int8, q8_0, q4_0, fp16, bf16, fp32\n"
               "  -l, --layers N       Convert first N layers (default: 0 = all layers; aliases: --max-layers, -n)\n"
               "  --opt-noise          Enable noise reduction (preserves sensitive embeddings & norms at INT8/FP16)\n"
               "  --preserve-sensitive Keep embeddings, lm_head, and norm layers at INT8/FP16\n"
               "  --topic-index        Enable semantic topic/category indexing & Sparse FFN partition\n"
               "  --cerebellum         Enable cerebellar micro-router low-rank dynamic block gating\n"
               "  --gate-rank R        Cerebellar bottleneck rank (default: 16)\n"
               "  --num-topics N       Number of semantic topic categories (default: 8, max: 16)\n"
               "  --core-ratio R       Universal core neuron ratio (default: 0.25)\n"
               "  --top-k K            Active specialist topics count (default: 2)\n"
               "  --threshold T        Topic activation affinity threshold (default: 0.05)\n"
               "  -v, --verbose        Show detailed tensor conversion progress\n"
               "  -h, --help           Show this help message\n");
        return 0;
    }

    const char* inputPath = argv[2];
    const char* outputPath = NULL;
    const char* precision = "q4_k_m";
    int maxLayers = 0;
    bool optNoiseCli = false;
    bool topicIndexCli = false;
    bool cerebellumCli = false;
    int gateRankCli = RMDL_CEREBELLUM_DEFAULT_RANK;
    int numTopicsCli = 8, topKCli = 0;
    float coreRatioCli = 0.0f, thresholdCli = 0.05f;

    /* NOTE: argv[2] is ALWAYS the input path, so scanning starts at i = 3.
     * Starting at i = 2 previously turned the input path into the default
     * output path and destroyed the source model. */
    for (int i = 3; i < argc; i++) {
        if ((strcmp(argv[i], "-o") == 0 || strcmp(argv[i], "--output") == 0) && i + 1 < argc) outputPath = argv[++i];
        else if ((strcmp(argv[i], "-q") == 0 || strcmp(argv[i], "--quant") == 0) && i + 1 < argc) precision = argv[++i];
        else if ((strcmp(argv[i], "-l") == 0 || strcmp(argv[i], "--layers") == 0 ||
                  strcmp(argv[i], "--max-layers") == 0 || strcmp(argv[i], "--num-layers") == 0 ||
                  strcmp(argv[i], "-n") == 0) && i + 1 < argc) maxLayers = atoi(argv[++i]);
        else if (strcmp(argv[i], "--opt-noise") == 0 || strcmp(argv[i], "--preserve-sensitive") == 0) optNoiseCli = true;
        else if (strcmp(argv[i], "--topic-index") == 0 || strcmp(argv[i], "--enable-topic-index") == 0) topicIndexCli = true;
        else if (strcmp(argv[i], "--cerebellum") == 0 || strcmp(argv[i], "--micro-router") == 0) cerebellumCli = true;
        else if (strcmp(argv[i], "--gate-rank") == 0 && i + 1 < argc) gateRankCli = atoi(argv[++i]);
        else if (strcmp(argv[i], "--num-topics") == 0 && i + 1 < argc) numTopicsCli = atoi(argv[++i]);
        else if (strcmp(argv[i], "--core-ratio") == 0 && i + 1 < argc) coreRatioCli = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) topKCli = atoi(argv[++i]);
        else if (strcmp(argv[i], "--threshold") == 0 && i + 1 < argc) thresholdCli = (float)atof(argv[++i]);
        else if (argv[i][0] == '-') fprintf(stderr, "[WARN] Unrecognized option '%s' ignored. Run 'rudy mlx-to-rmdl --help' for valid flags.\n", argv[i]);
        else if (outputPath == NULL) {
            bool numericOnly = true;
            for (const char* p = argv[i]; *p; p++) {
                if (*p < '0' || *p > '9') { numericOnly = false; break; }
            }
            if (numericOnly) fprintf(stderr, "[WARN] Refusing numeric-only argument '%s' as output path; use -o <file.rmdl>.\n", argv[i]);
            else outputPath = argv[i];
        }
        else fprintf(stderr, "[WARN] Unexpected argument '%s' ignored (output already set to '%s').\n", argv[i], outputPath);
    }

    char defaultOut[512];
    if (!outputPath) {
        snprintf(defaultOut, sizeof(defaultOut), "%s.rmdl", inputPath);
        outputPath = defaultOut;
    }

    /* Data-loss guard: never write the converted model over its own source. */
    if (strcmp(inputPath, outputPath) == 0) {
        fprintf(stderr, "[ERROR] Refusing to overwrite the input model '%s'. Pass a distinct output path via -o <file.rmdl>.\n", inputPath);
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
    precision = fullPrecision;

    printf("======================================================================\n"
           "     Rudy AI — Apple MLX / SafeTensors to Native .rmdl Converter      \n"
           "======================================================================\n"
           "  Input Source     : %s\n  Target RMDL File : %s\n  Precision Format : %s\n",
           inputPath, outputPath, precision);
    if (optNoiseCli) printf("  Noise Reduction  : ENABLED (Sensitive Layer Protection Active)\n");
    if (topicIndexCli) printf("  Topic Indexing   : STAGED (%d categories, %.0f%% universal core, Sparse FFN - router UNTRAINED, dense fallback until calibrated)\n", numTopicsCli, coreRatioCli * 100.0f);
    if (cerebellumCli) printf("  Cerebellum Gate  : STAGED (Rank %d, block gating - router UNTRAINED, dense fallback until calibrated)\n", gateRankCli);
    if (maxLayers > 0) printf("  Layers Limit     : %d layers\n", maxLayers);
    printf("----------------------------------------------------------------------\n"
           "Streaming shards, dequantizing MLX affine rows in constant memory...\n");

    MlxConvertStats st;
    memset(&st, 0, sizeof(st));
    bool ok = convertMlxToRmdl(inputPath, outputPath, precision, maxLayers, &st);
    if (!ok) {
        fprintf(stderr, "\n[FAIL] MLX SafeTensors to RMDL conversion failed!\n");
        return 1;
    }

    double ratio = (st.inputBytes > 0) ? (1.0 - (double)st.outputBytes / (double)st.inputBytes) * 100.0 : 0.0;
    printf("\n[✓] CONVERSION SUCCESSFUL:\n"
           "  * Architecture       : %s (MLX SafeTensors -> RMDL v%u)\n"
           "  * MLX Model Mode     : %s\n",
           st.architecture, st.version,
           st.isQuantized ? "MLX Quantized (Affine Packed U32 + Scales/Biases)" : "Unquantized SafeTensors");
    if (st.isQuantized) printf("  * Source Quant Bits  : %d-bit (group_size=%d)\n", st.quantBits, st.groupSize);
    printf("  * Transformer Layers : %u layers\n"
           "  * Converted Tensors  : %u / %u tensors\n"
           "  * Total Parameters   : %.2f Million (%.0f total elements)\n"
           "  * Vocabulary Size    : %u tokens\n"
           "  * Embedding Dim      : %u\n"
           "  * Attention Heads    : %u heads\n"
           "  * Input File Size    : %.2f MB (%llu bytes)\n"
           "  * Output RMDL Size   : %.2f MB (%llu bytes)\n"
           "  * Size Compression   : %.2f%% reduction\n"
           "  * Conversion Time    : %.2f ms (%.2f seconds)\n"
           "======================================================================\n",
           st.convertedLayers, st.convertedTensors, st.totalTensors,
           (double)st.totalParameters / 1e6, (double)st.totalParameters,
           st.vocabSize, st.embeddingDim, st.headCount,
           (double)st.inputBytes / (1024.0 * 1024.0), (unsigned long long)st.inputBytes,
           (double)st.outputBytes / (1024.0 * 1024.0), (unsigned long long)st.outputBytes,
           ratio, st.durationMs, st.durationMs / 1000.0);
    return 0;
}
