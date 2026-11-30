#include "rudy/ai/ai_gguf_converter.h"
#include "rudy/ai/ai_model_format.h"
#include "rudy/ai/ai_quant_pack.h"
#include "rudy/ai/ai_rmdl_gemv.h"
#include "rudy/ai/ai_rmdl_topic_index.h"
#include "rudy/ai/ai_rmdl_vocab.h"
#include "rudy/ai/ai_rmdl_prune.h"
#include "rudy/ai/ai_rmdl_lowrank.h"
#include "rudy/ai/gguf.h"
#include "rudy/ai/gguf_dequant.h"
#include "rudy/core/memory.h"
#include "rudy/core/safe_arith.h"
#include "rudy/core/tempfile.h"
#include "rudy/runtime/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#if ((defined(__AVX2__) || defined(__AVX__)) || (defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))))
#include <immintrin.h>
#define RUDY_HAS_AVX2 1
#endif

#ifdef _WIN32
#define FSEEK64 _fseeki64
#define FTELL64 _ftelli64
#else
#define FSEEK64 fseeko
#define FTELL64 ftello
#endif

// Serialized layer and tensor descriptor structures matching ai_model_format.c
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
} GgufSerializedLayer;

typedef struct {
    char name[128];
    uint32_t ndim;
    uint64_t shape[8];
    uint64_t totalElements;
    uint32_t ggufType;
    uint64_t ggufOffset;
    uint64_t rmdlOffset;
} GgufInternalTensor;

/* The hostile-header regression fixtures and the RMDL writer both assume these
 * layouts; pin them so a future field addition cannot silently break the
 * size caps that guard them. */
#if defined(__cplusplus) || (defined(_MSC_VER) && _MSC_VER >= 1920)
#define RUDY_GGUF_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#else
#define RUDY_GGUF_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#endif
/* These pins assume the 64-bit data model the conversion constants were
 * measured on; a hypothetical 32-bit build shrinks both descriptors (224/116)
 * and would fail them for layout reasons unrelated to the conversion. */
#if defined(_WIN64) || defined(__LP64__) || defined(_LP64)
RUDY_GGUF_STATIC_ASSERT(sizeof(GgufInternalTensor) == 232, "GgufInternalTensor layout changed");
RUDY_GGUF_STATIC_ASSERT(sizeof(GgufSerializedLayer) == 120, "GgufSerializedLayer layout changed");
#endif


/* Task 53: resolve a tensor table index by exact name (-1 when absent). */
static int32_t ggufFindTensorIdx(const GgufInternalTensor* tensors, uint32_t count,
                                 const char* name) {
    for (uint32_t t = 0; t < count; t++) {
        if (strcmp(tensors[t].name, name) == 0) return (int32_t)t;
    }
    return -1;
}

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
 * inject metadata. source_gguf carries the input path, architecture comes from
 * the GGUF file and kv_quant/teacher from the precision tag, so each is copied
 * through this filter before formatting. Ordinary values contain none of those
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


static inline void rmdlProcessTensorTransform(float* buf, uint64_t count, const GgufInternalTensor* t, float pruneRatio, int lowRankDim) {
    if (pruneRatio > 0.0f && strstr(t->name, "weight") && !strstr(t->name, "norm")) {
        rmdlApplyMagnitudePruning(buf, (size_t)count, pruneRatio, NULL);
    }
    if (lowRankDim > 0 && t->ndim == 2 && count == t->totalElements && strstr(t->name, "weight") && !strstr(t->name, "norm") && !strstr(t->name, "embd")) {
        int rows = (int)t->shape[0];
        int cols = (int)t->shape[1];
        if (rows > 0 && cols > 0 && (size_t)rows * (size_t)cols == (size_t)count) {
            rmdlApplyLowRankCompression(buf, rows, cols, lowRankDim, NULL);
        }
    }
}

bool convertGgufToRmdl(const char* ggufPath, const char* rmdlPath, const char* precision, int maxLayers, GgufConvertStats* stats) {
    if (!ggufPath || !rmdlPath) return false;
    clock_t cStart = clock();

    FILE* fIn = fopen(ggufPath, "rb");
    if (!fIn) {
        fprintf(stderr, "[GGUF Converter] Error: Failed to open GGUF source '%s'\n", ggufPath);
        return false;
    }
#define GGUF_STREAM_IO_BUF (2 * 1024 * 1024)
    char* inStreamBuf = (char*)malloc(GGUF_STREAM_IO_BUF);
    if (inStreamBuf) setvbuf(fIn, inStreamBuf, _IOFBF, GGUF_STREAM_IO_BUF);

    /* Size is measured once, up front: header counts are validated against it
     * (FIX-01) and every tensor payload is range-checked against it before a
     * single byte is read (VAL-03). Negative means "not seekable" (pipe), in
     * which case the count caps alone apply. */
    int64_t fileSize = -1;
    {
        int64_t savedPos = FTELL64(fIn);
        if (savedPos >= 0 && FSEEK64(fIn, 0, SEEK_END) == 0) {
            fileSize = FTELL64(fIn);
            if (fileSize < 0) fileSize = -1;
            FSEEK64(fIn, savedPos, SEEK_SET);
        }
    }

    uint32_t magic = 0, version = 0;
    uint64_t tensorCount = 0, metadataCount = 0;

    if (fread(&magic, sizeof(uint32_t), 1, fIn) != 1 || magic != GGUF_MAGIC) {
        fprintf(stderr, "[GGUF Converter] Error: '%s' is not a valid GGUF file (bad magic 0x%08X)\n", ggufPath, magic);
        if (inStreamBuf) free(inStreamBuf);
        fclose(fIn);
        return false;
    }
    if (fread(&version, sizeof(uint32_t), 1, fIn) != 1 ||
        fread(&tensorCount, sizeof(uint64_t), 1, fIn) != 1 ||
        fread(&metadataCount, sizeof(uint64_t), 1, fIn) != 1) {
        fclose(fIn);
        if (inStreamBuf) free(inStreamBuf);
        return false;
    }

    /* FIX-01: tensorCount sizes a heap table and bounds the descriptor loop.
     * Reject a count that cannot possibly be backed by this file, or that would
     * overflow the table size, BEFORE multiplying. A truncated/forged header
     * must fail here, not scribble past the end of the table below.
     *
     * The per-descriptor floor is the smallest on-disk encoding possible
     * (8-byte name length + 4-byte rank + 4-byte type + 8-byte offset), not
     * sizeof(GgufInternalTensor): the in-memory struct is larger than the file
     * record, so using it here would reject legitimately tiny models. */
    const uint64_t kMinGgufTensorRecord = 24;
    if (metadataCount > 10000000ULL || tensorCount == 0 ||
        tensorCount > 10000000ULL ||
        tensorCount > (uint64_t)(SIZE_MAX / sizeof(GgufInternalTensor)) ||
        (fileSize > 0 && tensorCount > (uint64_t)fileSize / kMinGgufTensorRecord)) {
        fprintf(stderr,
                "[GGUF Converter] Error: implausible GGUF header in '%s' "
                "(tensor_count=%llu, metadata_count=%llu, file_size=%lld)\n",
                ggufPath, (unsigned long long)tensorCount,
                (unsigned long long)metadataCount, (long long)fileSize);
        fclose(fIn);
        if (inStreamBuf) free(inStreamBuf);
        return false;
    }
    const uint64_t tensorCapacity = tensorCount;

    // Extracted architecture metadata
    char arch[64] = "transformer";
    uint32_t blockCount = 24;
    uint32_t contextLength = 4096;
    uint32_t embeddingLength = 896;
    uint32_t headCount = 14;
    uint32_t vocabSize = 32000;
    uint32_t alignment = 32;

    // Parse metadata KV pairs
    for (uint64_t i = 0; i < metadataCount; i++) {
        uint64_t klen = 0;
        if (fread(&klen, sizeof(uint64_t), 1, fIn) != 1 || klen > 256) break;
        char keyBuf[257];
        if (fread(keyBuf, 1, (size_t)klen, fIn) != (size_t)klen) break;
        keyBuf[klen] = '\0';

        uint32_t vtype = 0;
        if (fread(&vtype, sizeof(uint32_t), 1, fIn) != 1) break;

        if (vtype == 8) { // string
            uint64_t slen = 0;
            if (fread(&slen, sizeof(uint64_t), 1, fIn) != 1) break;
            char sbuf[256];
            size_t toRead = (slen < 255) ? (size_t)slen : 255;
            if (fread(sbuf, 1, toRead, fIn) != toRead) break;
            sbuf[toRead] = '\0';
            if (slen > toRead) FSEEK64(fIn, (int64_t)(slen - toRead), SEEK_CUR);
            if (strcmp(keyBuf, "general.architecture") == 0) {
                strncpy(arch, sbuf, sizeof(arch) - 1);
            }
        } else if (vtype == 4 || vtype == 5) { // u32 / i32
            uint32_t uval = 0;
            if (fread(&uval, sizeof(uint32_t), 1, fIn) != 1) break;
            if (strstr(keyBuf, "block_count")) blockCount = uval;
            else if (strstr(keyBuf, "context_length")) contextLength = uval;
            else if (strstr(keyBuf, "embedding_length")) embeddingLength = uval;
            else if (strstr(keyBuf, "head_count") && !strstr(keyBuf, "kv")) headCount = uval;
            else if (strcmp(keyBuf, "general.alignment") == 0) alignment = uval;
        } else if (vtype == 10 || vtype == 11) { // u64 / i64
            uint64_t u64val = 0;
            if (fread(&u64val, sizeof(uint64_t), 1, fIn) != 1) break;
            if (strstr(keyBuf, "block_count")) blockCount = (uint32_t)u64val;
            else if (strstr(keyBuf, "context_length")) contextLength = (uint32_t)u64val;
            else if (strstr(keyBuf, "embedding_length")) embeddingLength = (uint32_t)u64val;
            else if (strstr(keyBuf, "head_count") && !strstr(keyBuf, "kv")) headCount = (uint32_t)u64val;
        } else if (vtype == 6) { // f32
            float fval = 0.0f;
            if (fread(&fval, sizeof(float), 1, fIn) != 1) break;
        } else if (vtype == 7) { // bool
            uint8_t bval = 0;
            if (fread(&bval, 1, 1, fIn) != 1) break;
        } else if (vtype == 9) { // array
            uint32_t etype = 0;
            uint64_t alen = 0;
            if (fread(&etype, sizeof(uint32_t), 1, fIn) != 1 ||
                fread(&alen, sizeof(uint64_t), 1, fIn) != 1) break;
            if (strcmp(keyBuf, "tokenizer.ggml.tokens") == 0) {
                vocabSize = (uint32_t)alen;
            }
            if (etype == 8) {
                for (uint64_t a = 0; a < alen; a++) { uint64_t sl = 0; if (fread(&sl, 8, 1, fIn) != 1) break; FSEEK64(fIn, (int64_t)sl, SEEK_CUR); }
            } else if (etype == 4 || etype == 5 || etype == 6) { FSEEK64(fIn, (int64_t)(alen * 4), SEEK_CUR);
            } else if (etype == 10 || etype == 11 || etype == 12) { FSEEK64(fIn, (int64_t)(alen * 8), SEEK_CUR);
            } else if (etype == 0 || etype == 1 || etype == 7) { FSEEK64(fIn, (int64_t)alen, SEEK_CUR);
            } else if (etype == 2 || etype == 3) { FSEEK64(fIn, (int64_t)(alen * 2), SEEK_CUR); }
        } else {
            FSEEK64(fIn, 4, SEEK_CUR);
        }
    }

    /* FIX-02: blockCount comes from metadata (u32, or a truncated u64). Both
     * "blockCount + 2" below and the layer table sizing depend on it, so an
     * absurd value must be refused here instead of wrapping the +2 into a
     * one-element table that the write loops then overrun. */
    if (blockCount > 4096u || blockCount > UINT32_MAX - 2u) {
        fprintf(stderr, "[GGUF Converter] Error: implausible block_count %u in '%s' (max 4096)\n",
                blockCount, ggufPath);
        fclose(fIn);
        if (inStreamBuf) free(inStreamBuf);
        return false;
    }

    uint32_t originalBlockCount = blockCount;

    int keptLayerMap[1024];
    memset(keptLayerMap, -1, sizeof(keptLayerMap));
    bool doPrune = (maxLayers > 0 && (uint32_t)maxLayers < blockCount);
    if (doPrune) {
        for (int k = 0; k < maxLayers; k++) {
            int origIdx = (maxLayers > 1)
                ? (int)(((int64_t)k * (originalBlockCount - 1) + (maxLayers - 1) / 2) / (maxLayers - 1))
                : 0;
            if (origIdx >= 0 && origIdx < (int)originalBlockCount && origIdx < 1024) {
                keptLayerMap[origIdx] = k;
            }
        }
        blockCount = (uint32_t)maxLayers;
    }

    // Read tensor infos
    GgufInternalTensor* tensors = (GgufInternalTensor*)calloc((size_t)tensorCapacity, sizeof(GgufInternalTensor));
    if (!tensors) {
        fclose(fIn);
        if (inStreamBuf) free(inStreamBuf);
        return false;
    }

    uint32_t convertedTensors = 0;
    uint64_t totalParams = 0;
    uint64_t currentRmdlOffset = 0;
    bool tensorDimsRejected = false;

    for (uint64_t t = 0; t < tensorCapacity && convertedTensors < (uint32_t)tensorCapacity; t++) {
        uint64_t nlen = 0;
        if (fread(&nlen, sizeof(uint64_t), 1, fIn) != 1) break;
        char nameBuf[128];
        size_t toRead = (nlen < 127) ? (size_t)nlen : 127;
        if (fread(nameBuf, 1, toRead, fIn) != toRead) break;
        nameBuf[toRead] = '\0';
        if (nlen > toRead) FSEEK64(fIn, (int64_t)(nlen - toRead), SEEK_CUR);

        uint32_t ndims = 0;
        if (fread(&ndims, sizeof(uint32_t), 1, fIn) != 1) break;
        /* The RMDL tensor descriptor stores at most eight shape words. Folding a
         * higher rank into the element count would emit a container whose
         * declared element count no longer matches its shape, which the strict
         * loader rejects; refuse the tensor here instead. */
        if (ndims > 8) {
            fprintf(stderr,
                    "[GGUF Converter] Error: tensor '%s' declares %u dimensions (max 8) in '%s'\n",
                    nameBuf, ndims, ggufPath);
            tensorDimsRejected = true;
            break;
        }
        uint64_t dims[8] = {1, 1, 1, 1, 1, 1, 1, 1};
        uint64_t elems = 1;
        /* A forged rank/dims record must not wrap the element product: the
         * wrapped value then sizes payload reads and the descriptor table. */
        bool elemsOverflow = false;
        for (uint32_t d = 0; d < ndims && d < 8; d++) {
            if (fread(&dims[d], sizeof(uint64_t), 1, fIn) != 1) break;
            if (!rudy_ck_mul_u64(elems, dims[d], &elems)) { elemsOverflow = true; break; }
        }
        for (uint32_t d = 8; d < ndims && !elemsOverflow; d++) {
            uint64_t dummy = 0;
            if (fread(&dummy, sizeof(uint64_t), 1, fIn) != 1) break;
            if (!rudy_ck_mul_u64(elems, dummy, &elems)) { elemsOverflow = true; break; }
        }
        if (elemsOverflow) {
            fprintf(stderr,
                    "[GGUF Converter] Error: tensor '%s' element count overflows 64 bits in '%s'\n",
                    nameBuf, ggufPath);
            tensorDimsRejected = true;
            break;
        }

        uint32_t ttype = 0;
        uint64_t toffset = 0;
        if (fread(&ttype, sizeof(uint32_t), 1, fIn) != 1 ||
            fread(&toffset, sizeof(uint64_t), 1, fIn) != 1) break;

        // Uniform Stride Middle-Layer Pruning with sequential layer re-indexing
        if (doPrune && strstr(nameBuf, "blk.")) {
            int layerIdx = -1;
            if (sscanf(nameBuf, "blk.%d.", &layerIdx) == 1) {
                if (layerIdx < 0 || layerIdx >= (int)originalBlockCount || layerIdx >= 1024 || keptLayerMap[layerIdx] < 0) {
                    continue; // Layer pruned
                }
                int newIdx = keptLayerMap[layerIdx];
                const char* dot1 = strchr(nameBuf, '.');
                const char* dot2 = dot1 ? strchr(dot1 + 1, '.') : NULL;
                if (dot2) {
                    char renamed[128];
                    snprintf(renamed, sizeof(renamed), "blk.%d%s", newIdx, dot2);
                    strncpy(nameBuf, renamed, sizeof(nameBuf) - 1);
                    nameBuf[sizeof(nameBuf) - 1] = '\0';
                }
            }
        }

        GgufInternalTensor* cur = &tensors[convertedTensors];
        strncpy(cur->name, nameBuf, sizeof(cur->name) - 1);
        cur->name[sizeof(cur->name) - 1] = '\0';
        cur->ndim = (ndims > 8) ? 8 : ndims;
        for (int d = 0; d < 8; d++) cur->shape[d] = dims[d];
        cur->totalElements = elems;
        cur->ggufType = ttype;
        cur->ggufOffset = toffset;
        cur->rmdlOffset = currentRmdlOffset;

        currentRmdlOffset += elems;
        totalParams += elems;
        convertedTensors++;
    }

    if (tensorDimsRejected) {
        /* Do not emit a partially described model: the element count of at
         * least one tensor cannot be represented in 64 bits. */
        free(tensors);
        fclose(fIn);
        if (inStreamBuf) free(inStreamBuf);
        return false;
    }

    // Align to binary tensor payload
    int64_t curFilePos = FTELL64(fIn);
    int64_t tensorDataOffset = (curFilePos + alignment - 1) & ~((int64_t)alignment - 1);

    // Resolve target RMDL quantization flags
    uint32_t rmdlFlags = rmdlStringToFlag(precision);
    /* Raw single-scale INT2/INT3/INT4 collapse real weights into garbage (see
     * rmdlExportModelEx). Serve every 2/3/4-bit request via the block-scaled,
     * fidelity-preserving GGML-parity codecs instead. */
    {
        uint32_t cleanR = rmdlFlags & ~RMDL_FLAG_OPTIMIZED_MASK;
        uint32_t optR = rmdlFlags & RMDL_FLAG_OPTIMIZED_MASK;
        if ((cleanR & RMDL_FLAG_INT4) && !(cleanR & RMDL_FLAG_Q4_0)) rmdlFlags = optR | RMDL_FLAG_Q4_0;
        else if ((cleanR & RMDL_FLAG_INT3) && !(cleanR & RMDL_FLAG_Q3_0)) rmdlFlags = optR | RMDL_FLAG_Q3_0;
        else if ((cleanR & RMDL_FLAG_INT2) && !(cleanR & RMDL_FLAG_Q2_0)) rmdlFlags = optR | RMDL_FLAG_Q2_0;
    }
    bool optNoise = false;
    uint32_t cleanBase = rmdlFlags & ~RMDL_FLAG_OPTIMIZED_MASK;
    bool isSub8Bit = (cleanBase & (RMDL_FLAG_Q4_0 | RMDL_FLAG_Q3_0 | RMDL_FLAG_Q2_0 |
                                   RMDL_FLAG_Q1_58_0 | RMDL_FLAG_Q1_0 | RMDL_FLAG_Q05_0 |
                                   RMDL_FLAG_Q025_0 | RMDL_FLAG_INT4 | RMDL_FLAG_INT3 |
                                   RMDL_FLAG_INT2 | RMDL_FLAG_BIT1 | RMDL_FLAG_BIT05 |
                                   RMDL_FLAG_BIT025 | RMDL_FLAG_BIT0125 | RMDL_FLAG_TERNARY)) != 0;
    bool forcePure = precision && (strstr(precision, "pure") || strstr(precision, "force_pure") || strstr(precision, "raw"));
    bool reqMixed = precision && (strstr(precision, "opt") || strstr(precision, "noise") ||
                                  strstr(precision, "preserve") || strstr(precision, "mixed"));
    if ((isSub8Bit && !forcePure) || reqMixed) {
        optNoise = true;
        rmdlFlags |= (RMDL_FLAG_NOISE_OPTIMIZED | RMDL_FLAG_MIXED_PRECISION);
    }

    bool enableTopicIndex = precision && (strstr(precision, "topic-index") || strstr(precision, "topic_index") || strstr(precision, "indexed"));
    int numTopics = 8, topK = 2;
    float coreRatio = 0.25f, topicThreshold = 0.05f;
    if (enableTopicIndex) {
        rmdlFlags |= RMDL_FLAG_TOPIC_INDEXED;
        const char* ntStr = strstr(precision, "num-topics=");
        if (!ntStr) ntStr = strstr(precision, "num_topics=");
        if (ntStr) {
            int val = atoi(ntStr + 11);
            if (val > 0 && val <= RMDL_MAX_TOPICS) numTopics = val;
        }
        if (numTopics >= 32) {
            coreRatio = 0.45f;
            topK = 8;
        }
        const char* crStr = strstr(precision, "core-ratio=");
        if (!crStr) crStr = strstr(precision, "core_ratio=");
        if (crStr) {
            float val = (float)atof(crStr + 11);
            if (val >= 0.10f && val <= 0.80f) coreRatio = val;
        }
        const char* tkStr = strstr(precision, "top-k=");
        if (!tkStr) tkStr = strstr(precision, "top_k=");
        if (tkStr) {
            int val = atoi(tkStr + 6);
            if (val > 0 && val <= numTopics) topK = val;
        }
        const char* thStr = strstr(precision, "threshold=");
        if (thStr) topicThreshold = (float)atof(thStr + 10);
    }

    bool enableCerebellum = precision && (strstr(precision, "cerebellum") || strstr(precision, "micro-router"));
    int gateRank = RMDL_CEREBELLUM_DEFAULT_RANK;
    if (enableCerebellum) {
        rmdlFlags |= RMDL_FLAG_CEREBELLUM;
        const char* grStr = strstr(precision, "gate-rank=");
        if (!grStr) grStr = strstr(precision, "gate_rank=");
        if (grStr) { int val = atoi(grStr + 10); if (val > 0 && val <= 64) gateRank = val; }
    }

    bool enableDendritic = precision && (strstr(precision, "dendritic") || strstr(precision, "dendrite") || strstr(precision, "micro-neuron"));
    int numDendrites = 8;
    if (enableDendritic) {
        const char* ndStr = strstr(precision, "num-dendrites=");
        if (!ndStr) ndStr = strstr(precision, "num_dendrites=");
        if (!ndStr) ndStr = strstr(precision, "dendrites=");
        if (ndStr) {
            const char* eq = strchr(ndStr, '=');
            if (eq) {
                int val = atoi(eq + 1);
                if (val > 0 && val <= 2048) numDendrites = val;
            }
        }
    }

    float pruneRatio = 0.0f;
    const char* prStr = precision ? strstr(precision, "prune=") : NULL;
    if (!prStr && precision) prStr = strstr(precision, "prune_ratio=");
    if (!prStr && precision) prStr = strstr(precision, "prune-ratio=");
    if (prStr) {
        const char* eq = strchr(prStr, '=');
        if (eq) pruneRatio = (float)atof(eq + 1);
        if (pruneRatio > 0.0f) rmdlFlags |= RMDL_FLAG_PRUNED;
    }

    int lowRankDim = 0;
    const char* lrStr = precision ? strstr(precision, "low-rank=") : NULL;
    if (!lrStr && precision) lrStr = strstr(precision, "low_rank=");
    if (!lrStr && precision) lrStr = strstr(precision, "svd-rank=");
    if (!lrStr && precision) lrStr = strstr(precision, "svd_rank=");
    if (lrStr) {
        const char* eq = strchr(lrStr, '=');
        if (eq) lowRankDim = atoi(eq + 1);
    }

    char kvQuant[16] = "";
    const char* kvStr = precision ? strstr(precision, "kv-quant=") : NULL;
    if (!kvStr && precision) kvStr = strstr(precision, "kv_quant=");
    if (kvStr) {
        const char* eq = strchr(kvStr, '=');
        if (eq) {
            int ki = 0;
            const char* cur = eq + 1;
            while (*cur && *cur != ';' && *cur != ',' && ki < 15) {
                kvQuant[ki++] = *cur++;
            }
            kvQuant[ki] = '\0';
        }
    }

    char teacherModel[64] = "";
    const char* dtStr = precision ? strstr(precision, "distill=") : NULL;
    if (!dtStr && precision) dtStr = strstr(precision, "distilled=");
    if (dtStr) {
        const char* eq = strchr(dtStr, '=');
        if (eq) {
            int di = 0;
            const char* cur = eq + 1;
            while (*cur && *cur != ';' && *cur != ',' && di < 63) {
                teacherModel[di++] = *cur++;
            }
            teacherModel[di] = '\0';
        }
    }

    // Open destination RMDL file
    FILE* fOut = rudyOpenReservedForWrite(rmdlPath);
    if (!fOut) {
        fprintf(stderr, "[GGUF Converter] Error: Failed to create target '%s'\n", rmdlPath);
        free(tensors);
        if (inStreamBuf) free(inStreamBuf);
        fclose(fIn);
        return false;
    }
    char* outStreamBuf = (char*)malloc(GGUF_STREAM_IO_BUF);
    if (outStreamBuf) setvbuf(fOut, outStreamBuf, _IOFBF, GGUF_STREAM_IO_BUF);

    // Parse arch params & vocab for 100% standalone RMDL
    RmdlArchParams ap = ggufParseArchParams(ggufPath);
    RmdlVocab* vocab = rmdlVocabParseFromGguf(ggufPath);
    uint32_t vBytes = 0;
    if (vocab) {
        uint32_t acc = 12;
        bool vocabOk = true;
        for (int32_t i = 0; i < vocab->count; i++) {
            /* Triage 3.3: a NULL template must never reach strlen(); the hardened
             * loader rejects partial vocabs, so this is an internal inconsistency
             * - drop the whole vocab rather than emit an empty token. */
            const char* tok = vocab->id_to_token[i];
            if (tok == NULL) { vocabOk = false; break; }
            size_t tokLen = strlen(tok);
            if (tokLen > UINT32_MAX - 2u || acc > UINT32_MAX - 2u - (uint32_t)tokLen) {
                vocabOk = false;
                break;
            }
            acc += 2u + (uint32_t)tokLen;
        }
        if (vocabOk) {
            vBytes = acc;
        } else {
            fprintf(stderr, "[GGUF] Warning: inconsistent tokenizer table in '%s'; "
                            "writing the model without an embedded vocab.\n", ggufPath);
            rmdlVocabFree(vocab);
            vocab = NULL;
        }
    }

    // Prepare metadata buffer with complete hyperparameters
    float scaleRes = (strcmp(arch, "minicpm") == 0 && originalBlockCount > 0) ? (1.4f / sqrtf((float)originalBlockCount)) : 1.0f;
    char metaBuf[2048];
    /* Every string interpolated below is attacker-influenced (input path, GGUF
     * architecture, precision tag); sanitise it before it reaches the
     * ";key=value" stream (see sanitizeMetaValue). The copies also keep arch,
     * kvQuant and teacherModel themselves unchanged for stats reporting. */
    char metaArch[64], metaPath[sizeof(metaBuf)], metaKvQuant[16], metaTeacher[64];
    sanitizeMetaValue(arch, metaArch, sizeof(metaArch));
    sanitizeMetaValue(ggufPath, metaPath, sizeof(metaPath));
    sanitizeMetaValue(kvQuant, metaKvQuant, sizeof(metaKvQuant));
    sanitizeMetaValue(teacherModel, metaTeacher, sizeof(metaTeacher));
    int metaLen = snprintf(metaBuf, sizeof(metaBuf),
        "framework=RudyLang;version=%s;architecture=%s;layers=%u;orig_layers=%u;scale_res=%.4f;dim=%u;heads=%u;kv_heads=%d;head_dim=%d;rope_dim=%d;rope_theta=%.0f;intermediate_dim=%lld;vocab_size=%u;source=RMDL_Standalone;source_gguf=%s;format=RMDL_V1;noise_opt=%s;topic_index=%s;cerebellum=%s;gate_rank=%d;num_topics=%d;core_ratio=%.2f;top_k=%d;threshold=%.2f;dendritic=%s;num_dendrites=%d;dendritic_act=silu;pruned=%s;prune_ratio=%.2f;low_rank=%s;svd_rank=%d;kv_quant=%s;distilled=%s;teacher=%s",
        RUDY_VERSION, metaArch, blockCount, originalBlockCount, scaleRes, embeddingLength, headCount,
        ap.n_kv_heads > 0 ? ap.n_kv_heads : (int32_t)headCount,
        ap.head_dim > 0 ? ap.head_dim : (int32_t)(embeddingLength / (headCount > 0 ? headCount : 1)),
        ap.rope_dim > 0 ? ap.rope_dim : (int32_t)(embeddingLength / (headCount > 0 ? headCount : 1)),
        ap.rope_theta > 0.0f ? ap.rope_theta : 10000.0f,
        (long long)(ap.intermediate_dim > 0 ? ap.intermediate_dim : (int64_t)(embeddingLength * 4)),
        vocabSize, metaPath, optNoise ? "true" : "false",
        enableTopicIndex ? "true" : "false", enableCerebellum ? "true" : "false", gateRank, numTopics, coreRatio, topK, topicThreshold,
        enableDendritic ? "true" : "false", numDendrites,
        (pruneRatio > 0.0f) ? "true" : "false", pruneRatio,
        (lowRankDim > 0) ? "true" : "false", lowRankDim,
        (strlen(metaKvQuant) > 0) ? metaKvQuant : "none",
        (strlen(metaTeacher) > 0) ? "true" : "false", metaTeacher);
    /* Router (topic-index/cerebellum) weights are deterministic noise until trained.
     * Mark explicitly so the inference engine runs dense FFN and preserves quality. */
    /* snprintf() returns the WOULD-BE length; clamp to the actual buffer content
     * so subsequent appends and header.metadataLen never exceed metaBuf. */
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

    const uint32_t totalRmdlLayers = blockCount + 2u; // +1 embedding, +1 lm_head
    GgufSerializedLayer* sLayers = (GgufSerializedLayer*)calloc(totalRmdlLayers, sizeof(GgufSerializedLayer));
    if (sLayers) {
        /* Task 53: resolve layer->tensor indices by NAME. The old code wrote
         * weightTensorIdx = b (layer position), but the tensor table follows
         * GGUF order (output.weight first, token_embd second, blk.N.* after),
         * so every block bound the WRONG tensor, and unset slots kept the
         * calloc-zero index 0 - aliasing tensor 0 into every bias/mean/var
         * slot of the reloaded model, which then multiplied the export. */
        int32_t embIdx = ggufFindTensorIdx(tensors, convertedTensors, "token_embd.weight");
        int32_t lmIdx = ggufFindTensorIdx(tensors, convertedTensors, "output.weight");
        strcpy(sLayers[0].typeName, "Embedding"); sLayers[0].inFeatures = (int32_t)vocabSize; sLayers[0].outFeatures = (int32_t)embeddingLength;
        sLayers[0].weightTensorIdx = embIdx;
        sLayers[0].biasTensorIdx = -1; sLayers[0].meanTensorIdx = -1; sLayers[0].varTensorIdx = -1;
        /* Bound by the table that was actually allocated, not by the raw
         * metadata value (FIX-02). */
        for (uint32_t b = 1; b + 1 < totalRmdlLayers; b++) {
            strcpy(sLayers[b].typeName, "TransformerBlock"); sLayers[b].inFeatures = sLayers[b].outFeatures = (int32_t)embeddingLength;
            char wName[128];
            snprintf(wName, sizeof(wName), "blk.%d.attn_q.weight", (int)(b - 1));
            int32_t wi = ggufFindTensorIdx(tensors, convertedTensors, wName);
            if (wi < 0) {
                char pfx[64];
                snprintf(pfx, sizeof(pfx), "blk.%d.", (int)(b - 1));
                size_t pfxLen = strlen(pfx);
                for (uint32_t t = 0; t < convertedTensors && wi < 0; t++) {
                    if (strncmp(tensors[t].name, pfx, pfxLen) == 0) wi = (int32_t)t;
                }
            }
            sLayers[b].weightTensorIdx = wi;
            sLayers[b].biasTensorIdx = -1; sLayers[b].meanTensorIdx = -1; sLayers[b].varTensorIdx = -1;
        }
        strcpy(sLayers[totalRmdlLayers - 1].typeName, "Linear"); sLayers[totalRmdlLayers - 1].inFeatures = (int32_t)embeddingLength; sLayers[totalRmdlLayers - 1].outFeatures = (int32_t)vocabSize;
        sLayers[totalRmdlLayers - 1].weightTensorIdx = lmIdx;
        sLayers[totalRmdlLayers - 1].biasTensorIdx = -1; sLayers[totalRmdlLayers - 1].meanTensorIdx = -1; sLayers[totalRmdlLayers - 1].varTensorIdx = -1;
    }

    uint32_t graphLen = (uint32_t)(totalRmdlLayers * sizeof(GgufSerializedLayer) +
                                   convertedTensors * (sizeof(uint32_t) * 2 + 128 + 8 * 8 + 8 * 2));
    uint64_t weightsLen = 0;
    for (uint32_t t = 0; t < convertedTensors; t++) {
        int layerIdx = -1;
        if (strstr(tensors[t].name, "blk.")) sscanf(tensors[t].name, "blk.%d.", &layerIdx);
        uint32_t tFlags = (rmdlFlags & RMDL_FLAG_MIXED_PRECISION) ?
            rmdlGetTensorPrecisionEx(tensors[t].name, rmdlFlags, tensors[t].ndim, tensors[t].totalElements, layerIdx, (int)blockCount) :
            (rmdlFlags & ~RMDL_FLAG_OPTIMIZED_MASK);
        weightsLen += rmdlCalculateTensorWeightBytes(tensors[t].totalElements, tFlags);
    }

    // Write RMDL Header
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
    header.vocabCount = vocab ? (uint32_t)vocab->count : 0;
    header.vocabLen = vBytes;

    fwrite(&header, sizeof(RmdlHeader), 1, fOut);
    fwrite(metaBuf, 1, (size_t)metaLen, fOut);
    if (sLayers) {
        fwrite(sLayers, sizeof(GgufSerializedLayer), (size_t)totalRmdlLayers, fOut);
        free(sLayers);
    }

    // Write tensor descriptors
    for (uint32_t t = 0; t < convertedTensors; t++) {
        uint32_t nameLen = (uint32_t)strlen(tensors[t].name);
        fwrite(&nameLen, sizeof(uint32_t), 1, fOut);
        fwrite(tensors[t].name, 1, (size_t)nameLen, fOut);
        fwrite(&tensors[t].ndim, sizeof(uint32_t), 1, fOut);
        fwrite(tensors[t].shape, sizeof(uint64_t), 8, fOut);
        fwrite(&tensors[t].totalElements, sizeof(uint64_t), 1, fOut);
        fwrite(&tensors[t].rmdlOffset, sizeof(uint64_t), 1, fOut);
    }

    /* Record file position where weight data begins (for header patching) */
    int64_t weightDataStartPos = FTELL64(fOut);

    /* ====================================================================
     * OPTIMIZED 3-STAGE WEIGHT CONVERSION PIPELINE
     * Stage 1: Read GGUF block data & dequantize to FP32 (via gguf_dequant.h)
     * Stage 2: Compute per-tensor absmax scale for target precision
     * Stage 3: Requantize FP32 → target RMDL format with round-to-nearest
     * ==================================================================== */
    const size_t kChunkElems = 262144; /* 256K elements per chunk */
    size_t maxRawBytes = 0;
    for (uint32_t t = 0; t < convertedTensors; t++) {
        size_t tb = ggufTypeBytes(tensors[t].ggufType, tensors[t].totalElements);
        if (tb > maxRawBytes) maxRawBytes = tb;
    }
    if (maxRawBytes < kChunkElems * 4) maxRawBytes = kChunkElems * 4;

    /* The raw buffer is filled by reading this tensor's payload from the source
     * file, so it can never legitimately need more bytes than the file holds.
     * A forged element count used to size it directly (libFuzzer: 5.3e18-byte
     * malloc from a 145-byte input). Bound it by the file size, with a floor for
     * the chunked pipeline and a hard ceiling when the file is not seekable. */
    size_t rawLimit = (fileSize > 0) ? (size_t)fileSize : (size_t)(256u * 1024u * 1024u);
    if (rawLimit < (size_t)(64u * 1024u * 1024u)) rawLimit = (size_t)(64u * 1024u * 1024u);
    size_t rawBufBytes = 0;
    if (maxRawBytes > rawLimit || !rudy_ck_add(maxRawBytes, 4096, &rawBufBytes)) {
        fprintf(stderr,
                "[GGUF Converter] Error: tensor payload of %zu bytes cannot be backed by the "
                "source (%lld bytes) - refusing to convert '%s'\n",
                maxRawBytes, (long long)fileSize, ggufPath);
        free(tensors);
        if (vocab) rmdlVocabFree(vocab);
        fclose(fIn);
        fclose(fOut);
        if (inStreamBuf) free(inStreamBuf);
        if (outStreamBuf) free(outStreamBuf);
        remove(rmdlPath);
        return false;
    }

    uint8_t* rawBuf   = (uint8_t*)malloc(rawBufBytes);
    float*   fp32Buf  = (float*)malloc(kChunkElems * sizeof(float));
    size_t   writeBufCap = (kChunkElems * 2) + 8192;
    int8_t*  writeBuf = (int8_t*)malloc(writeBufCap);
    uint16_t* halfBuf = (uint16_t*)writeBuf; /* alias for fp16/bf16 output */
    float*   sampleBuf = (float*)malloc(16384 * sizeof(float));

    if (!rawBuf || !fp32Buf || !writeBuf || !sampleBuf) {
        fprintf(stderr, "[GGUF Converter] Error: Failed to allocate conversion buffers\n");
        if (rawBuf) free(rawBuf);
        if (fp32Buf) free(fp32Buf);
        if (writeBuf) free(writeBuf);
        if (sampleBuf) free(sampleBuf);
        /* Companion vocab was parsed above (rmdlVocabParseFromGguf) but is
         * only freed on the happy path after serialization; the conversion
         * buffers failing must not strand it (LSan-visible orphan). */
        if (vocab) rmdlVocabFree(vocab);
        free(tensors);
        fclose(fIn); fclose(fOut);
        if (inStreamBuf) free(inStreamBuf);
        if (outStreamBuf) free(outStreamBuf);
        return false;
    }

    bool tensorRejected = false;
    for (uint32_t t = 0; t < convertedTensors; t++) {
        uint64_t elems = tensors[t].totalElements;
        uint32_t ggufType = tensors[t].ggufType;

        /* VAL-03: element counts are 64-bit values from the file. Recompute the
         * payload size with overflow checks and make sure it actually exists in
         * the file before sizing/reading anything from this tensor. */
        size_t checkedRawBytes = 0;
        if (elems == 0 || !ggufTypeBytesChecked(ggufType, elems, &checkedRawBytes) ||
            checkedRawBytes > (size_t)maxRawBytes) {
            fprintf(stderr,
                    "[GGUF Converter] Error: tensor '%s' declares an unconvertible payload "
                    "(%llu elements, type %u) in '%s'\n",
                    tensors[t].name, (unsigned long long)elems, ggufType, ggufPath);
            tensorRejected = true;
            break;
        }
        if (tensors[t].ggufOffset > (uint64_t)INT64_MAX - (uint64_t)tensorDataOffset) {
            fprintf(stderr, "[GGUF Converter] Error: tensor '%s' offset overflows in '%s'\n",
                    tensors[t].name, ggufPath);
            tensorRejected = true;
            break;
        }
        int64_t tensorAbsPos = tensorDataOffset + (int64_t)tensors[t].ggufOffset;
        if (fileSize > 0 &&
            (tensorAbsPos > fileSize || (int64_t)checkedRawBytes > fileSize - tensorAbsPos)) {
            fprintf(stderr,
                    "[GGUF Converter] Error: tensor '%s' payload (%llu bytes at offset %lld) "
                    "runs past end of '%s' (%lld bytes)\n",
                    tensors[t].name, (unsigned long long)checkedRawBytes,
                    (long long)tensorAbsPos, ggufPath, (long long)fileSize);
            tensorRejected = true;
            break;
        }
        FSEEK64(fIn, tensorAbsPos, SEEK_SET);

        int ggufBlockSz = ggufTypeBlockSize(ggufType);

        /* --- STAGE 1: Read entire tensor GGUF data & dequantize to FP32 --- */
        /* For block-quantized types, we must read the correct number of raw
         * bytes (which differs from the element count) and then dequantize. */
        size_t totalRawBytes = ggufTypeBytes(ggufType, elems);
        size_t nRead = fread(rawBuf, 1, totalRawBytes, fIn);
        if (nRead < totalRawBytes) {
            memset(rawBuf + nRead, 0, totalRawBytes - nRead);
        }

        /* Dequantize to temporary FP32 buffer in chunks */
        /* For large tensors we process in chunks to limit memory */
        uint64_t processedElems = 0;
        int blockSize = ggufBlockSz > 1 ? ggufBlockSz : 1;

        /* First pass: compute per-tensor absmax scale, mean(|w|), and sample weights */
        float tensorAbsmax = 0.0f;
        double tensorSumAbs = 0.0;
        size_t sampleCount = 0;
        const size_t kMaxSample = 16384;

        while (processedElems < elems) {
            uint64_t chunkElems = elems - processedElems;
            if (chunkElems > kChunkElems) chunkElems = kChunkElems;
            /* Align chunk to block boundaries */
            if (blockSize > 1 && chunkElems < (elems - processedElems)) {
                chunkElems = (chunkElems / (uint64_t)blockSize) * (uint64_t)blockSize;
                if (chunkElems == 0) chunkElems = (uint64_t)blockSize;
            }

            /* Compute raw byte offset for this chunk */
            size_t rawOffset = ggufTypeBytes(ggufType, processedElems);

            ggufDequantToFp32(rawBuf + rawOffset, fp32Buf, chunkElems, ggufType);
            rmdlProcessTensorTransform(fp32Buf, chunkElems, &tensors[t], pruneRatio, lowRankDim);

            /* Track absmax and sum of absolute values */
            for (uint64_t k = 0; k < chunkElems; k++) {
                float av = fabsf(fp32Buf[k]);
                if (av > tensorAbsmax) tensorAbsmax = av;
                tensorSumAbs += (double)av;
            }

            /* Sample up to kMaxSample weights evenly for MSE search */
            if (sampleBuf && sampleCount < kMaxSample) {
                size_t needed = kMaxSample - sampleCount;
                size_t toCopy = chunkElems < needed ? (size_t)chunkElems : needed;
                memcpy(sampleBuf + sampleCount, fp32Buf, toCopy * sizeof(float));
                sampleCount += toCopy;
            }

            processedElems += chunkElems;
        }

        /* Compute mean absolute magnitude for BitNet / sub-bit optimal scaling */
        float meanAbs = (elems > 0) ? (float)(tensorSumAbs / (double)elems) : 1.0f;
        if (tensorAbsmax < 1e-12f) tensorAbsmax = 1.0f;
        if (meanAbs < 1e-12f) meanAbs = tensorAbsmax * 0.1f;

        /* --- STAGE 2 & 3: Requantize FP32 → target RMDL format --- */
        processedElems = 0;
        int layerIdx = -1;
        if (strstr(tensors[t].name, "blk.")) sscanf(tensors[t].name, "blk.%d.", &layerIdx);
        uint32_t tFlags = (rmdlFlags & RMDL_FLAG_MIXED_PRECISION) ?
            rmdlGetTensorPrecisionEx(tensors[t].name, rmdlFlags, tensors[t].ndim, tensors[t].totalElements, layerIdx, (int)blockCount) :
            (rmdlFlags & ~RMDL_FLAG_OPTIMIZED_MASK);

        if (pruneRatio == 0.0f && lowRankDim == 0) {
            if (((tFlags & RMDL_FLAG_FP32) && ggufType == 0) ||
                ((tFlags & RMDL_FLAG_FP16) && ggufType == 1) ||
                ((tFlags & RMDL_FLAG_Q8_0) && ggufType == 8) ||
                ((tFlags & RMDL_FLAG_Q4_0) && ggufType == 2)) {
                /* Zero-Loss 1:1 Direct Binary Passthrough */
                fwrite(rawBuf, 1, totalRawBytes, fOut);
                continue;
            }
        }

        if (tFlags & RMDL_FLAG_FP32) {
            /* FP32 passthrough: just write dequantized values */
            while (processedElems < elems) {
                uint64_t chunkElems = elems - processedElems;
                if (chunkElems > kChunkElems) chunkElems = kChunkElems;
                if (blockSize > 1 && chunkElems < (elems - processedElems)) {
                    chunkElems = (chunkElems / (uint64_t)blockSize) * (uint64_t)blockSize;
                    if (chunkElems == 0) chunkElems = (uint64_t)blockSize;
                }
                size_t rawOffset = ggufTypeBytes(ggufType, processedElems);
                ggufDequantToFp32(rawBuf + rawOffset, fp32Buf, chunkElems, ggufType);
                rmdlProcessTensorTransform(fp32Buf, chunkElems, &tensors[t], pruneRatio, lowRankDim);
                fwrite(fp32Buf, sizeof(float), (size_t)chunkElems, fOut);
                processedElems += chunkElems;
            }
        } else if (tFlags & (RMDL_FLAG_FP16 | RMDL_FLAG_BF16)) {
            /* FP16 / BF16: dequant → convert float → half */
            while (processedElems < elems) {
                uint64_t chunkElems = elems - processedElems;
                if (chunkElems > kChunkElems) chunkElems = kChunkElems;
                if (blockSize > 1 && chunkElems < (elems - processedElems)) {
                    chunkElems = (chunkElems / (uint64_t)blockSize) * (uint64_t)blockSize;
                    if (chunkElems == 0) chunkElems = (uint64_t)blockSize;
                }
                size_t rawOffset = ggufTypeBytes(ggufType, processedElems);
                ggufDequantToFp32(rawBuf + rawOffset, fp32Buf, chunkElems, ggufType);
                rmdlProcessTensorTransform(fp32Buf, chunkElems, &tensors[t], pruneRatio, lowRankDim);
                for (uint64_t k = 0; k < chunkElems; k++) {
                    halfBuf[k] = (tFlags & RMDL_FLAG_FP16)
                        ? rmdlFloatToFp16(fp32Buf[k])
                        : rmdlFloatToBf16(fp32Buf[k]);
                }
                fwrite(halfBuf, sizeof(uint16_t), (size_t)chunkElems, fOut);
                processedElems += chunkElems;
            }
        } else if (rmdlIsBlockQuantized(tFlags)) {
            /* Unified Block Quantization: Q8_0, Q4_0, Q2_0, Q1_0, Q05_0, Q025_0 */
            size_t bBytes = rmdlBlockBytes(tFlags);
            int bSize = rmdlBlockSize(tFlags);
            while (processedElems < elems) {
                uint64_t chunkElems = elems - processedElems;
                if (chunkElems > kChunkElems) chunkElems = kChunkElems;
                chunkElems = (chunkElems / (uint64_t)bSize) * (uint64_t)bSize;
                if (chunkElems == 0) chunkElems = (elems - processedElems > (uint64_t)bSize) ? (uint64_t)bSize : (elems - processedElems);

                size_t rawOffset = ggufTypeBytes(ggufType, processedElems);
                ggufDequantToFp32(rawBuf + rawOffset, fp32Buf, chunkElems, ggufType);
                rmdlProcessTensorTransform(fp32Buf, chunkElems, &tensors[t], pruneRatio, lowRankDim);

                int64_t numBlocks = (chunkElems + (uint64_t)bSize - 1) / (uint64_t)bSize;
                quantizeRowBlock(tFlags, fp32Buf, writeBuf, chunkElems);
                fwrite(writeBuf, bBytes, (size_t)numBlocks, fOut);
                processedElems += chunkElems;
            }
        } else if (tFlags & (RMDL_FLAG_BIT05 | RMDL_FLAG_BIT025 | RMDL_FLAG_BIT0125)) {
            /* Sub-bit quantization: dequant → sign-of-weighted-group-sum with mean(|w|) scale */
            int wPerBit = rmdlSubBitWeightsPerBit(tFlags);
            int wPerByte = wPerBit * 8;
            float scale = meanAbs;
            fwrite(&scale, sizeof(float), 1, fOut);

            while (processedElems < elems) {
                uint64_t chunkElems = elems - processedElems;
                if (chunkElems > kChunkElems) chunkElems = kChunkElems;
                if (blockSize > 1 && chunkElems < (elems - processedElems)) {
                    chunkElems = (chunkElems / (uint64_t)blockSize) * (uint64_t)blockSize;
                    if (chunkElems == 0) chunkElems = (uint64_t)blockSize;
                }
                size_t rawOffset = ggufTypeBytes(ggufType, processedElems);
                ggufDequantToFp32(rawBuf + rawOffset, fp32Buf, chunkElems, ggufType);
                rmdlProcessTensorTransform(fp32Buf, chunkElems, &tensors[t], pruneRatio, lowRankDim);

                size_t packedBytes = ((size_t)chunkElems + wPerByte - 1) / (size_t)wPerByte;
                for (size_t k = 0; k < packedBytes; k++) {
                    uint8_t b = 0;
                    for (int bit = 0; bit < 8; bit++) {
                        size_t groupStart = k * (size_t)wPerByte + (size_t)bit * (size_t)wPerBit;
                        if (groupStart >= (size_t)chunkElems) break;
                        float groupSum = 0.0f;
                        for (int g = 0; g < wPerBit && (groupStart + g) < (size_t)chunkElems; g++) {
                            groupSum += fp32Buf[groupStart + g];
                        }
                        if (groupSum >= 0.0f) {
                            b |= (uint8_t)(1 << bit);
                        }
                    }
                    writeBuf[k] = (int8_t)b;
                }
                fwrite(writeBuf, 1, packedBytes, fOut);
                processedElems += chunkElems;
            }
        } else if (tFlags & RMDL_FLAG_BIT1) {
            /* 1-bit binarization: dequant → sign(w) with optimal L2 scale search */
            float scale = meanAbs;
            if (sampleBuf && sampleCount > 0) {
                static const float kBit1Alphas[] = { 0.70f, 0.80f, 0.85f, 0.90f, 0.95f, 1.00f, 1.05f, 1.10f };
                float bestS = meanAbs;
                double bestErr = 1e30;
                for (int ai = 0; ai < 8; ai++) {
                    float candS = meanAbs * kBit1Alphas[ai];
                    if (candS < 1e-12f) continue;
                    double err = 0.0;
                    for (size_t si = 0; si < sampleCount; si++) {
                        float sw = sampleBuf[si];
                        float qw = (sw >= 0.0f) ? candS : -candS;
                        float diff = sw - qw;
                        err += (double)(diff * diff);
                    }
                    if (err < bestErr) {
                        bestErr = err;
                        bestS = candS;
                    }
                }
                scale = bestS;
            }
            fwrite(&scale, sizeof(float), 1, fOut);

            while (processedElems < elems) {
                uint64_t chunkElems = elems - processedElems;
                if (chunkElems > kChunkElems) chunkElems = kChunkElems;
                if (blockSize > 1 && chunkElems < (elems - processedElems)) {
                    chunkElems = (chunkElems / (uint64_t)blockSize) * (uint64_t)blockSize;
                    if (chunkElems == 0) chunkElems = (uint64_t)blockSize;
                }
                size_t rawOffset = ggufTypeBytes(ggufType, processedElems);
                ggufDequantToFp32(rawBuf + rawOffset, fp32Buf, chunkElems, ggufType);
                rmdlProcessTensorTransform(fp32Buf, chunkElems, &tensors[t], pruneRatio, lowRankDim);

                size_t packedBytes = ((size_t)chunkElems + 7) / 8;
                for (size_t k = 0; k < packedBytes; k++) {
                    uint8_t b = 0;
                    for (int bit = 0; bit < 8; bit++) {
                        size_t idx = k * 8 + bit;
                        if (idx < (size_t)chunkElems && fp32Buf[idx] >= 0.0f) {
                            b |= (uint8_t)(1 << bit);
                        }
                    }
                    writeBuf[k] = (int8_t)b;
                }
                fwrite(writeBuf, 1, packedBytes, fOut);
                processedElems += chunkElems;
            }
        } else if (tFlags & RMDL_FLAG_TERNARY) {
            /* Ternary (BitNet b1.58 standard): optimal threshold deadzone search */
            float scale = meanAbs;
            float threshold = 0.5f * meanAbs;
            if (sampleBuf && sampleCount > 0) {
                static const float kThreshFactors[] = { 0.35f, 0.45f, 0.50f, 0.60f, 0.70f };
                float bestThresh = 0.5f * meanAbs;
                double bestErr = 1e30;
                for (int ti = 0; ti < 5; ti++) {
                    float candT = meanAbs * kThreshFactors[ti];
                    double err = 0.0;
                    for (size_t si = 0; si < sampleCount; si++) {
                        float sw = sampleBuf[si];
                        float qw = (sw > candT) ? scale : ((sw < -candT) ? -scale : 0.0f);
                        float diff = sw - qw;
                        err += (double)(diff * diff);
                    }
                    if (err < bestErr) {
                        bestErr = err;
                        bestThresh = candT;
                    }
                }
                threshold = bestThresh;
                // Preserve activation variance: compute scale from active (non-zero) weights
                double activeSum = 0.0;
                size_t activeCount = 0;
                for (size_t si = 0; si < sampleCount; si++) {
                    float av = fabsf(sampleBuf[si]);
                    if (av >= threshold) { activeSum += (double)av; activeCount++; }
                }
                if (activeCount > 0) scale = (float)(activeSum / (double)activeCount);
            }
            fwrite(&scale, sizeof(float), 1, fOut);

            while (processedElems < elems) {
                uint64_t chunkElems = elems - processedElems;
                if (chunkElems > kChunkElems) chunkElems = kChunkElems;
                if (blockSize > 1 && chunkElems < (elems - processedElems)) {
                    chunkElems = (chunkElems / (uint64_t)blockSize) * (uint64_t)blockSize;
                    if (chunkElems == 0) chunkElems = (uint64_t)blockSize;
                }
                size_t rawOffset = ggufTypeBytes(ggufType, processedElems);
                ggufDequantToFp32(rawBuf + rawOffset, fp32Buf, chunkElems, ggufType);
                rmdlProcessTensorTransform(fp32Buf, chunkElems, &tensors[t], pruneRatio, lowRankDim);

                size_t packedBytes = ((size_t)chunkElems + 3) / 4;
                for (size_t k = 0; k < packedBytes; k++) {
                    uint8_t b = 0;
                    for (int p = 0; p < 4; p++) {
                        size_t idx = k * 4 + p;
                        if (idx < (size_t)chunkElems) {
                            float w = fp32Buf[idx];
                            uint8_t code = (w > threshold) ? 1 : ((w < -threshold) ? 2 : 0);
                            b |= (uint8_t)(code << (p * 2));
                        }
                    }
                    writeBuf[k] = (int8_t)b;
                }
                fwrite(writeBuf, 1, packedBytes, fOut);
                processedElems += chunkElems;
            }
        } else if (tFlags & RMDL_FLAG_INT8) {
            /* INT8 with optimal MSE scale (e.g. for sensitive embedding & lm_head) */
            float scale = rmdlFindOptimalScaleMse(sampleBuf, sampleCount, 8, tensorAbsmax);
            if (scale < 1e-12f) scale = tensorAbsmax / 127.0f;
            if (scale < 1e-12f) scale = 1.0f;
            float invScale = 1.0f / scale;
            fwrite(&scale, sizeof(float), 1, fOut);

            while (processedElems < elems) {
                uint64_t chunkElems = elems - processedElems;
                if (chunkElems > kChunkElems) chunkElems = kChunkElems;
                if (blockSize > 1 && chunkElems < (elems - processedElems)) {
                    chunkElems = (chunkElems / (uint64_t)blockSize) * (uint64_t)blockSize;
                    if (chunkElems == 0) chunkElems = (uint64_t)blockSize;
                }
                size_t rawOffset = ggufTypeBytes(ggufType, processedElems);
                ggufDequantToFp32(rawBuf + rawOffset, fp32Buf, chunkElems, ggufType);
                rmdlProcessTensorTransform(fp32Buf, chunkElems, &tensors[t], pruneRatio, lowRankDim);

                for (uint64_t k = 0; k < chunkElems; k++) {
                    int q = (int)roundf(fp32Buf[k] * invScale);
                    if (q > 127) q = 127;
                    if (q < -128) q = -128;
                    writeBuf[k] = (int8_t)q;
                }
                fwrite(writeBuf, 1, (size_t)chunkElems, fOut);
                processedElems += chunkElems;
            }
        } else {
            /* Universal N-bit integer quantization (INT2-INT7)
             * Uses optimal MSE grid search scale to minimize reconstruction loss */
            int nBits = rmdlFlagToBits(tFlags);
            int maxQ = (1 << (nBits - 1)) - 1;  /* e.g., 7 for int4, 127 for int8 */
            int minQ = -(1 << (nBits - 1));      /* e.g., -8 for int4, -128 for int8 */
            float scale = rmdlFindOptimalScaleMse(sampleBuf, sampleCount, nBits, tensorAbsmax);
            if (scale < 1e-12f) scale = 1.0f;
            float invScale = 1.0f / scale;
            fwrite(&scale, sizeof(float), 1, fOut);

            while (processedElems < elems) {
                uint64_t chunkElems = elems - processedElems;
                if (chunkElems > kChunkElems) chunkElems = kChunkElems;
                if (blockSize > 1 && chunkElems < (elems - processedElems)) {
                    chunkElems = (chunkElems / (uint64_t)blockSize) * (uint64_t)blockSize;
                    if (chunkElems == 0) chunkElems = (uint64_t)blockSize;
                }
                size_t rawOffset = ggufTypeBytes(ggufType, processedElems);
                ggufDequantToFp32(rawBuf + rawOffset, fp32Buf, chunkElems, ggufType);
                rmdlProcessTensorTransform(fp32Buf, chunkElems, &tensors[t], pruneRatio, lowRankDim);

                size_t packedBytes = ((size_t)chunkElems * (size_t)nBits + 7) / 8;
                memset(writeBuf, 0, packedBytes + 4);
                uint8_t* wb = (uint8_t*)writeBuf;
                /* INT2/INT4 must use compact per-byte packing (low-field/LSB first)
                 * to match dequant & GEMV consumers; odd widths use the bit-stream. */
                if (nBits == 4) {
                    for (uint64_t k = 0; k < chunkElems; k++) {
                        int q = (int)roundf(fp32Buf[k] * invScale);
                        if (q > 7) q = 7; else if (q < -8) q = -8;
                        uint8_t code = (uint8_t)(((uint32_t)q) & 0x0Fu);
                        if (k & 1) wb[k >> 1] |= (uint8_t)(code << 4);
                        else       wb[k >> 1] = code;
                    }
                } else if (nBits == 2) {
                    for (uint64_t k = 0; k < chunkElems; k++) {
                        int q = (int)roundf(fp32Buf[k] * invScale);
                        if (q > 1) q = 1; else if (q < -2) q = -2;
                        uint8_t code = (uint8_t)(((uint32_t)q) & 0x03u);
                        wb[k >> 2] |= (uint8_t)(code << (int)((k & 3) * 2));
                    }
                } else {
                    RudyBitWriter bw;
                    rmdlBitWriterInit(&bw, wb);
                    for (uint64_t k = 0; k < chunkElems; k++) {
                        float scaled = fp32Buf[k] * invScale;
                        int q = (int)roundf(scaled);
                        if (q > maxQ) q = maxQ;
                        if (q < minQ) q = minQ;
                        rmdlBitWriterWrite(&bw, rmdlQuantizeInt(q, nBits), nBits);
                    }
                }
                fwrite(writeBuf, 1, packedBytes, fOut);
                processedElems += chunkElems;
            }
        }
    }

    if (tensorRejected) {
        /* A tensor payload that cannot be represented or does not exist in the
         * file aborts the conversion; do not emit a half-written RMDL. */
        if (rawBuf) free(rawBuf);
        if (fp32Buf) free(fp32Buf);
        if (writeBuf) free(writeBuf);
        if (sampleBuf) free(sampleBuf);
        if (vocab) rmdlVocabFree(vocab);
        free(tensors);
        fclose(fIn); fclose(fOut);
        /* Never leave a truncated RMDL behind for a rejected input. */
        remove(rmdlPath);
        if (inStreamBuf) free(inStreamBuf);
        if (outStreamBuf) free(outStreamBuf);
        return false;
    }

    if (rawBuf) free(rawBuf);
    if (fp32Buf) free(fp32Buf);
    if (writeBuf) free(writeBuf);
    if (sampleBuf) free(sampleBuf);

    /* Compute actual weight bytes written and serialize embedded vocab */
    int64_t weightDataEndPos = FTELL64(fOut);
    header.graphLen = (uint32_t)(weightDataStartPos - (int64_t)sizeof(RmdlHeader) - (int64_t)metaLen);
    header.weightsLen = (uint64_t)(weightDataEndPos - weightDataStartPos);

    if (vocab != NULL) {
        uint32_t writtenVocabBytes = 0;
        rmdlVocabSerialize(vocab, fOut, &writtenVocabBytes);
        header.vocabCount = (uint32_t)vocab->count;
        header.vocabLen = writtenVocabBytes;
        rmdlVocabFree(vocab);
        vocab = NULL;
    }

    int64_t fileEndPos = FTELL64(fOut);
    fflush(fOut);
    FSEEK64(fOut, 0, SEEK_SET);
    fwrite(&header, sizeof(RmdlHeader), 1, fOut);
    fflush(fOut);
    FSEEK64(fOut, fileEndPos, SEEK_SET);

    // Append trailer
    fwrite(RMDL_TRAILER, 1, 4, fOut);

    int64_t outSizeBytes = FTELL64(fOut);
    int64_t inSizeBytes = 0;
    FSEEK64(fIn, 0, SEEK_END);
    inSizeBytes = FTELL64(fIn);

    fclose(fOut);
    fclose(fIn);
    free(tensors);
    if (inStreamBuf) free(inStreamBuf);
    if (outStreamBuf) free(outStreamBuf);

    clock_t cEnd = clock();
    double duration = ((double)(cEnd - cStart) / CLOCKS_PER_SEC) * 1000.0;

    if (stats) {
        strncpy(stats->architecture, arch, sizeof(stats->architecture) - 1);
        stats->version = version; stats->totalLayers = blockCount; stats->convertedLayers = blockCount;
        stats->totalTensors = (uint32_t)tensorCount; stats->convertedTensors = convertedTensors;
        stats->totalParameters = totalParams; stats->inputBytes = (uint64_t)inSizeBytes;
        stats->outputBytes = (uint64_t)outSizeBytes; stats->vocabSize = vocabSize;
        stats->embeddingDim = embeddingLength; stats->contextLength = contextLength;
        stats->headCount = headCount; stats->durationMs = duration;
        stats->topicIndexed = enableTopicIndex; stats->numTopics = enableTopicIndex ? (uint32_t)numTopics : 0;
        stats->coreRatio = enableTopicIndex ? coreRatio : 0.0f; stats->dendritic = enableDendritic;
        stats->numDendrites = enableDendritic ? (uint32_t)numDendrites : 0;
        stats->pruned = (pruneRatio > 0.0f); stats->pruneRatio = pruneRatio;
        stats->lowRank = (lowRankDim > 0); stats->lowRankDim = (uint32_t)lowRankDim;
        stats->kvCompressed = (strlen(kvQuant) > 0);
        strncpy(stats->kvQuant, kvQuant, sizeof(stats->kvQuant) - 1);
        stats->distilled = (strlen(teacherModel) > 0);
        strncpy(stats->teacherModel, teacherModel, sizeof(stats->teacherModel) - 1);
    }

    return true;
}

Value ggufToRmdlNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[0]) || !IS_STRING(args[1])) {
        runtimeError("gguf.to_rmdl(gguf_path, rmdl_path, [precision='q4_k_m'], [max_layers=0]) requires input and output paths.");
        return NONE_VAL;
    }
    const char* ggufPath = AS_CSTRING(args[0]);
    const char* rmdlPath = AS_CSTRING(args[1]);
    const char* precision = (argCount >= 3 && IS_STRING(args[2])) ? AS_CSTRING(args[2]) : "q4_k_m";
    int maxLayers = (argCount >= 4 && IS_NUMBER(args[3])) ? (int)AS_NUMBER(args[3]) : 0;

    GgufConvertStats st;
    memset(&st, 0, sizeof(st));
    bool ok = convertGgufToRmdl(ggufPath, rmdlPath, precision, maxLayers, &st);
    if (!ok) return NONE_VAL;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "status", OBJ_VAL(copyString("ok", 2)));
    dictSetByCString(d, "architecture", OBJ_VAL(copyString(st.architecture, (int)strlen(st.architecture))));
    dictSetByCString(d, "layers", INT_VAL(st.convertedLayers));
    dictSetByCString(d, "tensors", INT_VAL(st.convertedTensors));
    dictSetByCString(d, "parameters", NUMBER_VAL((double)st.totalParameters));
    dictSetByCString(d, "input_bytes", NUMBER_VAL((double)st.inputBytes));
    dictSetByCString(d, "output_bytes", NUMBER_VAL((double)st.outputBytes));
    dictSetByCString(d, "vocab_size", INT_VAL(st.vocabSize));
    dictSetByCString(d, "embedding_dim", INT_VAL(st.embeddingDim));
    dictSetByCString(d, "duration_ms", NUMBER_VAL(st.durationMs));
    dictSetByCString(d, "topic_indexed", BOOL_VAL(st.topicIndexed));
    dictSetByCString(d, "num_topics", INT_VAL(st.numTopics));
    dictSetByCString(d, "dendritic", BOOL_VAL(st.dendritic));
    dictSetByCString(d, "num_dendrites", INT_VAL(st.numDendrites));
    dictSetByCString(d, "pruned", BOOL_VAL(st.pruned));
    dictSetByCString(d, "prune_ratio", NUMBER_VAL((double)st.pruneRatio));
    dictSetByCString(d, "low_rank", BOOL_VAL(st.lowRank));
    dictSetByCString(d, "low_rank_dim", INT_VAL(st.lowRankDim));
    dictSetByCString(d, "kv_compressed", BOOL_VAL(st.kvCompressed));
    dictSetByCString(d, "kv_quant", OBJ_VAL(copyString(st.kvQuant, (int)strlen(st.kvQuant))));
    dictSetByCString(d, "distilled", BOOL_VAL(st.distilled));
    dictSetByCString(d, "teacher_model", OBJ_VAL(copyString(st.teacherModel, (int)strlen(st.teacherModel))));

    return pop();
}

Value torchConvertGgufNative(int argCount, Value* args) {
    return ggufToRmdlNative(argCount, args);
}
