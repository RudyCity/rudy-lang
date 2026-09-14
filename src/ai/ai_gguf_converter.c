#include "rudy/ai/ai_gguf_converter.h"
#include "rudy/ai/ai_model_format.h"
#include "rudy/ai/ai_quant_pack.h"
#include "rudy/ai/ai_rmdl_gemv.h"
#include "rudy/ai/ai_rmdl_topic_index.h"
#include "rudy/ai/ai_rmdl_vocab.h"
#include "rudy/ai/gguf.h"
#include "rudy/ai/gguf_dequant.h"
#include "rudy/core/memory.h"
#include "rudy/runtime/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#if (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86))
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

static uint32_t adler32Checksum(const void* data, size_t len) {
    const uint8_t* bytes = (const uint8_t*)data;
    uint32_t a = 1, b = 0;
    for (size_t i = 0; i < len; i++) {
        a = (a + bytes[i]) % 65521;
        b = (b + a) % 65521;
    }
    return (b << 16) | a;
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

    uint32_t magic = 0, version = 0;
    uint64_t tensorCount = 0, metadataCount = 0;

    if (fread(&magic, sizeof(uint32_t), 1, fIn) != 1 || magic != GGUF_MAGIC) {
        fprintf(stderr, "[GGUF Converter] Error: '%s' is not a valid GGUF file (bad magic 0x%08X)\n", ggufPath, magic);
        fclose(fIn);
        return false;
    }
    if (fread(&version, sizeof(uint32_t), 1, fIn) != 1 ||
        fread(&tensorCount, sizeof(uint64_t), 1, fIn) != 1 ||
        fread(&metadataCount, sizeof(uint64_t), 1, fIn) != 1) {
        fclose(fIn);
        return false;
    }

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

    if (maxLayers > 0 && (uint32_t)maxLayers < blockCount) {
        blockCount = (uint32_t)maxLayers;
    }

    // Read tensor infos
    GgufInternalTensor* tensors = (GgufInternalTensor*)malloc((size_t)tensorCount * sizeof(GgufInternalTensor));
    if (!tensors) {
        fclose(fIn);
        return false;
    }

    uint32_t convertedTensors = 0;
    uint64_t totalParams = 0;
    uint64_t currentRmdlOffset = 0;

    for (uint64_t t = 0; t < tensorCount; t++) {
        uint64_t nlen = 0;
        if (fread(&nlen, sizeof(uint64_t), 1, fIn) != 1) break;
        char nameBuf[128];
        size_t toRead = (nlen < 127) ? (size_t)nlen : 127;
        if (fread(nameBuf, 1, toRead, fIn) != toRead) break;
        nameBuf[toRead] = '\0';
        if (nlen > toRead) FSEEK64(fIn, (int64_t)(nlen - toRead), SEEK_CUR);

        uint32_t ndims = 0;
        if (fread(&ndims, sizeof(uint32_t), 1, fIn) != 1) break;
        uint64_t dims[8] = {1, 1, 1, 1, 1, 1, 1, 1};
        uint64_t elems = 1;
        for (uint32_t d = 0; d < ndims && d < 8; d++) {
            if (fread(&dims[d], sizeof(uint64_t), 1, fIn) != 1) break;
            elems *= dims[d];
        }
        for (uint32_t d = 8; d < ndims; d++) {
            uint64_t dummy = 0;
            if (fread(&dummy, sizeof(uint64_t), 1, fIn) != 1) break;
            elems *= dummy;
        }

        uint32_t ttype = 0;
        uint64_t toffset = 0;
        if (fread(&ttype, sizeof(uint32_t), 1, fIn) != 1 ||
            fread(&toffset, sizeof(uint64_t), 1, fIn) != 1) break;

        // Layer filtering if maxLayers specified
        if (maxLayers > 0 && strstr(nameBuf, "blk.")) {
            int layerIdx = -1;
            sscanf(nameBuf, "blk.%d.", &layerIdx);
            if (layerIdx >= maxLayers) continue;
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

    // Align to binary tensor payload
    int64_t curFilePos = FTELL64(fIn);
    int64_t tensorDataOffset = (curFilePos + alignment - 1) & ~((int64_t)alignment - 1);

    // Resolve target RMDL quantization flags
    uint32_t rmdlFlags = rmdlStringToFlag(precision);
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

    // Open destination RMDL file
    FILE* fOut = fopen(rmdlPath, "wb");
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
        vBytes = 12;
        for (int32_t i = 0; i < vocab->count; i++) {
            vBytes += 2 + (uint32_t)strlen(vocab->id_to_token[i]);
        }
    }

    // Prepare metadata buffer with complete hyperparameters
    char metaBuf[1024];
    int metaLen = snprintf(metaBuf, sizeof(metaBuf),
        "framework=RudyLang;version=%s;architecture=%s;layers=%u;dim=%u;heads=%u;kv_heads=%d;head_dim=%d;rope_dim=%d;rope_theta=%.0f;intermediate_dim=%lld;vocab_size=%u;source=RMDL_Standalone;format=RMDL_V1;noise_opt=%s;topic_index=%s;cerebellum=%s;gate_rank=%d;num_topics=%d;core_ratio=%.2f;top_k=%d;threshold=%.2f",
        RUDY_VERSION, arch, blockCount, embeddingLength, headCount,
        ap.n_kv_heads > 0 ? ap.n_kv_heads : (int32_t)headCount,
        ap.head_dim > 0 ? ap.head_dim : (int32_t)(embeddingLength / (headCount > 0 ? headCount : 1)),
        ap.rope_dim > 0 ? ap.rope_dim : (int32_t)(embeddingLength / (headCount > 0 ? headCount : 1)),
        ap.rope_theta > 0.0f ? ap.rope_theta : 10000.0f,
        ap.intermediate_dim > 0 ? ap.intermediate_dim : (int64_t)(embeddingLength * 4),
        vocabSize, optNoise ? "true" : "false",
        enableTopicIndex ? "true" : "false", enableCerebellum ? "true" : "false", gateRank, numTopics, coreRatio, topK, topicThreshold);

    uint32_t totalRmdlLayers = blockCount + 2; // +1 embedding, +1 lm_head
    GgufSerializedLayer* sLayers = (GgufSerializedLayer*)calloc(totalRmdlLayers, sizeof(GgufSerializedLayer));
    if (sLayers) {
        strcpy(sLayers[0].typeName, "Embedding"); sLayers[0].inFeatures = (int32_t)vocabSize; sLayers[0].outFeatures = (int32_t)embeddingLength;
        for (uint32_t b = 1; b <= blockCount; b++) {
            strcpy(sLayers[b].typeName, "TransformerBlock"); sLayers[b].inFeatures = sLayers[b].outFeatures = (int32_t)embeddingLength; sLayers[b].weightTensorIdx = (int32_t)b;
        }
        strcpy(sLayers[totalRmdlLayers - 1].typeName, "Linear"); sLayers[totalRmdlLayers - 1].inFeatures = (int32_t)embeddingLength; sLayers[totalRmdlLayers - 1].outFeatures = (int32_t)vocabSize;
        sLayers[totalRmdlLayers - 1].weightTensorIdx = (int32_t)(convertedTensors > 0 ? convertedTensors - 1 : 0);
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

    uint8_t* rawBuf   = (uint8_t*)malloc(maxRawBytes + 4096);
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
        free(tensors);
        fclose(fIn); fclose(fOut);
        if (inStreamBuf) free(inStreamBuf);
        if (outStreamBuf) free(outStreamBuf);
        return false;
    }

    for (uint32_t t = 0; t < convertedTensors; t++) {
        int64_t tensorAbsPos = tensorDataOffset + (int64_t)tensors[t].ggufOffset;
        FSEEK64(fIn, tensorAbsPos, SEEK_SET);

        uint64_t elems = tensors[t].totalElements;
        uint32_t ggufType = tensors[t].ggufType;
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

                size_t packedBytes = ((size_t)chunkElems * (size_t)nBits + 7) / 8;
                memset(writeBuf, 0, packedBytes + 4);
                RudyBitWriter bw;
                rmdlBitWriterInit(&bw, (uint8_t*)writeBuf);
                for (uint64_t k = 0; k < chunkElems; k++) {
                    float scaled = fp32Buf[k] * invScale;
                    int q = (int)roundf(scaled);
                    if (q > maxQ) q = maxQ;
                    if (q < minQ) q = minQ;
                    uint32_t code = rmdlQuantizeInt(q, nBits);
                    rmdlBitWriterWrite(&bw, code, nBits);
                }
                fwrite(writeBuf, 1, packedBytes, fOut);
                processedElems += chunkElems;
            }
        }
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
        stats->version = version;
        stats->totalLayers = blockCount;
        stats->convertedLayers = blockCount;
        stats->totalTensors = (uint32_t)tensorCount;
        stats->convertedTensors = convertedTensors;
        stats->totalParameters = totalParams;
        stats->inputBytes = (uint64_t)inSizeBytes;
        stats->outputBytes = (uint64_t)outSizeBytes;
        stats->vocabSize = vocabSize;
        stats->embeddingDim = embeddingLength;
        stats->contextLength = contextLength;
        stats->headCount = headCount;
        stats->durationMs = duration;
        stats->topicIndexed = enableTopicIndex;
        stats->numTopics = enableTopicIndex ? (uint32_t)numTopics : 0;
        stats->coreRatio = enableTopicIndex ? coreRatio : 0.0f;
    }

    return true;
}

Value ggufToRmdlNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[0]) || !IS_STRING(args[1])) {
        runtimeError("gguf.to_rmdl(gguf_path, rmdl_path, [precision='int8'], [max_layers=0]) requires input and output paths.");
        return NONE_VAL;
    }
    const char* ggufPath = AS_CSTRING(args[0]);
    const char* rmdlPath = AS_CSTRING(args[1]);
    const char* precision = (argCount >= 3 && IS_STRING(args[2])) ? AS_CSTRING(args[2]) : "int8";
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

    return pop();
}

Value torchConvertGgufNative(int argCount, Value* args) {
    return ggufToRmdlNative(argCount, args);
}

int handleGgufToRmdlCommand(int argc, const char** argv) {
    if (argc < 3) {
        printf("Usage: rudy gguf-to-rmdl <input.gguf> -o <output.rmdl> [options]\n");
        printf("       rudy convert <input.gguf> -o <output.rmdl> [options]\n\n");
        printf("High-Performance GGUF to Native Rudy Binary Model (.rmdl) Converter.\n\n");
        printf("Options:\n");
        printf("  -o, --output FILE    Output .rmdl file path (required)\n");
        printf("  -q, --quant TYPE     Quantization precision: bit1, ternary, int2..int8, q8_0 [block-scaled GGML parity], fp16, bf16, fp32\n");
        printf("  -l, --layers N       Convert first N layers (default: 0 = all layers)\n");
        printf("  --opt-noise          Enable advanced noise reduction (mixed-precision sensitive layer preservation & optimal scale search)\n");
        printf("  --preserve-sensitive Keep embeddings, lm_head, and norm layers at INT8/FP16\n");
        printf("  --topic-index        Enable semantic topic/category indexing & Sparse FFN partition\n");
        printf("  --cerebellum         Enable cerebellar micro-router low-rank dynamic block gating\n");
        printf("  --gate-rank R        Cerebellar bottleneck rank (default: 16)\n");
        printf("  --num-topics N       Number of semantic topic categories (default: 8, max: 72)\n");
        printf("  --core-ratio R       Universal core neuron ratio (default: 0.25)\n");
        printf("  --top-k K            Active specialist topics count (default: 2)\n");
        printf("  --threshold T        Topic activation affinity threshold (default: 0.05)\n");
        printf("  -v, --verbose        Show detailed tensor conversion progress\n");
        printf("  -h, --help           Show this help message\n");
        return 0;
    }

    const char* inputPath = argv[2];
    const char* outputPath = NULL;
    const char* precision = "int8";
    int maxLayers = 0;
    bool optNoiseCli = false;
    bool topicIndexCli = false;
    bool cerebellumCli = false;
    int gateRankCli = RMDL_CEREBELLUM_DEFAULT_RANK;
    int numTopicsCli = 8, topKCli = 0;
    float coreRatioCli = 0.0f, thresholdCli = 0.05f;

    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "-o") == 0 || strcmp(argv[i], "--output") == 0) {
            if (i + 1 < argc) outputPath = argv[++i];
        } else if (strcmp(argv[i], "-q") == 0 || strcmp(argv[i], "--quant") == 0) {
            if (i + 1 < argc) precision = argv[++i];
        } else if (strcmp(argv[i], "-l") == 0 || strcmp(argv[i], "--layers") == 0) {
            if (i + 1 < argc) maxLayers = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--opt-noise") == 0 || strcmp(argv[i], "--noise-reduced") == 0 || strcmp(argv[i], "--preserve-sensitive") == 0) {
            optNoiseCli = true;
        } else if (strcmp(argv[i], "--topic-index") == 0 || strcmp(argv[i], "--enable-topic-index") == 0) {
            topicIndexCli = true;
        } else if (strcmp(argv[i], "--cerebellum") == 0 || strcmp(argv[i], "--micro-router") == 0) {
            cerebellumCli = true;
        } else if (strcmp(argv[i], "--gate-rank") == 0) {
            if (i + 1 < argc) gateRankCli = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--num-topics") == 0) {
            if (i + 1 < argc) numTopicsCli = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--core-ratio") == 0) {
            if (i + 1 < argc) coreRatioCli = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--top-k") == 0) {
            if (i + 1 < argc) topKCli = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--threshold") == 0) {
            if (i + 1 < argc) thresholdCli = (float)atof(argv[++i]);
        } else if (argv[i][0] != '-' && inputPath == argv[2] && i > 2) {
            outputPath = argv[i];
        }
    }

    char defaultOut[512];
    if (!outputPath) {
        snprintf(defaultOut, sizeof(defaultOut), "%s.rmdl", inputPath);
        outputPath = defaultOut;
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

    printf("======================================================================\n");
    printf("         Rudy AI — High-Performance GGUF to .rmdl Converter           \n");
    printf("======================================================================\n");
    printf("  Input GGUF File  : %s\n", inputPath);
    printf("  Target RMDL File : %s\n", outputPath);
    printf("  Precision Format : %s\n", precision);
    if (optNoiseCli) printf("  Noise Reduction  : ENABLED (Sensitive Layer Preservation & Optimal L2 Scaling)\n");
    if (topicIndexCli) printf("  Topic Indexing   : ENABLED (%d categories, %.0f%% universal core, Sparse FFN)\n", numTopicsCli, coreRatioCli * 100.0f);
    if (cerebellumCli) printf("  Cerebellum Gate  : ENABLED (Rank %d, dynamic block sparsity)\n", gateRankCli);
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
    printf("  * Size Compression   : %.2f%% reduction\n", ratio);
    if (optNoiseCli || strstr(precision, "opt")) {
        printf("  * Noise Reduction    : ENABLED (Optimal Reconstruction & Protected Sensitive Logits)\n");
    }
    if (st.topicIndexed) {
        printf("  * Topic Indexing     : %u Categories (%.0f%% Universal Core, Sparse FFN Active)\n",
               st.numTopics, st.coreRatio * 100.0f);
    }
    printf("  * Conversion Time    : %.2f ms (%.2f seconds)\n", st.durationMs, st.durationMs / 1000.0);
    printf("======================================================================\n");
    return 0;
}
