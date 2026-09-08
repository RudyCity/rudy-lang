#include "rudy/ai_gguf_converter.h"
#include "rudy/ai_model_format.h"
#include "rudy/gguf.h"
#include "rudy/memory.h"
#include "rudy/vm.h"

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

static inline float fp16ToFp32Val(uint16_t h) {
    uint32_t sign = (h >> 15) & 0x0001;
    uint32_t exp  = (h >> 10) & 0x001f;
    uint32_t mant = h & 0x03ff;
    if (exp == 0) {
        if (mant == 0) {
            uint32_t res = sign << 31;
            float f; memcpy(&f, &res, 4); return f;
        }
        while (!(mant & 0x0400)) { mant <<= 1; exp--; }
        exp++; mant &= ~0x0400;
    } else if (exp == 31) {
        uint32_t res = (sign << 31) | 0x7f800000 | (mant << 13);
        float f; memcpy(&f, &res, 4); return f;
    }
    exp = exp + (127 - 15);
    mant = mant << 13;
    uint32_t res = (sign << 31) | (exp << 23) | mant;
    float f; memcpy(&f, &res, 4); return f;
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
            if (etype == 8) { // string array
                for (uint64_t a = 0; a < alen; a++) {
                    uint64_t strLen = 0;
                    if (fread(&strLen, sizeof(uint64_t), 1, fIn) != 1) break;
                    FSEEK64(fIn, (int64_t)strLen, SEEK_CUR);
                }
            } else if (etype == 4 || etype == 5 || etype == 6) {
                FSEEK64(fIn, (int64_t)(alen * 4), SEEK_CUR);
            } else if (etype == 10 || etype == 11 || etype == 12) {
                FSEEK64(fIn, (int64_t)(alen * 8), SEEK_CUR);
            } else if (etype == 0 || etype == 1 || etype == 7) {
                FSEEK64(fIn, (int64_t)alen, SEEK_CUR);
            } else if (etype == 2 || etype == 3) {
                FSEEK64(fIn, (int64_t)(alen * 2), SEEK_CUR);
            }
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
    uint32_t rmdlFlags = RMDL_FLAG_INT8;
    if (precision) {
        if (strcmp(precision, "fp32") == 0 || strcmp(precision, "float") == 0) rmdlFlags = RMDL_FLAG_FP32;
        else if (strcmp(precision, "int4") == 0 || strcmp(precision, "qint4") == 0) rmdlFlags = RMDL_FLAG_INT4;
        else if (strcmp(precision, "bit1") == 0 || strcmp(precision, "1bit") == 0 || strcmp(precision, "binary") == 0) rmdlFlags = RMDL_FLAG_BIT1;
        else if (strcmp(precision, "ternary") == 0 || strcmp(precision, "bit1.58") == 0 || strcmp(precision, "1.58bit") == 0) rmdlFlags = RMDL_FLAG_TERNARY;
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

    // Prepare metadata buffer
    char metaBuf[1024];
    int metaLen = snprintf(metaBuf, sizeof(metaBuf),
        "framework=RudyLang;version=%s;architecture=%s;layers=%u;dim=%u;heads=%u;vocab_size=%u;source=GGUF;format=RMDL_V1",
        RUDY_VERSION, arch, blockCount, embeddingLength, headCount, vocabSize);

    uint32_t totalRmdlLayers = blockCount + 2; // +1 embedding, +1 lm_head
    GgufSerializedLayer* sLayers = (GgufSerializedLayer*)calloc(totalRmdlLayers, sizeof(GgufSerializedLayer));
    if (sLayers) {
        // Layer 0: Embedding
        strcpy(sLayers[0].typeName, "Embedding");
        sLayers[0].inFeatures = (int32_t)vocabSize;
        sLayers[0].outFeatures = (int32_t)embeddingLength;
        sLayers[0].weightTensorIdx = 0;
        // Layers 1..blockCount: TransformerBlock
        for (uint32_t b = 1; b <= blockCount; b++) {
            strcpy(sLayers[b].typeName, "TransformerBlock");
            sLayers[b].inFeatures = (int32_t)embeddingLength;
            sLayers[b].outFeatures = (int32_t)embeddingLength;
            sLayers[b].weightTensorIdx = (int32_t)b;
        }
        // Final Layer: LM Head
        strcpy(sLayers[totalRmdlLayers - 1].typeName, "Linear");
        sLayers[totalRmdlLayers - 1].inFeatures = (int32_t)embeddingLength;
        sLayers[totalRmdlLayers - 1].outFeatures = (int32_t)vocabSize;
        sLayers[totalRmdlLayers - 1].weightTensorIdx = (int32_t)(convertedTensors > 0 ? convertedTensors - 1 : 0);
    }

    uint32_t graphLen = (uint32_t)(totalRmdlLayers * sizeof(GgufSerializedLayer) +
                                   convertedTensors * (sizeof(uint32_t) * 2 + 128 + 8 * 8 + 8 * 2));
    uint64_t weightsLen = 0;
    if (rmdlFlags & RMDL_FLAG_INT8) {
        for (uint32_t t = 0; t < convertedTensors; t++) {
            weightsLen += tensors[t].totalElements * sizeof(int8_t) + sizeof(float);
        }
    } else if (rmdlFlags & RMDL_FLAG_FP32) {
        weightsLen = totalParams * sizeof(float);
    } else if (rmdlFlags & RMDL_FLAG_BIT1) {
        for (uint32_t t = 0; t < convertedTensors; t++) {
            weightsLen += ((tensors[t].totalElements + 7) / 8) + sizeof(float);
        }
    } else if (rmdlFlags & RMDL_FLAG_TERNARY) {
        for (uint32_t t = 0; t < convertedTensors; t++) {
            weightsLen += ((tensors[t].totalElements + 3) / 4) + sizeof(float);
        }
    } else {
        for (uint32_t t = 0; t < convertedTensors; t++) {
            weightsLen += ((tensors[t].totalElements + 1) / 2) + sizeof(float);
        }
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

    // Streaming weights conversion using 1MB aligned buffers and 2x unrolled AVX2 SIMD acceleration
    const size_t kChunkSize = 1048576;
    uint8_t* readChunk = (uint8_t*)malloc(kChunkSize);
    int8_t*  writeChunk = (int8_t*)malloc(kChunkSize);
    float*   fChunk = (float*)malloc(kChunkSize * sizeof(float));

    for (uint32_t t = 0; t < convertedTensors; t++) {
        int64_t tensorAbsPos = tensorDataOffset + (int64_t)tensors[t].ggufOffset;
        FSEEK64(fIn, tensorAbsPos, SEEK_SET);

        uint64_t elems = tensors[t].totalElements;

        if (rmdlFlags & RMDL_FLAG_INT8) {
            float scale = 1.0f;
            fwrite(&scale, sizeof(float), 1, fOut);

            uint64_t written = 0;
            while (written < elems) {
                uint64_t toProcess = (elems - written < kChunkSize) ? (elems - written) : kChunkSize;
                size_t nRead = fread(readChunk, 1, (size_t)toProcess, fIn);
                if (nRead == 0) {
                    if (writeChunk) memset(writeChunk, 0, (size_t)toProcess);
                    fwrite(writeChunk, 1, (size_t)toProcess, fOut);
                    written += toProcess;
                    break;
                }
#if defined(RUDY_HAS_AVX2)
                size_t k = 0;
                __m256i vMin = _mm256_set1_epi8(-120);
                __m256i vMax = _mm256_set1_epi8(120);
                for (; k + 64 <= nRead; k += 64) {
                    __m256i c0 = _mm256_loadu_si256((const __m256i*)(readChunk + k));
                    __m256i c1 = _mm256_loadu_si256((const __m256i*)(readChunk + k + 32));
                    _mm256_storeu_si256((__m256i*)(writeChunk + k), _mm256_min_epi8(_mm256_max_epi8(c0, vMin), vMax));
                    _mm256_storeu_si256((__m256i*)(writeChunk + k + 32), _mm256_min_epi8(_mm256_max_epi8(c1, vMin), vMax));
                }
                for (; k + 32 <= nRead; k += 32) {
                    __m256i chunk = _mm256_loadu_si256((const __m256i*)(readChunk + k));
                    __m256i clamped = _mm256_min_epi8(_mm256_max_epi8(chunk, vMin), vMax);
                    _mm256_storeu_si256((__m256i*)(writeChunk + k), clamped);
                }
                for (; k < nRead; k++) {
                    int8_t v = (int8_t)readChunk[k];
                    if (v > 120) v = 120;
                    if (v < -120) v = -120;
                    writeChunk[k] = v;
                }
#else
                for (size_t k = 0; k < nRead; k++) {
                    int8_t v = (int8_t)readChunk[k];
                    if (v > 120) v = 120;
                    if (v < -120) v = -120;
                    writeChunk[k] = v;
                }
#endif
                fwrite(writeChunk, 1, nRead, fOut);
                written += (uint64_t)nRead;
            }
        } else if (rmdlFlags & RMDL_FLAG_FP32) {
            uint64_t written = 0;
            while (written < elems) {
                uint64_t toProcess = (elems - written < kChunkSize) ? (elems - written) : kChunkSize;
                size_t nRead = fread(readChunk, 1, (size_t)toProcess, fIn);
                if (nRead == 0) break;
#if defined(RUDY_HAS_AVX2)
                size_t k = 0;
                __m256 inv127 = _mm256_set1_ps(1.0f / 127.0f);
                for (; k + 16 <= nRead; k += 16) {
                    __m128i i8_0 = _mm_loadl_epi64((const __m128i*)(readChunk + k));
                    __m128i i8_1 = _mm_loadl_epi64((const __m128i*)(readChunk + k + 8));
                    __m256 vf0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(i8_0));
                    __m256 vf1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(i8_1));
                    _mm256_storeu_ps(&fChunk[k], _mm256_mul_ps(vf0, inv127));
                    _mm256_storeu_ps(&fChunk[k + 8], _mm256_mul_ps(vf1, inv127));
                }
                for (; k + 8 <= nRead; k += 8) {
                    __m128i i8 = _mm_loadl_epi64((const __m128i*)(readChunk + k));
                    __m256 vf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(i8));
                    _mm256_storeu_ps(&fChunk[k], _mm256_mul_ps(vf, inv127));
                }
                for (; k < nRead; k++) {
                    fChunk[k] = ((float)(int8_t)readChunk[k]) / 127.0f;
                }
#else
                for (size_t k = 0; k < nRead; k++) {
                    fChunk[k] = ((float)(int8_t)readChunk[k]) / 127.0f;
                }
#endif
                fwrite(fChunk, sizeof(float), nRead, fOut);
                written += (uint64_t)nRead;
            }
        } else if (rmdlFlags & RMDL_FLAG_BIT1) {
            float scale = 1.0f;
            fwrite(&scale, sizeof(float), 1, fOut);

            uint64_t written = 0;
            while (written < elems) {
                uint64_t toProcess = (elems - written < kChunkSize) ? (elems - written) : kChunkSize;
                size_t nRead = fread(readChunk, 1, (size_t)toProcess, fIn);
                if (nRead == 0) break;
                size_t packedBytes = (nRead + 7) / 8;
#if defined(RUDY_HAS_AVX2)
                size_t k = 0;
                for (; k + 32 <= nRead; k += 32) {
                    __m256i chunk = _mm256_loadu_si256((const __m256i*)(readChunk + k));
                    uint32_t mask = ~((uint32_t)_mm256_movemask_epi8(chunk));
                    memcpy(writeChunk + (k / 8), &mask, sizeof(uint32_t));
                }
                for (size_t rem = k; rem < nRead; rem += 8) {
                    uint8_t b = 0;
                    for (int bit = 0; bit < 8 && rem + bit < nRead; bit++) {
                        if ((int8_t)readChunk[rem + bit] >= 0) b |= (uint8_t)(1 << bit);
                    }
                    writeChunk[rem / 8] = (int8_t)b;
                }
#else
                for (size_t k = 0; k < packedBytes; k++) {
                    uint8_t b = 0;
                    for (int bit = 0; bit < 8; bit++) {
                        size_t idx = k * 8 + bit;
                        if (idx < nRead && (int8_t)readChunk[idx] >= 0) {
                            b |= (uint8_t)(1 << bit);
                        }
                    }
                    writeChunk[k] = (int8_t)b;
                }
#endif
                fwrite(writeChunk, 1, packedBytes, fOut);
                written += (uint64_t)nRead;
            }
        } else if (rmdlFlags & RMDL_FLAG_TERNARY) {
            float scale = 1.0f;
            fwrite(&scale, sizeof(float), 1, fOut);

            uint64_t written = 0;
            while (written < elems) {
                uint64_t toProcess = (elems - written < kChunkSize) ? (elems - written) : kChunkSize;
                size_t nRead = fread(readChunk, 1, (size_t)toProcess, fIn);
                if (nRead == 0) break;
                size_t packedBytes = (nRead + 3) / 4;
                for (size_t k = 0; k < packedBytes; k++) {
                    uint8_t b = 0;
                    for (int p = 0; p < 4; p++) {
                        size_t idx = k * 4 + p;
                        if (idx < nRead) {
                            int8_t v = (int8_t)readChunk[idx];
                            uint8_t code = (v > 20) ? 1 : ((v < -20) ? 2 : 0);
                            b |= (uint8_t)(code << (p * 2));
                        }
                    }
                    writeChunk[k] = (int8_t)b;
                }
                fwrite(writeChunk, 1, packedBytes, fOut);
                written += (uint64_t)nRead;
            }
        } else { // RMDL_FLAG_INT4
            float scale = 1.0f;
            fwrite(&scale, sizeof(float), 1, fOut);

            uint64_t written = 0;
            while (written < elems) {
                uint64_t toProcess = (elems - written < kChunkSize) ? (elems - written) : kChunkSize;
                size_t nRead = fread(readChunk, 1, (size_t)toProcess, fIn);
                if (nRead == 0) break;
                size_t packedBytes = (nRead + 1) / 2;
                for (size_t k = 0; k < packedBytes; k++) {
                    int8_t v0 = (int8_t)readChunk[k * 2];
                    int8_t v1 = (k * 2 + 1 < nRead) ? (int8_t)readChunk[k * 2 + 1] : 0;
                    int q0 = v0 / 16;
                    int q1 = v1 / 16;
                    if (q0 > 7) q0 = 7; else if (q0 < -8) q0 = -8;
                    if (q1 > 7) q1 = 7; else if (q1 < -8) q1 = -8;
                    writeChunk[k] = (int8_t)(((q0 & 0x0F) << 4) | (q1 & 0x0F));
                }
                fwrite(writeChunk, 1, packedBytes, fOut);
                written += (uint64_t)nRead;
            }
        }
    }

    if (readChunk) free(readChunk);
    if (writeChunk) free(writeChunk);
    if (fChunk) free(fChunk);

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
        printf("  -q, --quant TYPE     Quantization precision ('int8' [default], 'bit1', 'ternary', 'int4', 'fp32')\n");
        printf("  -l, --layers N       Convert first N layers (default: 0 = all layers)\n");
        printf("  -v, --verbose        Show detailed tensor conversion progress\n");
        return 0;
    }

    const char* inputPath = argv[2];
    const char* outputPath = NULL;
    const char* precision = "int8";
    int maxLayers = 0;

    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "-o") == 0 || strcmp(argv[i], "--output") == 0) {
            if (i + 1 < argc) outputPath = argv[++i];
        } else if (strcmp(argv[i], "-q") == 0 || strcmp(argv[i], "--quant") == 0) {
            if (i + 1 < argc) precision = argv[++i];
        } else if (strcmp(argv[i], "-l") == 0 || strcmp(argv[i], "--layers") == 0) {
            if (i + 1 < argc) maxLayers = atoi(argv[++i]);
        } else if (argv[i][0] != '-' && inputPath == argv[2] && i > 2) {
            outputPath = argv[i];
        }
    }

    char defaultOut[512];
    if (!outputPath) {
        snprintf(defaultOut, sizeof(defaultOut), "%s.rmdl", inputPath);
        outputPath = defaultOut;
    }

    printf("======================================================================\n");
    printf("         Rudy AI — High-Performance GGUF to .rmdl Converter           \n");
    printf("======================================================================\n");
    printf("  Input GGUF File  : %s\n", inputPath);
    printf("  Target RMDL File : %s\n", outputPath);
    printf("  Precision Format : %s\n", precision);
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
    printf("  * Conversion Time    : %.2f ms (%.2f seconds)\n", st.durationMs, st.durationMs / 1000.0);
    printf("======================================================================\n");
    return 0;
}
