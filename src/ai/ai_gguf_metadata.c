#ifndef _WIN32
#include <strings.h>
#define _stricmp(a, b) strcasecmp((a), (b))
#endif
#include "rudy/ai/ai_gguf_metadata.h"
#include "rudy/ai/gguf.h"
#include "rudy/core/path_util.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#define FSEEK64 _fseeki64
#define FTELL64 _ftelli64
#else
#include <dirent.h>
#include <strings.h>
#define _stricmp strcasecmp
#define FSEEK64 fseeko
#define FTELL64 ftello
#endif

void writeGgufStr(FILE* f, const char* s) {
    uint64_t len = (uint64_t)strlen(s);
    fwrite(&len, sizeof(uint64_t), 1, f);
    fwrite(s, 1, (size_t)len, f);
}

void writeGgufKvString(FILE* f, const char* key, const char* val) {
    writeGgufStr(f, key);
    uint32_t type = GGUF_TYPE_STRING;
    fwrite(&type, sizeof(uint32_t), 1, f);
    writeGgufStr(f, val);
}

void writeGgufKvU32(FILE* f, const char* key, uint32_t val) {
    writeGgufStr(f, key);
    uint32_t type = GGUF_TYPE_UINT32;
    fwrite(&type, sizeof(uint32_t), 1, f);
    fwrite(&val, sizeof(uint32_t), 1, f);
}

void writeGgufKvU64(FILE* f, const char* key, uint64_t val) {
    writeGgufStr(f, key);
    uint32_t type = GGUF_TYPE_UINT64;
    fwrite(&type, sizeof(uint32_t), 1, f);
    fwrite(&val, sizeof(uint64_t), 1, f);
}

void writeGgufKvF32(FILE* f, const char* key, float val) {
    writeGgufStr(f, key);
    uint32_t type = GGUF_TYPE_FLOAT32;
    fwrite(&type, sizeof(uint32_t), 1, f);
    fwrite(&val, sizeof(float), 1, f);
}

void writeGgufKvI32Array(FILE* f, const char* key, const int32_t* vals, uint64_t count) {
    writeGgufStr(f, key);
    uint32_t type = GGUF_TYPE_ARRAY;
    fwrite(&type, sizeof(uint32_t), 1, f);
    uint32_t itemType = GGUF_TYPE_INT32;
    fwrite(&itemType, sizeof(uint32_t), 1, f);
    fwrite(&count, sizeof(uint64_t), 1, f);
    for (uint64_t i = 0; i < count; i++) {
        int32_t v = vals[i];
        fwrite(&v, sizeof(int32_t), 1, f);
    }
}

void writeGgufKvEmptyStringArray(FILE* f, const char* key) {
    writeGgufStr(f, key);
    uint32_t type = GGUF_TYPE_ARRAY;
    fwrite(&type, sizeof(uint32_t), 1, f);
    uint32_t itemType = GGUF_TYPE_STRING;
    fwrite(&itemType, sizeof(uint32_t), 1, f);
    uint64_t count = 0;
    fwrite(&count, sizeof(uint64_t), 1, f);
}

void writeGgufKvF32ZerosArray(FILE* f, const char* key, uint64_t count) {
    writeGgufStr(f, key);
    uint32_t type = GGUF_TYPE_ARRAY;
    fwrite(&type, sizeof(uint32_t), 1, f);
    uint32_t itemType = GGUF_TYPE_FLOAT32;
    fwrite(&itemType, sizeof(uint32_t), 1, f);
    fwrite(&count, sizeof(uint64_t), 1, f);
    float zero = 0.0f;
    for (uint64_t i = 0; i < count; i++) {
        fwrite(&zero, sizeof(float), 1, f);
    }
}

void writeGgufKvVocabTokens(FILE* f, const char* key, const RmdlVocab* vocab, uint32_t vocabSize) {
    uint32_t count = (vocab && vocab->count > 0) ? (uint32_t)vocab->count : vocabSize;
    writeGgufStr(f, key);
    uint32_t type = GGUF_TYPE_ARRAY;
    fwrite(&type, sizeof(uint32_t), 1, f);
    uint32_t itemType = GGUF_TYPE_STRING;
    fwrite(&itemType, sizeof(uint32_t), 1, f);
    uint64_t ucount = (uint64_t)count;
    fwrite(&ucount, sizeof(uint64_t), 1, f);

    char tokenBuf[64];
    for (uint32_t i = 0; i < count; i++) {
        const char* s = (vocab && vocab->id_to_token && vocab->id_to_token[i]) ? vocab->id_to_token[i] : NULL;
        if (s) {
            writeGgufStr(f, s);
        } else {
            if (i == 0) snprintf(tokenBuf, sizeof(tokenBuf), "<unk>");
            else if (i == 1) snprintf(tokenBuf, sizeof(tokenBuf), "<s>");
            else if (i == 2) snprintf(tokenBuf, sizeof(tokenBuf), "</s>");
            else snprintf(tokenBuf, sizeof(tokenBuf), "<t_%u>", i);
            writeGgufStr(f, tokenBuf);
        }
    }
}

void writeGgufKvTokenTypeArray(FILE* f, const char* key, const RmdlVocab* vocab, uint32_t count) {
    writeGgufStr(f, key);
    uint32_t type = GGUF_TYPE_ARRAY;
    fwrite(&type, sizeof(uint32_t), 1, f);
    uint32_t itemType = GGUF_TYPE_INT32;
    fwrite(&itemType, sizeof(uint32_t), 1, f);
    uint64_t ucount = (uint64_t)count;
    fwrite(&ucount, sizeof(uint64_t), 1, f);

    for (uint32_t i = 0; i < count; i++) {
        int32_t tType = 1;
        if (vocab && vocab->id_to_token && vocab->id_to_token[i]) {
            const char* s = vocab->id_to_token[i];
            if (s[0] == '<' || (vocab->bos_id >= 0 && (int32_t)i == vocab->bos_id) || (vocab->eos_id >= 0 && (int32_t)i == vocab->eos_id)) {
                tType = 2;
            }
        } else if (i < 3) {
            tType = 2;
        }
        fwrite(&tType, sizeof(int32_t), 1, f);
    }
}

bool findCompanionGgufPath(const char* rmdlPath, const char* metaBuf, const char* targetGgufPath, char* outPath, size_t outSz) {
    if (!rmdlPath || !outPath || outSz < 16) return false;

    /* 0. Check source_gguf= in RMDL metadata */
    if (metaBuf) {
        const char* sg = strstr(metaBuf, "source_gguf=");
        if (sg) {
            sg += 12;
            const char* semi = strchr(sg, ';');
            size_t plen = semi ? (size_t)(semi - sg) : strlen(sg);
            if (plen > 0 && plen < outSz) {
                memcpy(outPath, sg, plen);
                outPath[plen] = '\0';
                if ((!targetGgufPath || _stricmp(outPath, targetGgufPath) != 0) && fileExists(outPath)) {
                    return true;
                }
            }
        }
    }

    /* 1. Extract directory of rmdlPath */
    char dirBuf[1024];
    strncpy(dirBuf, rmdlPath, sizeof(dirBuf) - 1);
    dirBuf[sizeof(dirBuf) - 1] = '\0';
    char* lastSlash = strrchr(dirBuf, '/');
    if (!lastSlash) lastSlash = strrchr(dirBuf, '\\');
    if (lastSlash != NULL) {
        *lastSlash = '\0';
    } else {
        strcpy(dirBuf, ".");
    }

#if defined(_WIN32)
    char pattern[1024];
    snprintf(pattern, sizeof(pattern), "%s\\*.gguf", dirBuf);
    WIN32_FIND_DATAA fd;
    HANDLE hFind = FindFirstFileA(pattern, &fd);
    if (hFind != INVALID_HANDLE_VALUE) {
        do {
            snprintf(outPath, outSz, "%s\\%s", dirBuf, fd.cFileName);
            if (targetGgufPath && _stricmp(outPath, targetGgufPath) == 0) continue;
            FILE* ft = fopen(outPath, "rb");
            if (ft) {
                uint32_t mg = 0;
                if (fread(&mg, sizeof(uint32_t), 1, ft) == 1 && mg == GGUF_MAGIC) {
                    fclose(ft);
                    FindClose(hFind);
                    return true;
                }
                fclose(ft);
            }
        } while (FindNextFileA(hFind, &fd));
        FindClose(hFind);
    }
#else
    DIR* d = opendir(dirBuf);
    if (d != NULL) {
        struct dirent* entry;
        while ((entry = readdir(d)) != NULL) {
            if (strstr(entry->d_name, ".gguf") != NULL) {
                snprintf(outPath, outSz, "%s/%s", dirBuf, entry->d_name);
                if (targetGgufPath && _stricmp(outPath, targetGgufPath) == 0) continue;
                FILE* ft = fopen(outPath, "rb");
                if (ft) {
                    uint32_t mg = 0;
                    if (fread(&mg, sizeof(uint32_t), 1, ft) == 1 && mg == GGUF_MAGIC) {
                        fclose(ft);
                        closedir(d);
                        return true;
                    }
                    fclose(ft);
                }
            }
        }
        closedir(d);
    }
#endif
    return false;
}

bool cloneCompanionMetadata(FILE* fComp, FILE* fOut, uint32_t overrideBlockCount, uint32_t alignment, uint64_t cMetaCount) {
    char keyBuf[256];
    char chunkBuf[65536];

    for (uint64_t m = 0; m < cMetaCount; m++) {
        uint64_t klen = 0;
        if (fread(&klen, sizeof(uint64_t), 1, fComp) != 1) return false;
        size_t toRead = klen < (sizeof(keyBuf) - 1) ? (size_t)klen : (sizeof(keyBuf) - 1);
        if (fread(keyBuf, 1, toRead, fComp) != toRead) return false;
        keyBuf[toRead] = '\0';
        if (klen > toRead) {
            FSEEK64(fComp, (int64_t)(klen - toRead), SEEK_CUR);
        }

        uint32_t vtype = 0;
        if (fread(&vtype, sizeof(uint32_t), 1, fComp) != 1) return false;

        bool isBlockCountKey = (strstr(keyBuf, ".block_count") != NULL);
        bool isAlignmentKey = (strcmp(keyBuf, "general.alignment") == 0);

        if (isBlockCountKey && overrideBlockCount > 0) {
            writeGgufKvU32(fOut, keyBuf, overrideBlockCount);
            if (vtype == GGUF_TYPE_UINT32 || vtype == GGUF_TYPE_INT32) FSEEK64(fComp, 4, SEEK_CUR);
            else if (vtype == GGUF_TYPE_UINT64 || vtype == GGUF_TYPE_INT64) FSEEK64(fComp, 8, SEEK_CUR);
            else FSEEK64(fComp, 4, SEEK_CUR);
            continue;
        }

        if (isAlignmentKey) {
            writeGgufKvU32(fOut, keyBuf, alignment);
            if (vtype == GGUF_TYPE_UINT32 || vtype == GGUF_TYPE_INT32) FSEEK64(fComp, 4, SEEK_CUR);
            else if (vtype == GGUF_TYPE_UINT64 || vtype == GGUF_TYPE_INT64) FSEEK64(fComp, 8, SEEK_CUR);
            else FSEEK64(fComp, 4, SEEK_CUR);
            continue;
        }

        writeGgufStr(fOut, keyBuf);
        fwrite(&vtype, sizeof(uint32_t), 1, fOut);

        if (vtype == GGUF_TYPE_STRING) {
            uint64_t slen = 0;
            if (fread(&slen, sizeof(uint64_t), 1, fComp) != 1) return false;
            fwrite(&slen, sizeof(uint64_t), 1, fOut);
            uint64_t rem = slen;
            while (rem > 0) {
                size_t step = rem < sizeof(chunkBuf) ? (size_t)rem : sizeof(chunkBuf);
                if (fread(chunkBuf, 1, step, fComp) != step) return false;
                fwrite(chunkBuf, 1, step, fOut);
                rem -= step;
            }
        } else if (vtype == GGUF_TYPE_ARRAY) {
            uint32_t atype = 0;
            uint64_t alen = 0;
            if (fread(&atype, sizeof(uint32_t), 1, fComp) != 1 ||
                fread(&alen, sizeof(uint64_t), 1, fComp) != 1) return false;
            fwrite(&atype, sizeof(uint32_t), 1, fOut);
            fwrite(&alen, sizeof(uint64_t), 1, fOut);

            if (atype == GGUF_TYPE_STRING) {
                for (uint64_t i = 0; i < alen; i++) {
                    uint64_t slen = 0;
                    if (fread(&slen, sizeof(uint64_t), 1, fComp) != 1) return false;
                    fwrite(&slen, sizeof(uint64_t), 1, fOut);
                    uint64_t rem = slen;
                    while (rem > 0) {
                        size_t step = rem < sizeof(chunkBuf) ? (size_t)rem : sizeof(chunkBuf);
                        if (fread(chunkBuf, 1, step, fComp) != step) return false;
                        fwrite(chunkBuf, 1, step, fOut);
                        rem -= step;
                    }
                }
            } else {
                size_t elemSz = 4;
                if (atype == 0 || atype == 1 || atype == 7) elemSz = 1;
                else if (atype == 2 || atype == 3) elemSz = 2;
                else if (atype == 4 || atype == 5 || atype == 6) elemSz = 4;
                else if (atype == 10 || atype == 11 || atype == 12) elemSz = 8;

                uint64_t totalBytes = alen * elemSz;
                while (totalBytes > 0) {
                    size_t step = totalBytes < sizeof(chunkBuf) ? (size_t)totalBytes : sizeof(chunkBuf);
                    if (fread(chunkBuf, 1, step, fComp) != step) return false;
                    fwrite(chunkBuf, 1, step, fOut);
                    totalBytes -= step;
                }
            }
        } else {
            size_t valSz = 4;
            if (vtype == 0 || vtype == 1 || vtype == 7) valSz = 1;
            else if (vtype == 2 || vtype == 3) valSz = 2;
            else if (vtype == 4 || vtype == 5 || vtype == 6) valSz = 4;
            else if (vtype == 10 || vtype == 11 || vtype == 12) valSz = 8;

            if (fread(chunkBuf, 1, valSz, fComp) != valSz) return false;
            fwrite(chunkBuf, 1, valSz, fOut);
        }
    }
    return true;
}

void writeStandaloneGgufMetadata(FILE* fOut, const char* arch, const char* modelName,
                                 uint32_t blockCount, uint32_t contextLength, uint32_t embeddingDim,
                                 uint32_t headCount, uint32_t kvHeads, uint32_t headDim, uint32_t ropeDim,
                                 float ropeTheta, uint32_t ffnDim, uint32_t vocabSize, uint32_t alignment,
                                 const RmdlVocab* vocab, bool isQwen35) {
    writeGgufKvString(fOut, "general.architecture", arch);
    writeGgufKvString(fOut, "general.name", modelName);
    writeGgufKvU32(fOut, "general.alignment", alignment);

    char k[128];
    snprintf(k, sizeof(k), "%s.block_count", arch);
    writeGgufKvU32(fOut, k, blockCount);
    snprintf(k, sizeof(k), "%s.context_length", arch);
    writeGgufKvU32(fOut, k, contextLength);
    snprintf(k, sizeof(k), "%s.embedding_length", arch);
    writeGgufKvU32(fOut, k, embeddingDim);
    snprintf(k, sizeof(k), "%s.feed_forward_length", arch);
    writeGgufKvU32(fOut, k, ffnDim);
    snprintf(k, sizeof(k), "%s.attention.head_count", arch);
    writeGgufKvU32(fOut, k, headCount);
    snprintf(k, sizeof(k), "%s.attention.head_count_kv", arch);
    writeGgufKvU32(fOut, k, kvHeads);
    snprintf(k, sizeof(k), "%s.attention.layer_norm_rms_epsilon", arch);
    writeGgufKvF32(fOut, k, 1e-6f);
    snprintf(k, sizeof(k), "%s.rope.freq_base", arch);
    writeGgufKvF32(fOut, k, ropeTheta);
    snprintf(k, sizeof(k), "%s.rope.dimension_count", arch);
    writeGgufKvU32(fOut, k, ropeDim);
    snprintf(k, sizeof(k), "%s.attention.key_length", arch);
    writeGgufKvU32(fOut, k, headDim);
    snprintf(k, sizeof(k), "%s.attention.value_length", arch);
    writeGgufKvU32(fOut, k, headDim);
    snprintf(k, sizeof(k), "%s.vocab_size", arch);
    writeGgufKvU32(fOut, k, vocabSize);

    writeGgufKvString(fOut, "tokenizer.ggml.model", "gpt2");
    const char* tokPre = "default";
    if (strstr(arch, "minicpm")) tokPre = "minicpm5";
    else if (strstr(arch, "qwen35")) tokPre = "qwen35";
    else if (strstr(arch, "qwen")) tokPre = "qwen2";
    else if (strstr(arch, "llama")) tokPre = "llama3";
    writeGgufKvString(fOut, "tokenizer.ggml.pre", tokPre);

    uint32_t finalVocabCount = (vocab && vocab->count > 0) ? (uint32_t)vocab->count : vocabSize;
    writeGgufKvVocabTokens(fOut, "tokenizer.ggml.tokens", vocab, finalVocabCount);
    writeGgufKvTokenTypeArray(fOut, "tokenizer.ggml.token_type", vocab, finalVocabCount);
    writeGgufKvF32ZerosArray(fOut, "tokenizer.ggml.scores", (uint64_t)finalVocabCount);
    writeGgufKvEmptyStringArray(fOut, "tokenizer.ggml.merges");

    writeGgufKvU32(fOut, "tokenizer.ggml.bos_token_id", (vocab && vocab->bos_id >= 0) ? (uint32_t)vocab->bos_id : 0);
    writeGgufKvU32(fOut, "tokenizer.ggml.eos_token_id", (vocab && vocab->eos_id >= 0) ? (uint32_t)vocab->eos_id : 1);
    writeGgufKvU32(fOut, "tokenizer.ggml.unknown_token_id", 0);
    writeGgufKvU32(fOut, "tokenizer.ggml.padding_token_id", 1);

    if (isQwen35) {
        int32_t rope_sections[4] = {11, 11, 10, 0};
        snprintf(k, sizeof(k), "%s.rope.dimension_sections", arch);
        writeGgufKvI32Array(fOut, k, rope_sections, 4);
        snprintf(k, sizeof(k), "%s.nextn_predict_layers", arch);
        writeGgufKvU32(fOut, k, 1);
        snprintf(k, sizeof(k), "%s.ssm.conv_kernel", arch);
        writeGgufKvU32(fOut, k, 4);
        snprintf(k, sizeof(k), "%s.ssm.state_size", arch);
        writeGgufKvU32(fOut, k, 128);
        snprintf(k, sizeof(k), "%s.ssm.group_count", arch);
        writeGgufKvU32(fOut, k, 16);
        snprintf(k, sizeof(k), "%s.ssm.time_step_rank", arch);
        writeGgufKvU32(fOut, k, 32);
        snprintf(k, sizeof(k), "%s.ssm.inner_size", arch);
        writeGgufKvU32(fOut, k, 4096);
        snprintf(k, sizeof(k), "%s.full_attention_interval", arch);
        writeGgufKvU32(fOut, k, 4);
    }
}
