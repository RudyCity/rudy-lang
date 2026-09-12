#include "rudy/ai/ai_rmdl_vocab.h"
#include "rudy/ai/ai_model_format.h"
#include "rudy/core/object.h"
#include "rudy/core/table.h"
#include "rudy/core/path_util.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#include <windows.h>
#define FSEEK64 _fseeki64
#else
#include <dirent.h>
#define FSEEK64 fseeko
#endif

#define GGUF_MAGIC 0x46554747


static RmdlVocab* rmdlVocabParseFromGguf(const char* ggufPath) {
    if (!ggufPath) return NULL;
    FILE* f = fopen(ggufPath, "rb");
    if (!f) return NULL;

    uint32_t magic = 0, version = 0;
    uint64_t tensorCount = 0, metadataCount = 0;
    if (fread(&magic, sizeof(uint32_t), 1, f) != 1 || magic != GGUF_MAGIC) {
        fclose(f);
        return NULL;
    }
    if (fread(&version, sizeof(uint32_t), 1, f) != 1 ||
        fread(&tensorCount, sizeof(uint64_t), 1, f) != 1 ||
        fread(&metadataCount, sizeof(uint64_t), 1, f) != 1) {
        fclose(f);
        return NULL;
    }

    RmdlVocab* vocab = NULL;

    for (uint64_t m = 0; m < metadataCount; m++) {
        uint64_t klen = 0;
        if (fread(&klen, sizeof(uint64_t), 1, f) != 1 || klen > 256) break;
        char keyBuf[257];
        if (fread(keyBuf, 1, (size_t)klen, f) != (size_t)klen) break;
        keyBuf[klen] = '\0';

        uint32_t vtype = 0;
        if (fread(&vtype, sizeof(uint32_t), 1, f) != 1) break;

        if (strcmp(keyBuf, "tokenizer.ggml.tokens") == 0 && vtype == 9) {
            uint32_t etype = 0;
            uint64_t alen = 0;
            if (fread(&etype, sizeof(uint32_t), 1, f) != 1 ||
                fread(&alen, sizeof(uint64_t), 1, f) != 1 || etype != 8) {
                break;
            }

            vocab = (RmdlVocab*)calloc(1, sizeof(RmdlVocab));
            if (!vocab) break;

            vocab->count = (int32_t)alen;
            vocab->eos_id = -1;
            vocab->bos_id = -1;
            vocab->id_to_token = (char**)calloc(alen, sizeof(char*));

            uint32_t cap = 16;
            while (cap < (uint32_t)(alen * 2)) cap *= 2;
            vocab->mask = cap - 1;
            vocab->entries = (RmdlVocabEntry*)calloc(cap, sizeof(RmdlVocabEntry));

            for (uint64_t i = 0; i < alen; i++) {
                uint64_t slen = 0;
                if (fread(&slen, sizeof(uint64_t), 1, f) != 1) break;
                char* s = (char*)malloc((size_t)slen + 1);
                if (!s) break;
                if (slen > 0) {
                    if (fread(s, 1, (size_t)slen, f) != (size_t)slen) {
                        free(s);
                        break;
                    }
                }
                s[slen] = '\0';
                vocab->id_to_token[i] = s;

                // Check EOS / BOS
                if (strcmp(s, "<|im_end|>") == 0 || strcmp(s, "<|endoftext|>") == 0) {
                    vocab->eos_id = (int32_t)i;
                } else if (strcmp(s, "</s>") == 0 && vocab->eos_id < 0) {
                    vocab->eos_id = (int32_t)i;
                } else if (strcmp(s, "<|im_start|>") == 0 || strcmp(s, "<s>") == 0) {
                    vocab->bos_id = (int32_t)i;
                }

                // Insert into fast open-addressing hash table
                if (vocab->entries) {
                    uint32_t h = hashString(s, (int)slen);
                    uint32_t idx = h & vocab->mask;
                    while (vocab->entries[idx].str != NULL) {
                        idx = (idx + 1) & vocab->mask;
                    }
                    vocab->entries[idx].hash = h;
                    vocab->entries[idx].len = (uint32_t)slen;
                    vocab->entries[idx].str = s;
                    vocab->entries[idx].id = (int32_t)i;
                }
            }
            break; // Finished reading tokens
        } else if (vtype == 8) {
            uint64_t slen = 0;
            if (fread(&slen, sizeof(uint64_t), 1, f) != 1) break;
            FSEEK64(f, (int64_t)slen, SEEK_CUR);
        } else if (vtype == 4 || vtype == 5 || vtype == 6) {
            FSEEK64(f, 4, SEEK_CUR);
        } else if (vtype == 10 || vtype == 11 || vtype == 12) {
            FSEEK64(f, 8, SEEK_CUR);
        } else if (vtype == 0 || vtype == 1 || vtype == 7) {
            FSEEK64(f, 1, SEEK_CUR);
        } else if (vtype == 2 || vtype == 3) {
            FSEEK64(f, 2, SEEK_CUR);
        } else if (vtype == 9) {
            uint32_t etype = 0;
            uint64_t alen = 0;
            if (fread(&etype, sizeof(uint32_t), 1, f) != 1 ||
                fread(&alen, sizeof(uint64_t), 1, f) != 1) break;
            if (etype == 8) {
                for (uint64_t a = 0; a < alen; a++) {
                    uint64_t slen = 0;
                    if (fread(&slen, sizeof(uint64_t), 1, f) != 1) break;
                    FSEEK64(f, (int64_t)slen, SEEK_CUR);
                }
            } else if (etype == 4 || etype == 5 || etype == 6) {
                FSEEK64(f, (int64_t)(alen * 4), SEEK_CUR);
            } else if (etype == 10 || etype == 11 || etype == 12) {
                FSEEK64(f, (int64_t)(alen * 8), SEEK_CUR);
            } else if (etype == 0 || etype == 1 || etype == 7) {
                FSEEK64(f, (int64_t)alen, SEEK_CUR);
            } else if (etype == 2 || etype == 3) {
                FSEEK64(f, (int64_t)(alen * 2), SEEK_CUR);
            }
        } else {
            FSEEK64(f, 4, SEEK_CUR);
        }
    }

    fclose(f);
    return vocab;
}

RmdlVocab* rmdlVocabLoadCompanion(const char* modelFilepath) {
    if (!modelFilepath) return NULL;

    char pathBuf[1024];

    // 0. Check source_gguf recorded in RMDL container metadata
    FILE* fRmdl = fopen(modelFilepath, "rb");
    if (fRmdl) {
        RmdlHeader h;
        if (fread(&h, sizeof(RmdlHeader), 1, fRmdl) == 1 && memcmp(h.magic, "RMDL", 4) == 0 &&
            h.metadataLen > 0 && h.metadataLen < 8192) {
            char* mbuf = (char*)malloc(h.metadataLen + 1);
            if (mbuf && fread(mbuf, 1, h.metadataLen, fRmdl) == h.metadataLen) {
                mbuf[h.metadataLen] = '\0';
                char* sg = strstr(mbuf, "source_gguf=");
                if (sg) {
                    sg += 12;
                    char* semi = strchr(sg, ';');
                    size_t plen = semi ? (size_t)(semi - sg) : strlen(sg);
                    if (plen < sizeof(pathBuf)) {
                        memcpy(pathBuf, sg, plen);
                        pathBuf[plen] = '\0';
                        if (fileExists(pathBuf)) {
                            free(mbuf);
                            fclose(fRmdl);
                            return rmdlVocabParseFromGguf(pathBuf);
                        }
                    }
                }
            }
            if (mbuf) free(mbuf);
        }
        fclose(fRmdl);
    }

    // 1. Check direct .rmdl -> .gguf replacement
    strncpy(pathBuf, modelFilepath, sizeof(pathBuf) - 1);
    char* dot = strrchr(pathBuf, '.');
    if (dot != NULL) {
        strcpy(dot, ".gguf");
        if (fileExists(pathBuf)) {
            return rmdlVocabParseFromGguf(pathBuf);
        }
    }

    // 2. Check _bit1.rmdl -> -Q4_K_M.gguf replacement
    strncpy(pathBuf, modelFilepath, sizeof(pathBuf) - 1);
    char* bitPos = strstr(pathBuf, "_bit1.rmdl");
    if (bitPos != NULL) {
        strcpy(bitPos, "-Q4_K_M.gguf");
        if (fileExists(pathBuf)) {
            return rmdlVocabParseFromGguf(pathBuf);
        }
    }

    // 3. Scan directory of model file for any companion .gguf file
    char dirBuf[1024];
    strncpy(dirBuf, modelFilepath, sizeof(dirBuf) - 1);
    char* lastSlash = strrchr(dirBuf, '/');
    if (!lastSlash) lastSlash = strrchr(dirBuf, '\\');
    if (lastSlash != NULL) {
        *lastSlash = '\0';
#if defined(_WIN32)
        char pattern[1024];
        snprintf(pattern, sizeof(pattern), "%s\\*.gguf", dirBuf);
        WIN32_FIND_DATAA fd;
        HANDLE hFind = FindFirstFileA(pattern, &fd);
        if (hFind != INVALID_HANDLE_VALUE) {
            snprintf(pathBuf, sizeof(pathBuf), "%s\\%s", dirBuf, fd.cFileName);
            FindClose(hFind);
            if (fileExists(pathBuf)) {
                return rmdlVocabParseFromGguf(pathBuf);
            }
        }
#else
        DIR* d = opendir(dirBuf);
        if (d != NULL) {
            struct dirent* entry;
            while ((entry = readdir(d)) != NULL) {
                if (strstr(entry->d_name, ".gguf") != NULL) {
                    snprintf(pathBuf, sizeof(pathBuf), "%s/%s", dirBuf, entry->d_name);
                    closedir(d);
                    if (fileExists(pathBuf)) {
                        return rmdlVocabParseFromGguf(pathBuf);
                    }
                    d = NULL;
                    break;
                }
            }
            if (d) closedir(d);
        }
#endif
    }

    return NULL;
}

void rmdlVocabFree(RmdlVocab* vocab) {
    if (!vocab) return;
    if (vocab->id_to_token) {
        for (int32_t i = 0; i < vocab->count; i++) {
            if (vocab->id_to_token[i]) free(vocab->id_to_token[i]);
        }
        free(vocab->id_to_token);
    }
    if (vocab->entries) free(vocab->entries);
    free(vocab);
}

int32_t rmdlVocabLookup(const RmdlVocab* vocab, const char* str, uint32_t len) {
    if (!vocab || !vocab->entries || !str || len == 0) return -1;
    uint32_t h = hashString(str, (int)len);
    uint32_t idx = h & vocab->mask;
    uint32_t start = idx;

    while (vocab->entries[idx].str != NULL) {
        if (vocab->entries[idx].hash == h &&
            vocab->entries[idx].len == len &&
            memcmp(vocab->entries[idx].str, str, (size_t)len) == 0) {
            return vocab->entries[idx].id;
        }
        idx = (idx + 1) & vocab->mask;
        if (idx == start) break;
    }
    return -1;
}

static void rmdlVocabEncodeChunk(const RmdlVocab* vocab, const char* text, size_t inLen, int64_t* outTokens, int* pCount, int maxTokens) {
    if (inLen == 0 || *pCount >= maxTokens) return;

    /* Convert ASCII whitespace to GPT-2/Qwen BPE unicode characters:
     * ' '  (0x20) -> 0xC4 0xA0 (Ġ)
     * '\n' (0x0A) -> 0xC4 0x8A (Ċ)
     * '\t' (0x09) -> 0xC4 0x89 (ĉ)
     * '\r' (0x0D) -> 0xC4 0x8D (č) */
    char* bpeBuf = (char*)malloc(inLen * 2 + 1);
    if (!bpeBuf) return;

    size_t bpeLen = 0;
    for (size_t i = 0; i < inLen; i++) {
        unsigned char c = (unsigned char)text[i];
        if (c == ' ') {
            bpeBuf[bpeLen++] = '\xC4';
            bpeBuf[bpeLen++] = '\xA0';
        } else if (c == '\n') {
            bpeBuf[bpeLen++] = '\xC4';
            bpeBuf[bpeLen++] = '\x8A';
        } else if (c == '\t') {
            bpeBuf[bpeLen++] = '\xC4';
            bpeBuf[bpeLen++] = '\x89';
        } else if (c == '\r') {
            bpeBuf[bpeLen++] = '\xC4';
            bpeBuf[bpeLen++] = '\x8D';
        } else {
            bpeBuf[bpeLen++] = (char)c;
        }
    }
    bpeBuf[bpeLen] = '\0';

    int cursor = 0;
    while (cursor < (int)bpeLen && *pCount < maxTokens) {
        int maxLookahead = 32;
        if (cursor + maxLookahead > (int)bpeLen) maxLookahead = (int)bpeLen - cursor;
        int bestLen = 0;
        int32_t bestId = -1;

        for (int l = maxLookahead; l >= 1; l--) {
            int32_t id = rmdlVocabLookup(vocab, bpeBuf + cursor, (uint32_t)l);
            if (id >= 0) {
                bestLen = l;
                bestId = id;
                break;
            }
        }

        if (bestLen > 0 && bestId >= 0) {
            outTokens[(*pCount)++] = (int64_t)bestId;
            cursor += bestLen;
        } else {
            // Check byte token <0xXX>
            uint8_t b = (uint8_t)bpeBuf[cursor];
            char hexBuf[8];
            snprintf(hexBuf, sizeof(hexBuf), "<0x%02X>", b);
            int32_t bId = rmdlVocabLookup(vocab, hexBuf, 6);
            if (bId >= 0) {
                outTokens[(*pCount)++] = (int64_t)bId;
            } else {
                outTokens[(*pCount)++] = (int64_t)b;
            }
            cursor++;
        }
    }
    free(bpeBuf);
}

static bool matchSpecialToken(const char* s, size_t remaining, int32_t* outId, int* outLen, const RmdlVocab* vocab) {
    static const char* kSpecial[] = {
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<think>",
        "</think>",
        "<s>",
        "</s>"
    };
    static const int kNumSpecial = sizeof(kSpecial) / sizeof(kSpecial[0]);
    for (int i = 0; i < kNumSpecial; i++) {
        size_t sl = strlen(kSpecial[i]);
        if (remaining >= sl && strncmp(s, kSpecial[i], sl) == 0) {
            int32_t id = rmdlVocabLookup(vocab, kSpecial[i], (uint32_t)sl);
            if (id >= 0) {
                *outId = id;
                *outLen = (int)sl;
                return true;
            }
        }
    }
    return false;
}

int rmdlVocabEncode(const RmdlVocab* vocab, const char* text, int64_t* outTokens, int maxTokens) {
    if (!text || !outTokens || maxTokens <= 0) return 0;
    int count = 0;

    if (!vocab) {
        int textLen = (int)strlen(text);
        for (int i = 0; i < textLen && count < maxTokens; i++) {
            outTokens[count++] = (int64_t)(uint8_t)text[i];
        }
        return count;
    }

    size_t inLen = strlen(text);
    size_t chunkStart = 0;
    size_t i = 0;

    while (i < inLen && count < maxTokens) {
        int32_t spId = -1;
        int spLen = 0;
        if (matchSpecialToken(text + i, inLen - i, &spId, &spLen, vocab)) {
            // Encode any accumulated normal text before special token
            if (i > chunkStart) {
                rmdlVocabEncodeChunk(vocab, text + chunkStart, i - chunkStart, outTokens, &count, maxTokens);
            }
            if (count < maxTokens) {
                outTokens[count++] = (int64_t)spId;
            }
            i += (size_t)spLen;
            chunkStart = i;
        } else {
            i++;
        }
    }

    // Encode remaining normal text
    if (chunkStart < inLen && count < maxTokens) {
        rmdlVocabEncodeChunk(vocab, text + chunkStart, inLen - chunkStart, outTokens, &count, maxTokens);
    }

    return count;
}

char* rmdlVocabDecode(const RmdlVocab* vocab, const int64_t* tokens, int tokenCount) {
    if (!tokens || tokenCount <= 0) {
        char* empty = (char*)malloc(1);
        if (empty) empty[0] = '\0';
        return empty;
    }

    size_t cap = (size_t)tokenCount * 32 + 64;
    char* buf = (char*)malloc(cap);
    if (!buf) return NULL;
    size_t len = 0;
    buf[0] = '\0';

    for (int i = 0; i < tokenCount; i++) {
        int64_t tid = tokens[i];
        if (vocab != NULL && tid >= 0 && tid < vocab->count && vocab->id_to_token[tid] != NULL) {
            const char* piece = vocab->id_to_token[tid];
            if (strncmp(piece, "<0x", 3) == 0 && strlen(piece) == 6 && piece[5] == '>') {
                char hex[3] = {piece[3], piece[4], '\0'};
                char byteVal = (char)strtol(hex, NULL, 16);
                if (len + 2 >= cap) {
                    cap = cap * 2 + 16;
                    buf = (char*)realloc(buf, cap);
                }
                buf[len++] = byteVal;
                buf[len] = '\0';
            } else {
                size_t plen = strlen(piece);
                if (len + plen + 16 >= cap) {
                    cap = (cap * 2) + plen + 32;
                    buf = (char*)realloc(buf, cap);
                }
                /* Convert GPT-2/Qwen BPE characters back to normal ASCII */
                for (size_t p = 0; p < plen; p++) {
                    unsigned char c0 = (unsigned char)piece[p];
                    if (c0 == 0xC4 && p + 1 < plen) {
                        unsigned char c1 = (unsigned char)piece[p + 1];
                        if (c1 == 0xA0) { buf[len++] = ' ';  p++; continue; }
                        if (c1 == 0x8A) { buf[len++] = '\n'; p++; continue; }
                        if (c1 == 0x89) { buf[len++] = '\t'; p++; continue; }
                        if (c1 == 0x8D) { buf[len++] = '\r'; p++; continue; }
                    }
                    buf[len++] = (char)c0;
                }
                buf[len] = '\0';
            }
        } else if (tid >= 0 && tid < 256) {
            if (len + 2 >= cap) {
                cap = cap * 2 + 16;
                buf = (char*)realloc(buf, cap);
            }
            buf[len++] = (char)tid;
            buf[len] = '\0';
        } else {
            char fb[32];
            snprintf(fb, sizeof(fb), "[#%lld]", (long long)tid);
            size_t flen = strlen(fb);
            if (len + flen + 2 >= cap) {
                cap = (cap * 2) + flen + 16;
                buf = (char*)realloc(buf, cap);
            }
            memcpy(buf + len, fb, flen);
            len += flen;
            buf[len] = '\0';
        }
    }
    return buf;
}
