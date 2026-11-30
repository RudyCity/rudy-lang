#include "rudy/ai/ai_rmdl_vocab.h"
#include "rudy/ai/ai_model_format.h"
#include "rudy/core/object.h"
#include "rudy/core/table.h"
#include "rudy/core/path_util.h"
#include "rudy/core/safe_arith.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#include <windows.h>
#define FSEEK64 _fseeki64
#define FTELL64 _ftelli64
#else
#include <dirent.h>
#define FSEEK64 fseeko
#define FTELL64 ftello
#endif

#define GGUF_MAGIC 0x46554747

/* ============================================================================
 * Bounded-reader helpers
 *
 * Token/merge counts, per-token byte lengths and array sizes all come from the
 * container. Each one sizes a heap table or bounds a read loop, so it is capped
 * and overflow-checked here before it is used: a forged tokenizer must be
 * refused, never truncated into a table that its indices can outrun.
 *
 * The token-length cap is the .rmdl on-disk limit (uint16 length prefix), so a
 * vocabulary that loads is always representable by rmdlVocabSerialize.
 * ============================================================================ */

#define RMDL_VOCAB_MAX_TOKENS    (16u * 1024u * 1024u) /* far above any real tokenizer */
#define RMDL_VOCAB_MAX_MERGES    (16u * 1024u * 1024u)
#define RMDL_VOCAB_MAX_TOKEN_LEN 65535u                 /* uint16 length in .rmdl */

/* Skip `count * elem` bytes without wrapping the product or the int64 offset.
 * Returns false when the section cannot be stepped over at all. */
static bool vocabSkip(FILE* f, uint64_t count, uint64_t elem) {
    uint64_t bytes = 0;
    if (!rudy_ck_mul_u64(count, elem, &bytes)) return false;
    if (bytes > (uint64_t)INT64_MAX) return false;
    return FSEEK64(f, (int64_t)bytes, SEEK_CUR) == 0;
}

/* Smallest power-of-two capacity >= 2 * count (minimum 16), or 0 when it cannot
 * be represented in the uint32 mask. Sizing a hash table from a file-provided
 * count with `while (cap < count * 2) cap *= 2` both wraps `count * 2` and spins
 * forever once `cap` overflows to 0. */
static uint32_t vocabHashCapacity(uint64_t count) {
    uint64_t wanted = 0;
    if (!rudy_ck_mul_u64(count, 2, &wanted)) return 0;
    if (wanted < 16) wanted = 16;
    if (wanted > ((uint64_t)1 << 31)) return 0;
    uint32_t cap = 16;
    while ((uint64_t)cap < wanted) cap <<= 1;
    return cap;
}

/* Grow a text buffer so it can hold `need` bytes including the trailing NUL.
 * Returns false without touching the buffer when the new size cannot be
 * represented or realloc fails, so callers can clean up their own copy. */
static bool vocabEnsure(char** buf, size_t* cap, size_t need) {
    if (!buf || !*buf || !cap) return false;
    if (need <= *cap) return true;
    size_t next = 0;
    if (!rudy_ck_mul(*cap, 2, &next)) return false;
    if (!rudy_ck_add(next, need, &next)) return false;
    char* nb = (char*)realloc(*buf, next);
    if (!nb) return false;
    *buf = nb;
    *cap = next;
    return true;
}

/* Release the merge table (and the strings it owns) and leave the merge fields
 * empty, so a failed load cannot leave a half-filled table behind. */
static void vocabFreeMerges(RmdlVocab* vocab) {
    if (!vocab || !vocab->merges) return;
    uint32_t cap = vocab->merges_mask + 1;
    for (uint32_t i = 0; i < cap; i++) {
        if (vocab->merges[i].str) free(vocab->merges[i].str);
    }
    free(vocab->merges);
    vocab->merges = NULL;
    vocab->merges_mask = 0;
    vocab->n_merges = 0;
}

/* Read one GGUF string entry into a freshly allocated NUL-terminated copy.
 * `slen` comes from the file: cap it, overflow-check the +1, allocate, and
 * require the whole payload to be present. NULL means "reject this vocab";
 * the on-disk length is returned so callers can keep it for the hash entries. */
static char* vocabReadString(FILE* f, const char* what, size_t* outLen) {
    uint64_t slen = 0;
    if (fread(&slen, sizeof(uint64_t), 1, f) != 1) return NULL;
    if (slen > (uint64_t)RMDL_VOCAB_MAX_TOKEN_LEN) {
        fprintf(stderr, "[RMDL Vocab] Error: %s declares a %llu-byte string "
                        "(supported: 0..%u)\n", what, (unsigned long long)slen,
                RMDL_VOCAB_MAX_TOKEN_LEN);
        return NULL;
    }
    size_t sbytes = 0;
    if (!rudy_ck_add((size_t)slen, 1, &sbytes)) return NULL;
    char* s = (char*)malloc(sbytes);
    if (!s) {
        fprintf(stderr, "[RMDL Vocab] Error: cannot allocate a %llu-byte %s\n",
                (unsigned long long)slen, what);
        return NULL;
    }
    if (slen > 0 && fread(s, 1, (size_t)slen, f) != (size_t)slen) {
        free(s);
        return NULL;
    }
    s[slen] = '\0';
    if (outLen) *outLen = (size_t)slen;
    return s;
}

/* Reject a GGUF vocabulary: release whatever was built for it and close the
 * file, so a malformed tokenizer cannot leak a descriptor per retry. */
static RmdlVocab* vocabParseFail(FILE* f, RmdlVocab* vocab) {
    rmdlVocabFree(vocab);
    if (f) fclose(f);
    return NULL;
}

void rmdlVocabAddEosId(RmdlVocab* vocab, int32_t eosId) {
    if (!vocab || eosId < 0) return;
    for (int i = 0; i < vocab->n_eos_ids; i++) {
        if (vocab->eos_ids[i] == eosId) return;
    }
    if (vocab->n_eos_ids < 16) {
        vocab->eos_ids[vocab->n_eos_ids++] = eosId;
    }
    if (vocab->eos_id < 0) vocab->eos_id = eosId;
}

bool rmdlVocabIsEos(const RmdlVocab* vocab, int64_t tokenId) {
    if (!vocab || tokenId < 0) return false;
    if (tokenId == (int64_t)vocab->eos_id) return true;
    for (int i = 0; i < vocab->n_eos_ids; i++) {
        if (tokenId == (int64_t)vocab->eos_ids[i]) return true;
    }
    if (tokenId < vocab->count && vocab->id_to_token && vocab->id_to_token[tokenId] != NULL) {
        const char* p = vocab->id_to_token[tokenId];
        if (strcmp(p, "<|im_end|>") == 0 ||
            strcmp(p, "</s>") == 0 ||
            strcmp(p, "<|endoftext|>") == 0 ||
            strcmp(p, "<eos>") == 0 ||
            strcmp(p, "<|eot_id|>") == 0) {
            return true;
        }
    }
    return false;
}

RmdlVocab* rmdlVocabParseFromGguf(const char* ggufPath) {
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

            /* `alen` sizes id_to_token and the hash table and bounds the read
             * loop below. Reject an implausible count - and one this file cannot
             * back - instead of casting it to int32 or sizing a table from
             * wrapped arithmetic. */
            if (alen == 0 || alen > RMDL_VOCAB_MAX_TOKENS) {
                fprintf(stderr, "[RMDL Vocab] Error: GGUF tokenizer declares %llu tokens "
                                "(supported: 1..%u)\n",
                        (unsigned long long)alen, RMDL_VOCAB_MAX_TOKENS);
                return vocabParseFail(f, vocab); /* may also hold a merges-only table */
            }

            /* A merges table parsed before this key cannot be kept once the
             * token table replaces the adapter (this path used to leak it). */
            rmdlVocabFree(vocab);
            vocab = (RmdlVocab*)calloc(1, sizeof(RmdlVocab));
            if (!vocab) {
                fprintf(stderr, "[RMDL Vocab] Error: cannot allocate the vocabulary header\n");
                return vocabParseFail(f, NULL);
            }
            vocab->eos_id = -1;
            vocab->bos_id = -1;
            vocab->count = (int32_t)alen;
            vocab->id_to_token = (char**)rudy_ck_calloc((size_t)alen, sizeof(char*));

            uint32_t cap = vocabHashCapacity(alen);
            if (!vocab->id_to_token || cap == 0) {
                fprintf(stderr, "[RMDL Vocab] Error: cannot allocate the token table (%llu tokens)\n",
                        (unsigned long long)alen);
                return vocabParseFail(f, vocab);
            }
            vocab->mask = cap - 1;
            vocab->entries = (RmdlVocabEntry*)rudy_ck_calloc(cap, sizeof(RmdlVocabEntry));
            if (!vocab->entries) {
                fprintf(stderr, "[RMDL Vocab] Error: cannot allocate the token hash table\n");
                return vocabParseFail(f, vocab);
            }

            for (uint64_t i = 0; i < alen; i++) {
                size_t sLen = 0;
                char* s = vocabReadString(f, "token", &sLen);
                if (!s) {
                    fprintf(stderr, "[RMDL Vocab] Error: token %llu of the GGUF tokenizer "
                                    "is invalid or truncated\n", (unsigned long long)i);
                    return vocabParseFail(f, vocab);
                }
                vocab->id_to_token[i] = s;

                // Check EOS / BOS
                if (strcmp(s, "<|im_end|>") == 0 || strcmp(s, "<|endoftext|>") == 0 ||
                    strcmp(s, "</s>") == 0 || strcmp(s, "<eos>") == 0 ||
                    strcmp(s, "<|eot_id|>") == 0) {
                    rmdlVocabAddEosId(vocab, (int32_t)i);
                } else if (strcmp(s, "<|im_start|>") == 0 || strcmp(s, "<s>") == 0) {
                    vocab->bos_id = (int32_t)i;
                }

                // Insert into fast open-addressing hash table
                uint32_t h = hashString(s, (int)sLen);
                uint32_t idx = h & vocab->mask;
                while (vocab->entries[idx].str != NULL) {
                    idx = (idx + 1) & vocab->mask;
                }
                vocab->entries[idx].hash = h;
                vocab->entries[idx].len = (uint32_t)sLen;
                vocab->entries[idx].str = s;
                vocab->entries[idx].id = (int32_t)i;
            }
        } else if (strcmp(keyBuf, "tokenizer.ggml.merges") == 0 && vtype == 9) {
            uint32_t etype = 0;
            uint64_t alen = 0;
            if (fread(&etype, sizeof(uint32_t), 1, f) == 1 &&
                fread(&alen, sizeof(uint64_t), 1, f) == 1 && etype == 8) {
                if (alen > RMDL_VOCAB_MAX_MERGES) {
                    fprintf(stderr, "[RMDL Vocab] Error: GGUF tokenizer declares %llu merges "
                                    "(supported: 0..%u)\n",
                            (unsigned long long)alen, RMDL_VOCAB_MAX_MERGES);
                    return vocabParseFail(f, vocab);
                }
                if (!vocab) {
                    vocab = (RmdlVocab*)calloc(1, sizeof(RmdlVocab));
                    if (vocab) { vocab->eos_id = -1; vocab->bos_id = -1; }
                }
                if (vocab) {
                    uint32_t cap = vocabHashCapacity(alen);
                    vocab->merges = (RmdlMergeEntry*)rudy_ck_calloc(cap, sizeof(RmdlMergeEntry));
                    if (cap == 0 || !vocab->merges) {
                        fprintf(stderr, "[RMDL Vocab] Error: cannot allocate the merge table "
                                        "(%llu merges)\n", (unsigned long long)alen);
                        return vocabParseFail(f, vocab);
                    }
                    vocab->merges_mask = cap - 1;
                    vocab->n_merges = (int32_t)alen;

                    for (uint64_t i = 0; i < alen; i++) {
                        size_t sLen = 0;
                        char* s = vocabReadString(f, "merge", &sLen);
                        if (!s) {
                            fprintf(stderr, "[RMDL Vocab] Error: merge %llu of the GGUF "
                                            "tokenizer is invalid or truncated\n",
                                    (unsigned long long)i);
                            return vocabParseFail(f, vocab);
                        }

                        uint32_t h = hashString(s, (int)sLen);
                        uint32_t idx = h & vocab->merges_mask;
                        while (vocab->merges[idx].str != NULL) {
                            idx = (idx + 1) & vocab->merges_mask;
                        }
                        vocab->merges[idx].hash = h;
                        vocab->merges[idx].len = (uint32_t)sLen;
                        vocab->merges[idx].str = s;
                        vocab->merges[idx].rank = (int32_t)i;
                    }
                }
            }
        } else if (vtype == 8) {
            uint64_t slen = 0;
            if (fread(&slen, sizeof(uint64_t), 1, f) != 1) break;
            if (!vocabSkip(f, slen, 1)) break;
        } else if (vtype == 4 || vtype == 5) {
            uint32_t uval = 0;
            if (fread(&uval, sizeof(uint32_t), 1, f) != 1) break;
            if (vocab != NULL) {
                if (strstr(keyBuf, "eos_token_id") != NULL) {
                    rmdlVocabAddEosId(vocab, (int32_t)uval);
                } else if (strstr(keyBuf, "bos_token_id") != NULL) {
                    vocab->bos_id = (int32_t)uval;
                }
            }
        } else if (vtype == 10 || vtype == 11) {
            uint64_t u64val = 0;
            if (fread(&u64val, sizeof(uint64_t), 1, f) != 1) break;
            if (vocab != NULL) {
                if (strstr(keyBuf, "eos_token_id") != NULL) {
                    rmdlVocabAddEosId(vocab, (int32_t)u64val);
                } else if (strstr(keyBuf, "bos_token_id") != NULL) {
                    vocab->bos_id = (int32_t)u64val;
                }
            }
        } else if (vtype == 6) {
            if (!vocabSkip(f, 1, 4)) break;
        } else if (vtype == 12) {
            if (!vocabSkip(f, 1, 8)) break;
        } else if (vtype == 0 || vtype == 1 || vtype == 7) {
            if (!vocabSkip(f, 1, 1)) break;
        } else if (vtype == 2 || vtype == 3) {
            if (!vocabSkip(f, 1, 2)) break;
        } else if (vtype == 9) {
            uint32_t etype = 0;
            uint64_t alen = 0;
            if (fread(&etype, sizeof(uint32_t), 1, f) != 1 ||
                fread(&alen, sizeof(uint64_t), 1, f) != 1) break;
            if (etype == 8) {
                for (uint64_t a = 0; a < alen; a++) {
                    uint64_t slen = 0;
                    if (fread(&slen, sizeof(uint64_t), 1, f) != 1) break;
                    if (!vocabSkip(f, slen, 1)) break;
                }
            } else if (etype == 4 || etype == 5 || etype == 6) {
                if (!vocabSkip(f, alen, 4)) break;
            } else if (etype == 10 || etype == 11 || etype == 12) {
                if (!vocabSkip(f, alen, 8)) break;
            } else if (etype == 0 || etype == 1 || etype == 7) {
                if (!vocabSkip(f, alen, 1)) break;
            } else if (etype == 2 || etype == 3) {
                if (!vocabSkip(f, alen, 2)) break;
            }
        } else {
            if (!vocabSkip(f, 1, 4)) break;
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

bool rmdlVocabLoadMergesFromGguf(RmdlVocab* vocab, const char* ggufPath) {
    if (!vocab || !ggufPath) return false;
    if (vocab->n_merges > 0 && vocab->merges != NULL) return true;

    FILE* f = fopen(ggufPath, "rb");
    if (!f) return false;

    uint32_t magic = 0, version = 0;
    uint64_t tensorCount = 0, metadataCount = 0;
    if (fread(&magic, sizeof(uint32_t), 1, f) != 1 || magic != GGUF_MAGIC ||
        fread(&version, sizeof(uint32_t), 1, f) != 1 ||
        fread(&tensorCount, sizeof(uint64_t), 1, f) != 1 ||
        fread(&metadataCount, sizeof(uint64_t), 1, f) != 1) {
        fclose(f);
        return false;
    }

    bool loaded = false;
    for (uint64_t m = 0; m < metadataCount; m++) {
        uint64_t klen = 0;
        if (fread(&klen, sizeof(uint64_t), 1, f) != 1 || klen > 256) break;
        char keyBuf[257];
        if (fread(keyBuf, 1, (size_t)klen, f) != (size_t)klen) break;
        keyBuf[klen] = '\0';

        uint32_t vtype = 0;
        if (fread(&vtype, sizeof(uint32_t), 1, f) != 1) break;

        if (strcmp(keyBuf, "tokenizer.ggml.merges") == 0 && vtype == 9) {
            uint32_t etype = 0;
            uint64_t alen = 0;
            if (fread(&etype, sizeof(uint32_t), 1, f) == 1 &&
                fread(&alen, sizeof(uint64_t), 1, f) == 1 && etype == 8) {
                /* alen comes from the file: cap it before it sizes a table or
                 * bounds the merge loop. */
                if (alen > RMDL_VOCAB_MAX_MERGES) {
                    fprintf(stderr, "[RMDL Vocab] Error: GGUF tokenizer declares %llu merges "
                                    "(supported: 0..%u)\n",
                            (unsigned long long)alen, RMDL_VOCAB_MAX_MERGES);
                    break;
                }
                uint32_t cap = vocabHashCapacity(alen);
                if (cap == 0) break;
                if (vocab->merges) {
                    /* A first parse can leave an EMPTY table behind: the
                     * merges key exists but alen == 0, so n_merges stays 0
                     * and companion loading re-triggers on the same file.
                     * Replacing the pointer without freeing loses the old
                     * table (LSan: 384B per companion-loaded model). */
                    vocabFreeMerges(vocab);
                }
                vocab->merges = (RmdlMergeEntry*)rudy_ck_calloc(cap, sizeof(RmdlMergeEntry));
                if (!vocab->merges) {
                    fprintf(stderr, "[RMDL Vocab] Error: cannot allocate the merge table "
                                    "(%llu merges)\n", (unsigned long long)alen);
                    break;
                }
                vocab->merges_mask = cap - 1;
                vocab->n_merges = (int32_t)alen;

                for (uint64_t i = 0; i < alen; i++) {
                    size_t sLen = 0;
                    char* s = vocabReadString(f, "merge", &sLen);
                    if (!s) {
                        fprintf(stderr, "[RMDL Vocab] Error: merge %llu of the GGUF tokenizer "
                                        "is invalid or truncated\n", (unsigned long long)i);
                        vocabFreeMerges(vocab);
                        break;
                    }

                    uint32_t h = hashString(s, (int)sLen);
                    uint32_t idx = h & vocab->merges_mask;
                    while (vocab->merges[idx].str != NULL) {
                        idx = (idx + 1) & vocab->merges_mask;
                    }
                    vocab->merges[idx].hash = h;
                    vocab->merges[idx].len = (uint32_t)sLen;
                    vocab->merges[idx].str = s;
                    vocab->merges[idx].rank = (int32_t)i;
                }
                if (vocab->merges) loaded = true;
                break;
            }
        } else if (vtype == 8) {
            uint64_t slen = 0;
            if (fread(&slen, sizeof(uint64_t), 1, f) != 1) break;
            if (!vocabSkip(f, slen, 1)) break;
        } else if (vtype == 4 || vtype == 5 || vtype == 6) {
            if (!vocabSkip(f, 1, 4)) break;
        } else if (vtype == 10 || vtype == 11 || vtype == 12) {
            if (!vocabSkip(f, 1, 8)) break;
        } else if (vtype == 0 || vtype == 1 || vtype == 7) {
            if (!vocabSkip(f, 1, 1)) break;
        } else if (vtype == 2 || vtype == 3) {
            if (!vocabSkip(f, 1, 2)) break;
        } else if (vtype == 9) {
            uint32_t etype = 0;
            uint64_t alen = 0;
            if (fread(&etype, sizeof(uint32_t), 1, f) != 1 ||
                fread(&alen, sizeof(uint64_t), 1, f) != 1) break;
            if (etype == 8) {
                for (uint64_t a = 0; a < alen; a++) {
                    uint64_t slen = 0;
                    if (fread(&slen, sizeof(uint64_t), 1, f) != 1) break;
                    if (!vocabSkip(f, slen, 1)) break;
                }
            } else if (etype == 4 || etype == 5 || etype == 6) {
                if (!vocabSkip(f, alen, 4)) break;
            } else if (etype == 10 || etype == 11 || etype == 12) {
                if (!vocabSkip(f, alen, 8)) break;
            } else if (etype == 0 || etype == 1 || etype == 7) {
                if (!vocabSkip(f, alen, 1)) break;
            } else if (etype == 2 || etype == 3) {
                if (!vocabSkip(f, alen, 2)) break;
            }
        } else {
            if (!vocabSkip(f, 1, 4)) break;
        }
    }
    fclose(f);
    return loaded;
}

bool rmdlVocabLoadMergesCompanion(RmdlVocab* vocab, const char* modelFilepath) {
    if (!vocab || !modelFilepath) return false;
    if (vocab->n_merges > 0 && vocab->merges != NULL) return true;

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
                            return rmdlVocabLoadMergesFromGguf(vocab, pathBuf);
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
            return rmdlVocabLoadMergesFromGguf(vocab, pathBuf);
        }
    }

    // 2. Check _bit1.rmdl -> -Q4_K_M.gguf replacement
    strncpy(pathBuf, modelFilepath, sizeof(pathBuf) - 1);
    char* bitPos = strstr(pathBuf, "_bit1.rmdl");
    if (bitPos != NULL) {
        strcpy(bitPos, "-Q4_K_M.gguf");
        if (fileExists(pathBuf)) {
            return rmdlVocabLoadMergesFromGguf(vocab, pathBuf);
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
                return rmdlVocabLoadMergesFromGguf(vocab, pathBuf);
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
                        return rmdlVocabLoadMergesFromGguf(vocab, pathBuf);
                    }
                    d = NULL;
                    break;
                }
            }
            if (d) closedir(d);
        }
#endif
    }

    return false;
}

#define RMDL_VOCAB_MAGIC 0x564F4342 /* "VOCB" */

bool rmdlVocabSerialize(const RmdlVocab* vocab, FILE* outF, uint32_t* outLen) {
    if (!vocab || !outF) return false;

    uint32_t magic = RMDL_VOCAB_MAGIC;
    int32_t eos = vocab->eos_id;
    int32_t bos = vocab->bos_id;
    uint32_t count = (uint32_t)vocab->count;

    fwrite(&magic, sizeof(uint32_t), 1, outF);
    fwrite(&eos, sizeof(int32_t), 1, outF);
    fwrite(&bos, sizeof(int32_t), 1, outF);

    uint32_t totalBytes = 12;
    for (uint32_t i = 0; i < count; i++) {
        const char* s = vocab->id_to_token[i] ? vocab->id_to_token[i] : "";
        uint16_t slen = (uint16_t)strlen(s);
        fwrite(&slen, sizeof(uint16_t), 1, outF);
        if (slen > 0) fwrite(s, 1, (size_t)slen, outF);
        totalBytes += 2 + (uint32_t)slen;
    }

    if (outLen) *outLen = totalBytes;
    return true;
}

RmdlVocab* rmdlVocabDeserialize(FILE* inF, uint32_t tokenCount, uint32_t byteLen) {
    if (!inF || tokenCount == 0) return NULL;
    if (tokenCount > RMDL_VOCAB_MAX_TOKENS) {
        fprintf(stderr, "[RMDL Vocab] Error: embedded vocabulary declares %u tokens "
                        "(supported: 1..%u)\n", tokenCount, RMDL_VOCAB_MAX_TOKENS);
        return NULL;
    }

    uint32_t magic = 0;
    int32_t eos = -1, bos = -1;
    if (fread(&magic, sizeof(uint32_t), 1, inF) != 1 || magic != RMDL_VOCAB_MAGIC) return NULL;
    if (fread(&eos, sizeof(int32_t), 1, inF) != 1 || fread(&bos, sizeof(int32_t), 1, inF) != 1) return NULL;

    RmdlVocab* vocab = (RmdlVocab*)calloc(1, sizeof(RmdlVocab));
    if (!vocab) return NULL;

    vocab->count = (int32_t)tokenCount;
    vocab->eos_id = eos;
    vocab->bos_id = bos;
    vocab->id_to_token = (char**)rudy_ck_calloc(tokenCount, sizeof(char*));

    uint32_t cap = vocabHashCapacity(tokenCount);
    if (!vocab->id_to_token || cap == 0) {
        fprintf(stderr, "[RMDL Vocab] Error: cannot allocate the token table (%u tokens)\n",
                tokenCount);
        rmdlVocabFree(vocab);
        return NULL;
    }
    vocab->mask = cap - 1;
    vocab->entries = (RmdlVocabEntry*)rudy_ck_calloc(cap, sizeof(RmdlVocabEntry));
    if (!vocab->entries) {
        fprintf(stderr, "[RMDL Vocab] Error: cannot allocate the token hash table\n");
        rmdlVocabFree(vocab);
        return NULL;
    }

    /* `byteLen` is the serialized size the container claims for this section;
     * every length prefix and payload below must stay inside it, so a forged
     * count cannot make us read into the following section. */
    size_t consumed = 12;
    for (uint32_t i = 0; i < tokenCount; i++) {
        uint16_t slen = 0;
        if (fread(&slen, sizeof(uint16_t), 1, inF) != 1) {
            rmdlVocabFree(vocab);
            return NULL;
        }
        size_t need = 0;
        if (!rudy_ck_add(consumed, (size_t)slen + 2, &need) ||
            (byteLen != 0 && need > (size_t)byteLen)) {
            fprintf(stderr, "[RMDL Vocab] Error: embedded vocabulary overruns its %u-byte "
                            "section at token %u\n", byteLen, i);
            rmdlVocabFree(vocab);
            return NULL;
        }
        size_t sbytes = 0;
        if (!rudy_ck_add((size_t)slen, 1, &sbytes)) {
            rmdlVocabFree(vocab);
            return NULL;
        }
        char* s = (char*)malloc(sbytes);
        if (!s) {
            fprintf(stderr, "[RMDL Vocab] Error: cannot allocate token %u\n", i);
            rmdlVocabFree(vocab);
            return NULL;
        }
        if (slen > 0 && fread(s, 1, (size_t)slen, inF) != (size_t)slen) {
            free(s);
            rmdlVocabFree(vocab);
            return NULL;
        }
        s[slen] = '\0';
        consumed = need;
        vocab->id_to_token[i] = s;
        if (strcmp(s, "<|im_end|>") == 0 || strcmp(s, "</s>") == 0 ||
            strcmp(s, "<|endoftext|>") == 0 || strcmp(s, "<eos>") == 0 ||
            strcmp(s, "<|eot_id|>") == 0) {
            rmdlVocabAddEosId(vocab, (int32_t)i);
        }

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

    return vocab;
}

RmdlVocab* rmdlVocabDeserializeFromMemory(const uint8_t* data, uint32_t tokenCount, uint32_t byteLen) {
    if (!data || tokenCount == 0 || byteLen < 12) return NULL;
    if (tokenCount > RMDL_VOCAB_MAX_TOKENS) {
        fprintf(stderr, "[RMDL Vocab] Error: embedded vocabulary declares %u tokens "
                        "(supported: 1..%u)\n", tokenCount, RMDL_VOCAB_MAX_TOKENS);
        return NULL;
    }

    uint32_t magic; memcpy(&magic, data, 4);
    if (magic != RMDL_VOCAB_MAGIC) return NULL;
    int32_t eos; memcpy(&eos, data + 4, 4);
    int32_t bos; memcpy(&bos, data + 8, 4);
    size_t cur = 12;

    RmdlVocab* vocab = (RmdlVocab*)calloc(1, sizeof(RmdlVocab));
    if (!vocab) return NULL;

    vocab->count = (int32_t)tokenCount;
    vocab->eos_id = eos;
    vocab->bos_id = bos;
    vocab->id_to_token = (char**)rudy_ck_calloc(tokenCount, sizeof(char*));

    uint32_t cap = vocabHashCapacity(tokenCount);
    if (!vocab->id_to_token || cap == 0) {
        fprintf(stderr, "[RMDL Vocab] Error: cannot allocate the token table (%u tokens)\n",
                tokenCount);
        rmdlVocabFree(vocab);
        return NULL;
    }
    vocab->mask = cap - 1;
    vocab->entries = (RmdlVocabEntry*)rudy_ck_calloc(cap, sizeof(RmdlVocabEntry));
    if (!vocab->entries) {
        fprintf(stderr, "[RMDL Vocab] Error: cannot allocate the token hash table\n");
        rmdlVocabFree(vocab);
        return NULL;
    }

    for (uint32_t i = 0; i < tokenCount; i++) {
        /* The section length is the only bound on how far the length prefixes
         * and payloads may reach: check the remaining bytes, never `cur + n`. */
        if (cur > (size_t)byteLen || (size_t)byteLen - cur < 2) {
            rmdlVocabFree(vocab);
            return NULL;
        }
        uint16_t slen; memcpy(&slen, data + cur, 2);
        cur += 2;
        if ((size_t)byteLen - cur < (size_t)slen) {
            rmdlVocabFree(vocab);
            return NULL;
        }

        size_t sbytes = 0;
        if (!rudy_ck_add((size_t)slen, 1, &sbytes)) {
            rmdlVocabFree(vocab);
            return NULL;
        }
        char* s = (char*)malloc(sbytes);
        if (!s) {
            fprintf(stderr, "[RMDL Vocab] Error: cannot allocate token %u\n", i);
            rmdlVocabFree(vocab);
            return NULL;
        }
        if (slen > 0) memcpy(s, data + cur, slen);
        s[slen] = '\0';
        cur += slen;
        vocab->id_to_token[i] = s;
        if (strcmp(s, "<|im_end|>") == 0 || strcmp(s, "</s>") == 0 ||
            strcmp(s, "<|endoftext|>") == 0 || strcmp(s, "<eos>") == 0 ||
            strcmp(s, "<|eot_id|>") == 0) {
            rmdlVocabAddEosId(vocab, (int32_t)i);
        }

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

    return vocab;
}

RmdlVocab* rmdlVocabLoad(const char* modelFilepath) {
    if (!modelFilepath) return NULL;

    FILE* f = fopen(modelFilepath, "rb");
    if (f) {
        RmdlHeader h;
        if (fread(&h, sizeof(RmdlHeader), 1, f) == 1 && memcmp(h.magic, "RMDL", 4) == 0) {
            if (h.vocabCount > 0 && h.vocabLen > 0) {
                /* The embedded-vocabulary offset is the sum of three
                 * header-declared section lengths: add them with overflow
                 * checks instead of casting weightsLen to int64, which can go
                 * negative for a forged header. */
                size_t vocabOffset = 0;
                bool offsetOk = rudy_ck_add(sizeof(RmdlHeader), (size_t)h.metadataLen, &vocabOffset) &&
                                rudy_ck_add(vocabOffset, (size_t)h.graphLen, &vocabOffset) &&
                                h.weightsLen <= (uint64_t)(SIZE_MAX - vocabOffset);
                if (offsetOk) {
                    vocabOffset += (size_t)h.weightsLen;
                    offsetOk = vocabOffset <= (size_t)INT64_MAX;
                }
                if (offsetOk) {
                    FSEEK64(f, (int64_t)vocabOffset, SEEK_SET);
                }
                RmdlVocab* v = offsetOk ? rmdlVocabDeserialize(f, h.vocabCount, h.vocabLen) : NULL;
                if (!v) {
                    FSEEK64(f, 0, SEEK_END);
                    int64_t fsz = FTELL64(f);
                    /* Trailer layout: [... vocabLen bytes][4-byte length]. */
                    if (fsz > 4 && (uint64_t)h.vocabLen <= (uint64_t)fsz - 4) {
                        FSEEK64(f, fsz - 4 - (int64_t)h.vocabLen, SEEK_SET);
                        v = rmdlVocabDeserialize(f, h.vocabCount, h.vocabLen);
                    }
                }
                fclose(f);
                if (v) {
                    rmdlVocabLoadMergesCompanion(v, modelFilepath);
                    return v;
                }
            }
        }
        fclose(f);
    }

    return rmdlVocabLoadCompanion(modelFilepath);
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
    vocabFreeMerges(vocab);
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

int32_t rmdlVocabLookupMerge(const RmdlVocab* vocab, const char* str, uint32_t len) {
    if (!vocab || !vocab->merges || vocab->n_merges <= 0 || !str || len == 0) return -1;
    uint32_t h = hashString(str, (int)len);
    uint32_t idx = h & vocab->merges_mask;
    uint32_t start = idx;

    while (vocab->merges[idx].str != NULL) {
        if (vocab->merges[idx].hash == h &&
            vocab->merges[idx].len == len &&
            memcmp(vocab->merges[idx].str, str, (size_t)len) == 0) {
            return vocab->merges[idx].rank;
        }
        idx = (idx + 1) & vocab->merges_mask;
        if (idx == start) break;
    }
    return -1;
}

static inline int byteToGpt2Unicode(uint8_t b) {
    if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174) {
        return (int)b;
    }
    if (b <= 32) {
        return 256 + (int)b;
    }
    if (b >= 127 && b <= 160) {
        return 256 + 33 + ((int)b - 127);
    }
    if (b == 173) {
        return 256 + 67;
    }
    return (int)b;
}

static inline int gpt2CodepointToByte(int cp) {
    if ((cp >= 33 && cp <= 126) || (cp >= 161 && cp <= 172) || (cp >= 174 && cp <= 255)) {
        return cp;
    }
    if (cp >= 256 && cp <= 323) {
        int n = cp - 256;
        if (n < 33) return n;
        if (n < 67) return 127 + (n - 33);
        return 173;
    }
    return -1;
}

static inline int utf8NextCodepoint(const char* s, size_t len, size_t* pos, size_t* outCharLen) {
    if (*pos >= len) {
        *outCharLen = 0;
        return -1;
    }
    size_t start = *pos;
    unsigned char c0 = (unsigned char)s[(*pos)++];
    if (c0 < 0x80) {
        *outCharLen = 1;
        return (int)c0;
    } else if ((c0 & 0xE0) == 0xC0) {
        if (*pos < len) {
            unsigned char c1 = (unsigned char)s[(*pos)++];
            *outCharLen = 2;
            return ((c0 & 0x1F) << 6) | (c1 & 0x3F);
        }
    } else if ((c0 & 0xF0) == 0xE0) {
        if (*pos + 1 < len) {
            unsigned char c1 = (unsigned char)s[(*pos)++];
            unsigned char c2 = (unsigned char)s[(*pos)++];
            *outCharLen = 3;
            return ((c0 & 0x0F) << 12) | ((c1 & 0x3F) << 6) | (c2 & 0x3F);
        }
    } else if ((c0 & 0xF8) == 0xF0) {
        if (*pos + 2 < len) {
            unsigned char c1 = (unsigned char)s[(*pos)++];
            unsigned char c2 = (unsigned char)s[(*pos)++];
            unsigned char c3 = (unsigned char)s[(*pos)++];
            *outCharLen = 4;
            return ((c0 & 0x07) << 18) | ((c1 & 0x3F) << 12) | ((c2 & 0x3F) << 6) | (c3 & 0x3F);
        }
    }
    *outCharLen = *pos - start;
    return (int)c0;
}

#define BPE_MAX_SYMBOLS_PER_CHUNK 512

typedef struct {
    int start;
    int len;
} RmdlBpeSymbol;

static void bpeEncodeChunkRankBased(const RmdlVocab* vocab,
                                    const char* chunk, int chunkLen,
                                    int64_t* tokenBuf, int* pTokenCount, int maxTokens) {
    if (chunkLen <= 0 || *pTokenCount >= maxTokens) return;

    RmdlBpeSymbol symbols[BPE_MAX_SYMBOLS_PER_CHUNK];
    int numSymbols = 0;

    int idx = 0;
    while (idx < chunkLen && numSymbols < BPE_MAX_SYMBOLS_PER_CHUNK) {
        unsigned char c = (unsigned char)chunk[idx];
        int charLen = 1;
        if ((c & 0xE0) == 0xC0) charLen = 2;
        else if ((c & 0xF0) == 0xE0) charLen = 3;
        else if ((c & 0xF8) == 0xF0) charLen = 4;
        if (idx + charLen > chunkLen) charLen = chunkLen - idx;

        symbols[numSymbols].start = idx;
        symbols[numSymbols].len = charLen;
        numSymbols++;
        idx += charLen;
    }

    char pairBuf[512];

    while (numSymbols > 1) {
        int bestIdx = -1;
        int bestRank = 2147483647;

        for (int j = 0; j < numSymbols - 1; j++) {
            int l1 = symbols[j].len;
            int l2 = symbols[j + 1].len;
            if (l1 + 1 + l2 < (int)sizeof(pairBuf)) {
                memcpy(pairBuf, chunk + symbols[j].start, l1);
                pairBuf[l1] = ' ';
                memcpy(pairBuf + l1 + 1, chunk + symbols[j + 1].start, l2);
                int pairLen = l1 + 1 + l2;

                int32_t rank = rmdlVocabLookupMerge(vocab, pairBuf, (uint32_t)pairLen);
                if (rank >= 0 && rank < bestRank) {
                    bestRank = rank;
                    bestIdx = j;
                }
            }
        }

        if (bestIdx < 0) break;

        symbols[bestIdx].len += symbols[bestIdx + 1].len;
        for (int j = bestIdx + 1; j < numSymbols - 1; j++) {
            symbols[j] = symbols[j + 1];
        }
        numSymbols--;
    }

    for (int j = 0; j < numSymbols && *pTokenCount < maxTokens; j++) {
        int slen = symbols[j].len;
        const char* sptr = chunk + symbols[j].start;
        int32_t id = rmdlVocabLookup(vocab, sptr, (uint32_t)slen);
        if (id >= 0) {
            tokenBuf[(*pTokenCount)++] = (int64_t)id;
        } else {
            for (int b = 0; b < slen && *pTokenCount < maxTokens; b++) {
                uint8_t byteVal = (uint8_t)sptr[b];
                char bBuf[8];
                snprintf(bBuf, sizeof(bBuf), "<0x%02X>", byteVal);
                int32_t bId = rmdlVocabLookup(vocab, bBuf, (uint32_t)strlen(bBuf));
                if (bId >= 0) {
                    tokenBuf[(*pTokenCount)++] = (int64_t)bId;
                } else {
                    tokenBuf[(*pTokenCount)++] = (int64_t)byteVal;
                }
            }
        }
    }
}

static inline bool isAsciiAlpha(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

static inline bool isAsciiDigit(unsigned char c) {
    return (c >= '0' && c <= '9');
}

static inline bool isAsciiPunct(unsigned char c) {
    return (c >= 33 && c <= 47) || (c >= 58 && c <= 64) || (c >= 91 && c <= 96) || (c >= 123 && c <= 126);
}

static inline bool isBpeWhitespaceMarker(unsigned char c0, unsigned char c1) {
    if (c0 == 0xC4) {
        return (c1 == 0xA0 || c1 == 0x8A || c1 == 0x89 || c1 == 0x8D);
    }
    return false;
}

static void rmdlVocabEncodeChunk(const RmdlVocab* vocab, const char* text, size_t inLen, int64_t* outTokens, int* pCount, int maxTokens) {
    if (inLen == 0 || *pCount >= maxTokens) return;

    /* Convert all input bytes to GPT-2/Qwen BPE Unicode representation. Each
     * byte expands to at most two, plus the NUL: size it with checked math. */
    size_t bpeCap = 0;
    if (!rudy_ck_mul(inLen, 2, &bpeCap) || !rudy_ck_add(bpeCap, 1, &bpeCap)) return;
    char* bpeBuf = (char*)malloc(bpeCap);
    if (!bpeBuf) return;

    size_t bpeLen = 0;
    for (size_t i = 0; i < inLen; i++) {
        uint8_t b = (uint8_t)text[i];
        int cp = byteToGpt2Unicode(b);
        if (cp < 128) {
            bpeBuf[bpeLen++] = (char)cp;
        } else {
            bpeBuf[bpeLen++] = (char)(0xC0 | (cp >> 6));
            bpeBuf[bpeLen++] = (char)(0x80 | (cp & 0x3F));
        }
    }
    bpeBuf[bpeLen] = '\0';

    if (vocab->n_merges > 0) {
        int cIdx = 0;
        while (cIdx < (int)bpeLen && *pCount < maxTokens) {
            int chunkStart = cIdx;
            unsigned char c0 = (unsigned char)bpeBuf[cIdx];
            unsigned char c1 = (cIdx + 1 < (int)bpeLen) ? (unsigned char)bpeBuf[cIdx + 1] : 0;

            // Check leading space Ġ (0xC4 0xA0)
            if (c0 == 0xC4 && c1 == 0xA0) {
                if (cIdx + 2 < (int)bpeLen) {
                    unsigned char n0 = (unsigned char)bpeBuf[cIdx + 2];
                    if (isAsciiAlpha(n0)) {
                        // Word with leading space
                        cIdx += 3;
                        while (cIdx < (int)bpeLen && isAsciiAlpha((unsigned char)bpeBuf[cIdx])) {
                            cIdx++;
                        }
                    } else if (isAsciiPunct(n0)) {
                        // Punctuation with leading space (e.g. " *")
                        cIdx += 3;
                        while (cIdx < (int)bpeLen && isAsciiPunct((unsigned char)bpeBuf[cIdx])) {
                            cIdx++;
                        }
                    } else {
                        // Just the space (e.g. before digit or another space)
                        cIdx += 2;
                    }
                } else {
                    cIdx += 2;
                }
            } else if (isAsciiAlpha(c0)) {
                cIdx++;
                while (cIdx < (int)bpeLen && isAsciiAlpha((unsigned char)bpeBuf[cIdx])) {
                    cIdx++;
                }
            } else if (isAsciiDigit(c0)) {
                cIdx++;
                while (cIdx < (int)bpeLen && isAsciiDigit((unsigned char)bpeBuf[cIdx])) {
                    cIdx++;
                }
            } else if (isAsciiPunct(c0)) {
                cIdx++;
                while (cIdx < (int)bpeLen && isAsciiPunct((unsigned char)bpeBuf[cIdx])) {
                    cIdx++;
                }
            } else if (isBpeWhitespaceMarker(c0, c1)) {
                cIdx += 2;
            } else {
                cIdx++;
            }

            int chunkLen = cIdx - chunkStart;
            bpeEncodeChunkRankBased(vocab, bpeBuf + chunkStart, chunkLen, outTokens, pCount, maxTokens);
        }
    } else {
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

    size_t cap = 0;
    if (!rudy_ck_mul((size_t)tokenCount, 32, &cap) || !rudy_ck_add(cap, 64, &cap)) return NULL;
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
                size_t need = 0;
                if (!rudy_ck_add(len, 2, &need) || !vocabEnsure(&buf, &cap, need)) {
                    free(buf);
                    return NULL;
                }
                buf[len++] = byteVal;
                buf[len] = '\0';
            } else {
                size_t plen = strlen(piece);
                size_t need = 0;
                if (!rudy_ck_mul(plen, 2, &need) || !rudy_ck_add(need, len, &need) ||
                    !rudy_ck_add(need, 32, &need) || !vocabEnsure(&buf, &cap, need)) {
                    free(buf);
                    return NULL;
                }
                /* Convert GPT-2/Qwen BPE unicode codepoints back to raw bytes (producing valid UTF-8) */
                size_t p = 0;
                while (p < plen) {
                    size_t charLen = 0;
                    size_t startByte = p;
                    int cp = utf8NextCodepoint(piece, plen, &p, &charLen);
                    if (cp < 0) break;
                    int b = gpt2CodepointToByte(cp);
                    if (b >= 0) {
                        buf[len++] = (char)(uint8_t)b;
                    } else {
                        for (size_t k = 0; k < charLen; k++) {
                            buf[len++] = piece[startByte + k];
                        }
                    }
                    size_t needCp = 0;
                    if (!rudy_ck_add(len, 16, &needCp) || !vocabEnsure(&buf, &cap, needCp)) {
                        free(buf);
                        return NULL;
                    }
                }
                buf[len] = '\0';
            }
        } else if (tid >= 0 && tid < 256) {
            size_t need = 0;
            if (!rudy_ck_add(len, 2, &need) || !vocabEnsure(&buf, &cap, need)) {
                free(buf);
                return NULL;
            }
            buf[len++] = (char)tid;
            buf[len] = '\0';
        } else {
            char fb[32];
            snprintf(fb, sizeof(fb), "[#%lld]", (long long)tid);
            size_t flen = strlen(fb);
            size_t need = 0;
            if (!rudy_ck_add(len, flen, &need) || !rudy_ck_add(need, 2, &need) ||
                !vocabEnsure(&buf, &cap, need)) {
                free(buf);
                return NULL;
            }
            memcpy(buf + len, fb, flen);
            len += flen;
            buf[len] = '\0';
        }
    }
    return buf;
}

/* ============================================================
 * rmdlLoadArchFromGguf - Parse architecture hyperparameters
 * from the companion GGUF file (same path search as vocab).
 * ============================================================ */

/* Shared helper: resolve companion GGUF path from RMDL path */
static bool resolveCompanionGgufPath(const char* modelFilepath, char* outPath, size_t outSz) {
    if (!modelFilepath || !outPath) return false;

    /* 0. Check source_gguf in RMDL metadata.
     * RmdlHeader (packed, 64 bytes):
     *  [0] magic[4]  [4] version u32  [8] flags u32  [12] timestamp u64
     *  [20] layerCount u32  [24] tensorCount u32  [28] totalElements u64
     *  [36] metadataLen u32  [40] graphLen u32  [44] weightsLen u64
     *  [52] checksum u32  [56] reserved[8]  total=64
     */
    FILE* fRmdl = fopen(modelFilepath, "rb");
    if (fRmdl) {
        uint8_t hdr[64];
        char* mbuf = NULL;
        bool haveSource = false;
        if (fread(hdr, 1, 64, fRmdl) == 64 && memcmp(hdr, "RMDL", 4) == 0) {
            uint32_t ml;
            memcpy(&ml, hdr + 36, 4);
            if (ml > 0 && ml < 65536) {
                mbuf = (char*)malloc(ml + 1);
                if (mbuf && fread(mbuf, 1, ml, fRmdl) == ml) {
                    mbuf[ml] = '\0';
                    char* sg = strstr(mbuf, "source_gguf=");
                    if (sg) {
                        sg += 12;
                        char* semi = strchr(sg, ';');
                        size_t pl = semi ? (size_t)(semi - sg) : strlen(sg);
                        if (pl > 0 && pl < outSz) {
                            memcpy(outPath, sg, pl);
                            outPath[pl] = '\0';
                            haveSource = true;
                        }
                    }
                }
            }
        }
        /* Single cleanup: the header/metadata buffer and the handle are freed
         * exactly once, then the resolved path is validated. The previous code
         * freed both inside the match branch and then again on the fall-through
         * when the referenced GGUF was missing (double free on load). */
        free(mbuf);
        fclose(fRmdl);
        if (haveSource && fileExists(outPath)) return true;
    }

    /* 1. Same dir, .gguf extension */
    strncpy(outPath, modelFilepath, outSz - 1); outPath[outSz - 1] = '\0';
    char* dot = strrchr(outPath, '.');
    if (dot) { strcpy(dot, ".gguf"); if (fileExists(outPath)) return true; }

    /* 2. Scan directory for any *.gguf */
    strncpy(outPath, modelFilepath, outSz - 1); outPath[outSz - 1] = '\0';
    char* sl = strrchr(outPath, '/');
    if (!sl) sl = strrchr(outPath, '\\');
    if (sl) {
        *sl = '\0';
#ifdef _WIN32
        char pat[1024];
        snprintf(pat, sizeof(pat), "%s\\*.gguf", outPath);
        WIN32_FIND_DATAA fd;
        HANDLE h2 = FindFirstFileA(pat, &fd);
        if (h2 != INVALID_HANDLE_VALUE) {
            snprintf(outPath, outSz, "%s\\%s", outPath, fd.cFileName);
            FindClose(h2);
            if (fileExists(outPath)) return true;
        }
#else
        DIR* ggufDir = opendir(outPath);
        if (ggufDir) {
            struct dirent* de;
            while ((de = readdir(ggufDir)) != NULL) {
                size_t nameLen = strlen(de->d_name);
                if (nameLen > 5 && strcmp(de->d_name + nameLen - 5, ".gguf") == 0) {
                    snprintf(outPath, outSz, "%s/%s", outPath, de->d_name);
                    closedir(ggufDir);
                    if (fileExists(outPath)) return true;
                    return false;
                }
            }
            closedir(ggufDir);
        }
#endif
    }
    return false;
}

/* Read architecture hyperparameters from a GGUF file */
RmdlArchParams ggufParseArchParams(const char* ggufPath) {
    RmdlArchParams p;
    memset(&p, 0, sizeof(p));
    p.rope_theta = 10000.0f; /* sensible default */

    FILE* f = fopen(ggufPath, "rb");
    if (!f) return p;

    uint32_t magic = 0, version = 0;
    uint64_t nTensors = 0, nMeta = 0;
    if (fread(&magic, 4, 1, f) != 1 || magic != 0x46554747) { fclose(f); return p; }
    if (fread(&version, 4, 1, f) != 1 ||
        fread(&nTensors, 8, 1, f) != 1 ||
        fread(&nMeta, 8, 1, f) != 1) { fclose(f); return p; }

    for (uint64_t m = 0; m < nMeta; m++) {
        uint64_t klen = 0;
        if (fread(&klen, 8, 1, f) != 1 || klen > 256) break;
        char key[257];
        if (fread(key, 1, (size_t)klen, f) != (size_t)klen) break;
        key[klen] = '\0';

        uint32_t vtype = 0;
        if (fread(&vtype, 4, 1, f) != 1) break;

        if (vtype == 8) { /* string */
            uint64_t sl = 0;
            if (fread(&sl, 8, 1, f) != 1) break;
            if (strcmp(key, "general.architecture") == 0 && sl < sizeof(p.arch)) {
                if (fread(p.arch, 1, (size_t)sl, f) == (size_t)sl) {
                    p.arch[sl] = '\0';
                }
            } else if (!vocabSkip(f, sl, 1)) {
                break;
            }
        } else if (vtype == 4 || vtype == 5) { /* u32/i32 */
            uint32_t uv = 0;
            if (fread(&uv, 4, 1, f) != 1) break;
            if (strstr(key, "embedding_length"))    p.dim = (int64_t)uv;
            else if (strstr(key, "feed_forward_length")) p.intermediate_dim = (int64_t)uv;
            else if (strstr(key, "block_count"))    p.n_layers = (int32_t)uv;
            else if (strstr(key, "head_count_kv"))  p.n_kv_heads = (int32_t)uv;
            else if (strstr(key, "head_count") && !strstr(key, "kv")) p.n_heads = (int32_t)uv;
            else if (strstr(key, "rope.dimension_count")) p.rope_dim = (int32_t)uv;
        } else if (vtype == 10 || vtype == 11) { /* u64/i64 */
            uint64_t uv = 0;
            if (fread(&uv, 8, 1, f) != 1) break;
            if (strstr(key, "embedding_length"))    p.dim = (int64_t)uv;
            else if (strstr(key, "feed_forward_length")) p.intermediate_dim = (int64_t)uv;
            else if (strstr(key, "block_count"))    p.n_layers = (int32_t)(uint32_t)uv;
            else if (strstr(key, "head_count_kv"))  p.n_kv_heads = (int32_t)(uint32_t)uv;
            else if (strstr(key, "head_count") && !strstr(key, "kv")) p.n_heads = (int32_t)(uint32_t)uv;
            else if (strstr(key, "rope.dimension_count")) p.rope_dim = (int32_t)(uint32_t)uv;
        } else if (vtype == 6) { /* f32 */
            float fv = 0.0f;
            if (fread(&fv, 4, 1, f) != 1) break;
            if (strstr(key, "rope.freq_base")) p.rope_theta = fv;
        } else if (vtype == 12) { /* f64 */
            double dv = 0.0;
            if (fread(&dv, 8, 1, f) != 1) break;
            if (strstr(key, "rope.freq_base")) p.rope_theta = (float)dv;
        } else if (vtype == 0 || vtype == 1 || vtype == 7) {
            if (!vocabSkip(f, 1, 1)) break;
        } else if (vtype == 2 || vtype == 3) {
            if (!vocabSkip(f, 1, 2)) break;
        } else if (vtype == 9) { /* array */
            uint32_t etype = 0; uint64_t alen = 0;
            if (fread(&etype, 4, 1, f) != 1 || fread(&alen, 8, 1, f) != 1) break;
            if (strstr(key, "tokenizer.ggml.tokens")) p.vocab_size = (int64_t)alen;
            if (etype == 8) {
                for (uint64_t a = 0; a < alen; a++) {
                    uint64_t sl2 = 0;
                    if (fread(&sl2, 8, 1, f) != 1) break;
                    if (!vocabSkip(f, sl2, 1)) break;
                }
            } else if (etype == 4 || etype == 5 || etype == 6) {
                if (!vocabSkip(f, alen, 4)) break;
            } else if (etype == 10 || etype == 11 || etype == 12) {
                if (!vocabSkip(f, alen, 8)) break;
            } else if (etype == 0 || etype == 1 || etype == 7) {
                if (!vocabSkip(f, alen, 1)) break;
            } else if (etype == 2 || etype == 3) {
                if (!vocabSkip(f, alen, 2)) break;
            }
        } else {
            if (!vocabSkip(f, 1, 4)) break;
        }
    }
    fclose(f);

    /* Derive head_dim from available info */
    if (p.n_heads > 0 && p.dim > 0) p.head_dim = (int32_t)(p.dim / p.n_heads);
    if (p.rope_dim > 0 && p.head_dim <= 0) p.head_dim = p.rope_dim;
    /* Mark as valid when we have at least dim + n_layers */
    p.valid = (p.dim > 0 && p.n_layers > 0);
    return p;
}

RmdlArchParams rmdlLoadArchFromGguf(const char* modelFilepath) {
    RmdlArchParams empty;
    memset(&empty, 0, sizeof(empty));
    char ggufPath[1024];
    if (!resolveCompanionGgufPath(modelFilepath, ggufPath, sizeof(ggufPath))) return empty;
    fprintf(stderr, "[RMDL Arch] Loading arch params from: %s\n", ggufPath);
    return ggufParseArchParams(ggufPath);
}

