#include "rudy/ai/native/tokenizer.h"
#include "rudy_tensor_mmap_adapter.h"
#include "unicode_tables.h"

#include <assert.h>
#include <ctype.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define RUDY_GGUF_MAGIC 0x46554747 // "GGUF" in little-endian

// =============================================================================
// 1. Hash & String Helpers
// =============================================================================

static inline uint32_t hash_string(const char* str, uint32_t len) {
    uint32_t h = 2166136261u;
    for (uint32_t i = 0; i < len; i++) {
        h ^= (uint8_t)str[i];
        h *= 16777619u;
    }
    return h;
}

// Strict UTF-8 validator (rejects truncated bytes, invalid continuations, overlong encodings, surrogates)
static bool utf8_validate(const uint8_t* s, size_t len) {
    size_t i = 0;
    while (i < len) {
        uint8_t c = s[i];
        if (c < 0x80) {
            i++;
            continue;
        }
        if ((c & 0xE0) == 0xC0) {
            if (c < 0xC2 || i + 1 >= len || (s[i + 1] & 0xC0) != 0x80) return false;
            i += 2;
        } else if ((c & 0xF0) == 0xE0) {
            if (i + 2 >= len || (s[i + 1] & 0xC0) != 0x80 || (s[i + 2] & 0xC0) != 0x80) return false;
            if ((c == 0xE0 && s[i + 1] < 0xA0) || (c == 0xED && s[i + 1] > 0x9F)) return false;
            i += 3;
        } else if ((c & 0xF8) == 0xF0) {
            if (i + 3 >= len || (s[i + 1] & 0xC0) != 0x80 || (s[i + 2] & 0xC0) != 0x80 || (s[i + 3] & 0xC0) != 0x80) return false;
            if (c > 0xF4 || (c == 0xF0 && s[i + 1] < 0x90) || (c == 0xF4 && s[i + 1] > 0x8F)) return false;
            i += 4;
        } else {
            return false;
        }
    }
    return true;
}

static inline uint32_t utf8_next_codepoint(const char* s, size_t len, size_t* pos, size_t* char_len) {
    if (*pos >= len) {
        *char_len = 0;
        return 0;
    }
    size_t start = *pos;
    uint8_t c0 = (uint8_t)s[(*pos)++];
    if (c0 < 0x80) {
        *char_len = 1;
        return c0;
    } else if ((c0 & 0xE0) == 0xC0 && *pos < len) {
        uint8_t c1 = (uint8_t)s[(*pos)++];
        *char_len = 2;
        return ((c0 & 0x1F) << 6) | (c1 & 0x3F);
    } else if ((c0 & 0xF0) == 0xE0 && *pos + 1 < len) {
        uint8_t c1 = (uint8_t)s[(*pos)++];
        uint8_t c2 = (uint8_t)s[(*pos)++];
        *char_len = 3;
        return ((c0 & 0x0F) << 12) | ((c1 & 0x3F) << 6) | (c2 & 0x3F);
    } else if ((c0 & 0xF8) == 0xF0 && *pos + 2 < len) {
        uint8_t c1 = (uint8_t)s[(*pos)++];
        uint8_t c2 = (uint8_t)s[(*pos)++];
        uint8_t c3 = (uint8_t)s[(*pos)++];
        *char_len = 4;
        return ((c0 & 0x07) << 18) | ((c1 & 0x3F) << 12) | ((c2 & 0x3F) << 6) | (c3 & 0x3F);
    }
    *char_len = *pos - start;
    return c0;
}

static inline size_t codepoint_to_utf8(uint32_t cp, char* out) {
    if (cp < 0x80) {
        out[0] = (char)cp;
        return 1;
    } else if (cp < 0x800) {
        out[0] = (char)(0xC0 | (cp >> 6));
        out[1] = (char)(0x80 | (cp & 0x3F));
        return 2;
    } else if (cp < 0x10000) {
        out[0] = (char)(0xE0 | (cp >> 12));
        out[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
        out[2] = (char)(0x80 | (cp & 0x3F));
        return 3;
    } else if (cp < 0x110000) {
        out[0] = (char)(0xF0 | (cp >> 18));
        out[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
        out[2] = (char)(0x80 | ((cp >> 6) & 0x3F));
        out[3] = (char)(0x80 | (cp & 0x3F));
        return 4;
    }
    return 0;
}

// =============================================================================
// 2. Unicode Character Properties (Binary Search)
// =============================================================================

static bool is_in_range(const RudyUnicodeRange* ranges, size_t count, uint32_t cp) {
    size_t low = 0, high = count;
    while (low < high) {
        size_t mid = low + (high - low) / 2;
        if (cp < ranges[mid].first) {
            high = mid;
        } else if (cp > ranges[mid].last) {
            low = mid + 1;
        } else {
            return true;
        }
    }
    return false;
}

static inline bool is_unicode_letter(uint32_t cp) {
    if (cp < 128) return (cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z');
    return is_in_range(k_unicode_letters, sizeof(k_unicode_letters) / sizeof(k_unicode_letters[0]), cp);
}

static inline bool is_unicode_number(uint32_t cp) {
    if (cp < 128) return (cp >= '0' && cp <= '9');
    return is_in_range(k_unicode_numbers, sizeof(k_unicode_numbers) / sizeof(k_unicode_numbers[0]), cp);
}

static inline bool is_unicode_whitespace(uint32_t cp) {
    if (cp < 128) return cp == ' ' || cp == '\t' || cp == '\r' || cp == '\n' || cp == '\v' || cp == '\f';
    return is_in_range(k_unicode_spaces, sizeof(k_unicode_spaces) / sizeof(k_unicode_spaces[0]), cp);
}

static inline uint32_t to_lower_cp(uint32_t cp) {
    if (cp >= 'A' && cp <= 'Z') return cp + 32;
    return cp;
}

// =============================================================================
// 3. ByteLevel BPE Mapping & Inverse
// =============================================================================

static inline int byte_to_gpt2_unicode(uint8_t b) {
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

static inline int gpt2_unicode_to_byte(int cp) {
    if ((cp >= 33 && cp <= 126) || (cp >= 161 && cp <= 172) || (cp >= 174 && cp <= 255)) {
        return cp;
    }
    if (cp >= 256 && cp <= 323) {
        int n = cp - 256;
        if (n <= 32) return n;
        if (n < 67) return 127 + (n - 33);
        return 173;
    }
    return -1;
}

// =============================================================================
// 4. Pre-Tokenizer Regex Splitter (Llama-3 Profile)
// =============================================================================

typedef struct PreTokenChunk {
    size_t byte_offset;
    size_t byte_len;
} PreTokenChunk;

static bool split_llama3(const char* text, size_t text_len,
                         PreTokenChunk** out_chunks, size_t* out_chunk_count) {
    if (!text || text_len == 0) {
        *out_chunks = NULL;
        *out_chunk_count = 0;
        return true;
    }

    // First decode all codepoints and track their byte offsets
    size_t max_cpts = text_len + 8;
    uint32_t* cpts = (uint32_t*)malloc(max_cpts * sizeof(uint32_t));
    size_t* offsets = (size_t*)malloc(max_cpts * sizeof(size_t));
    if (!cpts || !offsets) {
        free(cpts);
        free(offsets);
        return false;
    }

    size_t pos = 0;
    size_t num_cpts = 0;
    while (pos < text_len) {
        offsets[num_cpts] = pos;
        size_t clen = 0;
        uint32_t cp = utf8_next_codepoint(text, text_len, &pos, &clen);
        cpts[num_cpts++] = cp;
    }
    offsets[num_cpts] = text_len;

    // Allocate chunks array
    size_t chunk_cap = num_cpts + 16;
    PreTokenChunk* chunks = (PreTokenChunk*)malloc(chunk_cap * sizeof(PreTokenChunk));
    if (!chunks) {
        free(cpts);
        free(offsets);
        return false;
    }
    size_t chunk_count = 0;

    size_t cpos = 0;
    while (cpos < num_cpts) {
        size_t cstart = cpos;
        uint32_t cpt = cpts[cpos];

        // 1. Contractions: (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (cpt == 39 && cpos + 1 < num_cpts) { // '\''
            uint32_t c1 = to_lower_cp(cpts[cpos + 1]);
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                cpos += 2;
                chunks[chunk_count].byte_offset = offsets[cstart];
                chunks[chunk_count++].byte_len = offsets[cpos] - offsets[cstart];
                continue;
            }
            if (cpos + 2 < num_cpts) {
                uint32_t c2 = to_lower_cp(cpts[cpos + 2]);
                if ((c1 == 'r' && c2 == 'e') ||
                    (c1 == 'v' && c2 == 'e') ||
                    (c1 == 'l' && c2 == 'l')) {
                    cpos += 3;
                    chunks[chunk_count].byte_offset = offsets[cstart];
                    chunks[chunk_count++].byte_len = offsets[cpos] - offsets[cstart];
                    continue;
                }
            }
        }

        // 2. [^\r\n\p{L}\p{N}]?\p{L}+
        if (cpt != '\r' && cpt != '\n' && !is_unicode_number(cpt)) {
            if (is_unicode_letter(cpt)) {
                cpos++;
                while (cpos < num_cpts && is_unicode_letter(cpts[cpos])) {
                    cpos++;
                }
                chunks[chunk_count].byte_offset = offsets[cstart];
                chunks[chunk_count++].byte_len = offsets[cpos] - offsets[cstart];
                continue;
            } else if (cpos + 1 < num_cpts && is_unicode_letter(cpts[cpos + 1])) {
                cpos += 2;
                while (cpos < num_cpts && is_unicode_letter(cpts[cpos])) {
                    cpos++;
                }
                chunks[chunk_count].byte_offset = offsets[cstart];
                chunks[chunk_count++].byte_len = offsets[cpos] - offsets[cstart];
                continue;
            }
        }

        // 3. \p{N}{1,3}
        if (is_unicode_number(cpt)) {
            size_t count = 0;
            while (cpos < num_cpts && is_unicode_number(cpts[cpos]) && count < 3) {
                cpos++;
                count++;
            }
            chunks[chunk_count].byte_offset = offsets[cstart];
            chunks[chunk_count++].byte_len = offsets[cpos] - offsets[cstart];
            continue;
        }

        // 4. ?[^\s\p{L}\p{N}]+[\r\n]*
        size_t p2 = cpos;
        if (cpt == ' ' && cpos + 1 < num_cpts) {
            p2 = cpos + 1;
        }
        uint32_t cpt2 = cpts[p2];
        if (!is_unicode_whitespace(cpt2) && !is_unicode_letter(cpt2) && !is_unicode_number(cpt2)) {
            cpos = p2;
            while (cpos < num_cpts && !is_unicode_whitespace(cpts[cpos]) &&
                   !is_unicode_letter(cpts[cpos]) && !is_unicode_number(cpts[cpos])) {
                cpos++;
            }
            while (cpos < num_cpts && (cpts[cpos] == '\r' || cpts[cpos] == '\n')) {
                cpos++;
            }
            chunks[chunk_count].byte_offset = offsets[cstart];
            chunks[chunk_count++].byte_len = offsets[cpos] - offsets[cstart];
            continue;
        }

        // Whitespace handling
        size_t ws_count = 0;
        int64_t last_rn = -1;
        while (cpos + ws_count < num_cpts && is_unicode_whitespace(cpts[cpos + ws_count])) {
            if (cpts[cpos + ws_count] == '\r' || cpts[cpos + ws_count] == '\n') {
                last_rn = (int64_t)(cpos + ws_count);
            }
            ws_count++;
        }

        // 5. \s*[\r\n]+
        if (last_rn != -1) {
            cpos = (size_t)(last_rn + 1);
            chunks[chunk_count].byte_offset = offsets[cstart];
            chunks[chunk_count++].byte_len = offsets[cpos] - offsets[cstart];
            continue;
        }

        // 6. \s+(?!\S) : if multiple whitespaces followed by non-whitespace, leave the last one
        if (ws_count > 1 && cpos + ws_count < num_cpts) {
            cpos += ws_count - 1;
            chunks[chunk_count].byte_offset = offsets[cstart];
            chunks[chunk_count++].byte_len = offsets[cpos] - offsets[cstart];
            continue;
        }

        // 7. \s+ : general whitespace
        if (ws_count > 0) {
            cpos += ws_count;
            chunks[chunk_count].byte_offset = offsets[cstart];
            chunks[chunk_count++].byte_len = offsets[cpos] - offsets[cstart];
            continue;
        }

        // Fallback: 1 codepoint
        cpos++;
        chunks[chunk_count].byte_offset = offsets[cstart];
        chunks[chunk_count++].byte_len = offsets[cpos] - offsets[cstart];
    }

    free(cpts);
    free(offsets);

    *out_chunks = chunks;
    *out_chunk_count = chunk_count;
    return true;
}

// Pre-Tokenizer Regex Splitter (LFM2 Profile: (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)
static inline bool split_lfm2(const char* text, size_t text_len,
                              PreTokenChunk** out_chunks, size_t* out_chunk_count) {
    return split_llama3(text, text_len, out_chunks, out_chunk_count);
}

// =============================================================================
// 5. Hash Table Lookups (Vocab & Merges)
// =============================================================================

static int32_t vocab_lookup(const RudyNativeTokenizer* tok, const char* str, uint32_t len) {
    if (!tok || !tok->vocab_table || len == 0) return -1;
    uint32_t h = hash_string(str, len);
    uint32_t idx = h & tok->vocab_mask;
    for (uint32_t probe = 0; probe <= tok->vocab_mask; probe++) {
        const RudyNativeVocabEntry* e = &tok->vocab_table[idx];
        if (e->str == NULL) return -1;
        if (e->len == len && e->hash == h && memcmp(e->str, str, len) == 0) {
            return e->id;
        }
        idx = (idx + 1) & tok->vocab_mask;
    }
    return -1;
}

static int32_t merge_lookup(const RudyNativeTokenizer* tok, const char* pair_str, uint32_t len) {
    if (!tok || !tok->merges_table || len == 0) return INT32_MAX;
    uint32_t h = hash_string(pair_str, len);
    uint32_t idx = h & tok->merges_mask;
    for (uint32_t probe = 0; probe <= tok->merges_mask; probe++) {
        const RudyNativeMergeEntry* e = &tok->merges_table[idx];
        if (e->pair_str == NULL) return INT32_MAX;
        if (e->len == len && e->hash == h && memcmp(e->pair_str, pair_str, len) == 0) {
            return e->rank;
        }
        idx = (idx + 1) & tok->merges_mask;
    }
    return INT32_MAX;
}

// =============================================================================
// 6. BPE Chunk Encoder
// =============================================================================

typedef struct BpeSymbol {
    char str[256];
    uint32_t len;
} BpeSymbol;

static bool bpe_encode_chunk(const RudyNativeTokenizer* tok,
                             const char* chunk, size_t chunk_len,
                             int32_t* out_tokens, size_t* out_count, size_t max_tokens) {
    if (chunk_len == 0) return true;
    if (*out_count >= max_tokens) return false;

    // Convert raw UTF-8 bytes to ByteLevel unicode characters
    BpeSymbol local_symbols[128];
    BpeSymbol* symbols = local_symbols;
    size_t num_symbols = chunk_len;

    if (num_symbols > 128) {
        if (num_symbols > SIZE_MAX / sizeof(BpeSymbol)) return false;
        symbols = (BpeSymbol*)malloc(num_symbols * sizeof(BpeSymbol));
        if (!symbols) return false;
    }

    for (size_t i = 0; i < chunk_len; i++) {
        uint8_t b = (uint8_t)chunk[i];
        int cp = byte_to_gpt2_unicode(b);
        char ubuf[8];
        size_t ulen = codepoint_to_utf8((uint32_t)cp, ubuf);
        memcpy(symbols[i].str, ubuf, ulen);
        symbols[i].str[ulen] = '\0';
        symbols[i].len = (uint32_t)ulen;
    }

    if (tok->ignore_merges) {
        char whole_chunk[2048];
        size_t whole_len = 0;
        bool fits = true;
        for (size_t i = 0; i < num_symbols; i++) {
            if (sizeof(whole_chunk) - 1 - whole_len >= symbols[i].len) {
                memcpy(whole_chunk + whole_len, symbols[i].str, symbols[i].len);
                whole_len += symbols[i].len;
            } else {
                fits = false;
                break;
            }
        }
        if (fits) {
            whole_chunk[whole_len] = '\0';
            int32_t direct_id = vocab_lookup(tok, whole_chunk, (uint32_t)whole_len);
            if (direct_id >= 0) {
                if (symbols != local_symbols) free(symbols);
                if (*out_count >= max_tokens) return false;
                out_tokens[(*out_count)++] = direct_id;
                return true;
            }
        }
    }

    // Repeatedly merge adjacent pair with lowest rank
    char pair_buf[512];
    while (num_symbols > 1) {
        int32_t best_rank = INT32_MAX;
        int best_idx = -1;

        for (size_t i = 0; i < num_symbols - 1; i++) {
            size_t l1 = symbols[i].len;
            size_t l2 = symbols[i + 1].len;
            if (l1 + 1 + l2 < sizeof(pair_buf) && (l1 + l2 < sizeof(symbols[i].str))) {
                memcpy(pair_buf, symbols[i].str, l1);
                pair_buf[l1] = ' ';
                memcpy(pair_buf + l1 + 1, symbols[i + 1].str, l2);
                uint32_t pair_len = (uint32_t)(l1 + 1 + l2);
                pair_buf[pair_len] = '\0';

                int32_t rank = merge_lookup(tok, pair_buf, pair_len);
                if (rank < best_rank) {
                    best_rank = rank;
                    best_idx = (int)i;
                }
            }
        }

        if (best_idx < 0 || best_rank == INT32_MAX) break;

        // Merge symbols[best_idx] and symbols[best_idx + 1]
        size_t combined_len = symbols[best_idx].len + symbols[best_idx + 1].len;
        if (combined_len < sizeof(symbols[best_idx].str)) {
            memcpy(symbols[best_idx].str + symbols[best_idx].len,
                   symbols[best_idx + 1].len ? symbols[best_idx + 1].str : "",
                   symbols[best_idx + 1].len);
            symbols[best_idx].len = (uint32_t)combined_len;
            symbols[best_idx].str[combined_len] = '\0';

            // Shift remaining symbols
            for (size_t i = (size_t)(best_idx + 1); i < num_symbols - 1; i++) {
                symbols[i] = symbols[i + 1];
            }
            num_symbols--;
        } else {
            break;
        }
    }

    // Convert merged symbols to token IDs
    for (size_t i = 0; i < num_symbols; i++) {
        int32_t id = vocab_lookup(tok, symbols[i].str, symbols[i].len);
        if (id >= 0) {
            if (*out_count >= max_tokens) {
                if (symbols != local_symbols) free(symbols);
                return false;
            }
            out_tokens[(*out_count)++] = id;
        } else {
            // Byte fallback: decode symbol characters back to bytes and lookup byte tokens
            size_t p = 0;
            while (p < symbols[i].len) {
                size_t clen = 0;
                uint32_t cp = utf8_next_codepoint(symbols[i].str, symbols[i].len, &p, &clen);
                int b = gpt2_unicode_to_byte((int)cp);
                if (b >= 0 && b < 256) {
                    if (*out_count >= max_tokens) {
                        if (symbols != local_symbols) free(symbols);
                        return false;
                    }
                    int32_t byte_id = tok->byte_to_token_id[b];
                    out_tokens[(*out_count)++] = (byte_id >= 0) ? byte_id : (int32_t)b;
                }
            }
        }
    }

    if (symbols != local_symbols) {
        free(symbols);
    }
    return true;
}

// Bounded memory buffer reader for zero-TOCTOU GGUF parsing
typedef struct RudyGGUFReader {
    const uint8_t* data;
    size_t size;
    size_t pos;
    bool error;
} RudyGGUFReader;

static inline bool r_read(RudyGGUFReader* r, void* dst, size_t len) {
    if (!r || r->error || !dst) return false;
    if (len > r->size - r->pos) {
        r->error = true;
        return false;
    }
    memcpy(dst, r->data + r->pos, len);
    r->pos += len;
    return true;
}

static inline bool r_skip(RudyGGUFReader* r, size_t len) {
    if (!r || r->error) return false;
    if (len > r->size - r->pos) {
        r->error = true;
        return false;
    }
    r->pos += len;
    return true;
}

static inline bool r_read_u8(RudyGGUFReader* r, uint8_t* val) {
    return r_read(r, val, 1);
}

static inline bool r_read_u32(RudyGGUFReader* r, uint32_t* val) {
    return r_read(r, val, 4);
}

static inline bool r_read_i32(RudyGGUFReader* r, int32_t* val) {
    return r_read(r, val, 4);
}

static inline bool r_read_u64(RudyGGUFReader* r, uint64_t* val) {
    return r_read(r, val, 8);
}

static inline bool r_read_i64(RudyGGUFReader* r, int64_t* val) {
    return r_read(r, val, 8);
}

// Scalar size for GGUF metadata value types
static unsigned gguf_scalar_size(uint32_t type) {
    switch (type) {
        case 0: // UINT8
        case 1: // INT8
        case 7: // BOOL
            return 1;
        case 2: // UINT16
        case 3: // INT16
            return 2;
        case 4: // UINT32
        case 5: // INT32
        case 6: // FLOAT32
            return 4;
        case 10: // UINT64
        case 11: // INT64
        case 12: // FLOAT64
            return 8;
        default:
            return 0;
    }
}

// =============================================================================
// 7. Public API: Load & Free
// =============================================================================

const char* rudy_native_pre_profile_name(RudyNativePreTokenizerProfile profile) {
    switch (profile) {
        case RUDY_NATIVE_PRE_PROFILE_LLAMA3: return "llama3";
        case RUDY_NATIVE_PRE_PROFILE_GPT2: return "gpt2";
        case RUDY_NATIVE_PRE_PROFILE_DEFAULT: return "default";
        case RUDY_NATIVE_PRE_PROFILE_LFM2: return "lfm2";
        default: return "unknown";
    }
}

bool rudy_native_tokenizer_is_special_token(const RudyNativeTokenizer* tok, int32_t token_id) {
    if (!tok || !tok->is_loaded || token_id < 0 || (uint32_t)token_id >= tok->vocab_size) return false;
    if (tok->token_types != NULL) {
        if ((uint32_t)token_id >= tok->token_types_count) return false;
        int32_t tt = tok->token_types[token_id];
        return (tt == 3 || tt == 4);
    }
    const char* s = tok->id_to_token[token_id];
    uint32_t slen = tok->token_lens[token_id];
    return (s && slen >= 3 && s[0] == '<' && s[slen - 1] == '>');
}

int32_t rudy_native_tokenizer_token_type(const RudyNativeTokenizer* tok, int32_t token_id) {
    if (!tok || !tok->is_loaded || token_id < 0 || (uint32_t)token_id >= tok->vocab_size) return -1;
    if (tok->token_types != NULL) {
        if ((uint32_t)token_id >= tok->token_types_count) return -1;
        return tok->token_types[token_id];
    }
    return -1;
}

static int compare_special_tokens_len_desc(const void* a, const void* b) {
    const RudyNativeSpecialToken* sa = (const RudyNativeSpecialToken*)a;
    const RudyNativeSpecialToken* sb = (const RudyNativeSpecialToken*)b;
    if (sb->len != sa->len) {
        return (sb->len > sa->len) ? 1 : -1;
    }
    return (sa->id < sb->id) ? -1 : (sa->id > sb->id ? 1 : 0);
}

bool rudy_native_tokenizer_load_gguf(const char* gguf_path, RudyNativeTokenizer* out_tok) {
    if (!gguf_path || !out_tok) return false;
    memset(out_tok, 0, sizeof(RudyNativeTokenizer));

    strncpy(out_tok->model_path, gguf_path, sizeof(out_tok->model_path) - 1);
    out_tok->model_type = RUDY_NATIVE_TOKENIZER_MODEL_UNKNOWN;
    out_tok->pre_profile = RUDY_NATIVE_PRE_PROFILE_UNKNOWN;
    out_tok->bos_token_id = -1;
    out_tok->eos_token_id = -1;
    out_tok->pad_token_id = -1;
    out_tok->unk_token_id = -1;
    out_tok->eot_token_id = -1;

    for (int b = 0; b < 256; b++) {
        out_tok->byte_to_token_id[b] = -1;
    }

    RudyMappedFile mfile;
    memset(&mfile, 0, sizeof(mfile));
    if (!rudy_mapped_file_open(&mfile, gguf_path)) {
        return false;
    }

    // Validate GGUF Header size
    if (mfile.size < 24) {
        rudy_mapped_file_close(&mfile);
        return false;
    }

    RudyGGUFReader reader;
    reader.data = (const uint8_t*)mfile.address;
    reader.size = (size_t)mfile.size;
    reader.pos = 0;
    reader.error = false;

    uint32_t magic = 0;
    uint32_t version = 0;
    uint64_t tensor_count = 0;
    uint64_t kv_count = 0;

    if (!r_read_u32(&reader, &magic) ||
        !r_read_u32(&reader, &version) ||
        !r_read_u64(&reader, &tensor_count) ||
        !r_read_u64(&reader, &kv_count)) {
        rudy_mapped_file_close(&mfile);
        return false;
    }

    (void)tensor_count;

    if (magic != RUDY_GGUF_MAGIC || (version != 2 && version != 3)) {
        rudy_mapped_file_close(&mfile);
        return false;
    }

    bool found_tokens = false;
    bool found_merges = false;
    bool had_unrecognized_pre = false;

    // Scan metadata KV pairs with strictly bounded, aligned operations
    for (uint64_t i = 0; i < kv_count; i++) {
        uint64_t klen = 0;
        if (!r_read_u64(&reader, &klen)) goto fail_cleanup;
        if (klen == 0 || klen > 256 || klen > reader.size - reader.pos) goto fail_cleanup;

        char key_buf[128];
        if (klen < sizeof(key_buf)) {
            if (!r_read(&reader, key_buf, (size_t)klen)) goto fail_cleanup;
            key_buf[klen] = '\0';
        } else {
            if (!r_skip(&reader, (size_t)klen)) goto fail_cleanup;
            key_buf[0] = '\0';
        }

        uint32_t vtype = 0;
        if (!r_read_u32(&reader, &vtype)) goto fail_cleanup;

        if (strcmp(key_buf, "tokenizer.ggml.tokens") == 0 && vtype == 9) {
            if (found_tokens) goto fail_cleanup; // Duplicate key rejection

            uint32_t etype = 0;
            uint64_t count = 0;
            if (!r_read_u32(&reader, &etype) || !r_read_u64(&reader, &count)) goto fail_cleanup;
            if (etype != 8 || count == 0 || count > 1000000) goto fail_cleanup;

            // If token_types already parsed, enforce exact equality
            if (out_tok->token_types != NULL && out_tok->token_types_count != (uint32_t)count) {
                goto fail_cleanup;
            }

            out_tok->vocab_size = (uint32_t)count;
            if (count > SIZE_MAX / sizeof(char*) || count > SIZE_MAX / sizeof(uint32_t)) {
                goto fail_cleanup;
            }
            out_tok->id_to_token = (char**)calloc((size_t)count, sizeof(char*));
            out_tok->token_lens = (uint32_t*)calloc((size_t)count, sizeof(uint32_t));
            if (!out_tok->id_to_token || !out_tok->token_lens) goto fail_cleanup;

            // Fast hash table: next power of 2 >= count * 2
            uint32_t cap = 16;
            while (cap < (uint32_t)(count * 2)) {
                if (cap > (UINT32_MAX / 2)) goto fail_cleanup;
                cap *= 2;
            }
            out_tok->vocab_table = (RudyNativeVocabEntry*)calloc(cap, sizeof(RudyNativeVocabEntry));
            if (!out_tok->vocab_table) goto fail_cleanup;
            out_tok->vocab_mask = cap - 1;

            out_tok->memory_allocated += (size_t)count * sizeof(char*) +
                                         (size_t)count * sizeof(uint32_t) +
                                         (size_t)cap * sizeof(RudyNativeVocabEntry);

            for (uint64_t j = 0; j < count; j++) {
                uint64_t slen = 0;
                if (!r_read_u64(&reader, &slen)) goto fail_cleanup;
                if (slen > 65536 || slen > reader.size - reader.pos) goto fail_cleanup;

                char* s = (char*)malloc((size_t)slen + 1);
                if (!s) goto fail_cleanup;
                if (slen > 0) {
                    if (!r_read(&reader, s, (size_t)slen)) {
                        free(s);
                        goto fail_cleanup;
                    }
                }
                s[slen] = '\0';

                out_tok->id_to_token[j] = s;
                out_tok->token_lens[j] = (uint32_t)slen;
                out_tok->memory_allocated += (size_t)slen + 1;

                // Insert into vocab hash table with bounded open addressing
                uint32_t h = hash_string(s, (uint32_t)slen);
                uint32_t idx = h & out_tok->vocab_mask;
                uint32_t probes = 0;
                while (out_tok->vocab_table[idx].str != NULL && probes < cap) {
                    idx = (idx + 1) & out_tok->vocab_mask;
                    probes++;
                }
                if (probes >= cap) goto fail_cleanup;

                out_tok->vocab_table[idx].str = s;
                out_tok->vocab_table[idx].len = (uint32_t)slen;
                out_tok->vocab_table[idx].hash = h;
                out_tok->vocab_table[idx].id = (int32_t)j;

                // Track fallback special token IDs
                if (out_tok->bos_token_id < 0) {
                    if (strcmp(s, "<|begin_of_text|>") == 0 || strcmp(s, "<|startoftext|>") == 0) {
                        out_tok->bos_token_id = (int32_t)j;
                    }
                }
                if (out_tok->eos_token_id < 0) {
                    if (strcmp(s, "<|end_of_text|>") == 0 || strcmp(s, "<|im_end|>") == 0) {
                        out_tok->eos_token_id = (int32_t)j;
                    }
                }
                if (out_tok->pad_token_id < 0 && strcmp(s, "<|pad|>") == 0) {
                    out_tok->pad_token_id = (int32_t)j;
                }
                if (out_tok->eot_token_id < 0 && strcmp(s, "<|eot_id|>") == 0) {
                    out_tok->eot_token_id = (int32_t)j;
                }
            }
            found_tokens = true;
        } else if (strcmp(key_buf, "tokenizer.ggml.merges") == 0 && vtype == 9) {
            if (found_merges) goto fail_cleanup; // Duplicate key rejection

            uint32_t etype = 0;
            uint64_t count = 0;
            if (!r_read_u32(&reader, &etype) || !r_read_u64(&reader, &count)) goto fail_cleanup;
            if (etype != 8 || count == 0 || count > 2000000) goto fail_cleanup;

            out_tok->merges_count = (uint32_t)count;
            uint32_t cap = 16;
            while (cap < (uint32_t)(count * 2)) {
                if (cap > (UINT32_MAX / 2)) goto fail_cleanup;
                cap *= 2;
            }
            out_tok->merges_table = (RudyNativeMergeEntry*)calloc(cap, sizeof(RudyNativeMergeEntry));
            if (!out_tok->merges_table) goto fail_cleanup;
            out_tok->merges_mask = cap - 1;
            out_tok->memory_allocated += (size_t)cap * sizeof(RudyNativeMergeEntry);

            for (uint64_t j = 0; j < count; j++) {
                uint64_t slen = 0;
                if (!r_read_u64(&reader, &slen)) goto fail_cleanup;
                if (slen > 65536 || slen > reader.size - reader.pos) goto fail_cleanup;

                char* s = (char*)malloc((size_t)slen + 1);
                if (!s) goto fail_cleanup;
                if (slen > 0) {
                    if (!r_read(&reader, s, (size_t)slen)) {
                        free(s);
                        goto fail_cleanup;
                    }
                }
                s[slen] = '\0';
                out_tok->memory_allocated += (size_t)slen + 1;

                uint32_t h = hash_string(s, (uint32_t)slen);
                uint32_t idx = h & out_tok->merges_mask;
                uint32_t probes = 0;
                while (out_tok->merges_table[idx].pair_str != NULL && probes < cap) {
                    idx = (idx + 1) & out_tok->merges_mask;
                    probes++;
                }
                if (probes >= cap) {
                    free(s);
                    goto fail_cleanup;
                }
                out_tok->merges_table[idx].pair_str = s;
                out_tok->merges_table[idx].len = (uint32_t)slen;
                out_tok->merges_table[idx].hash = h;
                out_tok->merges_table[idx].rank = (int32_t)j;
            }
            found_merges = true;
        } else if (vtype == 8) { // STRING
            uint64_t slen = 0;
            if (!r_read_u64(&reader, &slen)) goto fail_cleanup;
            if (slen > 10000000 || slen > reader.size - reader.pos) goto fail_cleanup;

            if (strcmp(key_buf, "tokenizer.ggml.model") == 0) {
                char model_str[64];
                size_t copy_len = slen < sizeof(model_str) - 1 ? (size_t)slen : sizeof(model_str) - 1;
                if (!r_read(&reader, model_str, copy_len)) goto fail_cleanup;
                model_str[copy_len] = '\0';
                if (!r_skip(&reader, (size_t)(slen - copy_len))) goto fail_cleanup;

                if (strcmp(model_str, "gpt2") == 0) {
                    out_tok->model_type = RUDY_NATIVE_TOKENIZER_MODEL_GPT2;
                } else {
                    out_tok->model_type = RUDY_NATIVE_TOKENIZER_MODEL_UNKNOWN;
                }
            } else if (strcmp(key_buf, "tokenizer.ggml.pre") == 0) {
                size_t copy_len = slen < sizeof(out_tok->pre_name) - 1 ? (size_t)slen : sizeof(out_tok->pre_name) - 1;
                if (!r_read(&reader, out_tok->pre_name, copy_len)) goto fail_cleanup;
                out_tok->pre_name[copy_len] = '\0';
                if (!r_skip(&reader, (size_t)(slen - copy_len))) goto fail_cleanup;

                if (strcmp(out_tok->pre_name, "lfm2") == 0) {
                    out_tok->pre_profile = RUDY_NATIVE_PRE_PROFILE_LFM2;
                } else if (strcmp(out_tok->pre_name, "llama3") == 0 || strcmp(out_tok->pre_name, "llama-3") == 0) {
                    out_tok->pre_profile = RUDY_NATIVE_PRE_PROFILE_LLAMA3;
                } else if (strcmp(out_tok->pre_name, "gpt2") == 0) {
                    out_tok->pre_profile = RUDY_NATIVE_PRE_PROFILE_GPT2;
                } else if (strcmp(out_tok->pre_name, "default") == 0) {
                    out_tok->pre_profile = RUDY_NATIVE_PRE_PROFILE_DEFAULT;
                } else {
                    out_tok->pre_profile = RUDY_NATIVE_PRE_PROFILE_UNKNOWN;
                    had_unrecognized_pre = true;
                }
            } else if (strcmp(key_buf, "tokenizer.chat_template") == 0) {
                size_t copy_len = slen < sizeof(out_tok->chat_template) - 1 ? (size_t)slen : sizeof(out_tok->chat_template) - 1;
                if (!r_read(&reader, out_tok->chat_template, copy_len)) goto fail_cleanup;
                out_tok->chat_template[copy_len] = '\0';
                if (!r_skip(&reader, (size_t)(slen - copy_len))) goto fail_cleanup;
            } else {
                if (!r_skip(&reader, (size_t)slen)) goto fail_cleanup;
            }
        } else if (vtype == 9) { // ARRAY
            uint32_t etype = 0;
            uint64_t count = 0;
            if (!r_read_u32(&reader, &etype) || !r_read_u64(&reader, &count)) goto fail_cleanup;

            if (strcmp(key_buf, "tokenizer.ggml.token_type") == 0 && (etype == 4 || etype == 5)) {
                if (out_tok->token_types != NULL) goto fail_cleanup; // duplicate
                if (count == 0 || count > 1000000) goto fail_cleanup;
                if (found_tokens && (uint32_t)count != out_tok->vocab_size) goto fail_cleanup;
                if (count > SIZE_MAX / sizeof(int32_t) || count > (reader.size - reader.pos) / 4) goto fail_cleanup;

                out_tok->token_types = (int32_t*)malloc((size_t)count * sizeof(int32_t));
                if (!out_tok->token_types) goto fail_cleanup;
                out_tok->token_types_count = (uint32_t)count;
                if (!r_read(&reader, out_tok->token_types, (size_t)count * sizeof(int32_t))) goto fail_cleanup;
                out_tok->memory_allocated += (size_t)count * sizeof(int32_t);
            } else {
                unsigned each = gguf_scalar_size(etype);
                if (each > 0) {
                    if (count > SIZE_MAX / each) goto fail_cleanup;
                    size_t total_bytes = (size_t)count * each;
                    if (!r_skip(&reader, total_bytes)) goto fail_cleanup;
                } else if (etype == 8) { // array of strings
                    for (uint64_t j = 0; j < count; j++) {
                        uint64_t slen = 0;
                        if (!r_read_u64(&reader, &slen)) goto fail_cleanup;
                        if (slen > reader.size - reader.pos) goto fail_cleanup;
                        if (!r_skip(&reader, (size_t)slen)) goto fail_cleanup;
                    }
                } else {
                    goto fail_cleanup;
                }
            }
        } else {
            // Scalar types
            unsigned sz = gguf_scalar_size(vtype);
            if (sz == 0) goto fail_cleanup;

            if (vtype == 4 || vtype == 5) { // UINT32 or INT32
                int32_t ival = 0;
                if (!r_read_i32(&reader, &ival)) goto fail_cleanup;
                if (strcmp(key_buf, "tokenizer.ggml.bos_token_id") == 0) {
                    out_tok->bos_token_id = ival;
                } else if (strcmp(key_buf, "tokenizer.ggml.eos_token_id") == 0) {
                    out_tok->eos_token_id = ival;
                } else if (strcmp(key_buf, "tokenizer.ggml.padding_token_id") == 0) {
                    out_tok->pad_token_id = ival;
                }
            } else if (vtype == 10 || vtype == 11) { // UINT64 or INT64
                int64_t ival64 = 0;
                if (!r_read_i64(&reader, &ival64)) goto fail_cleanup;
                int32_t ival = (ival64 >= -1 && ival64 <= INT32_MAX) ? (int32_t)ival64 : -1;
                if (strcmp(key_buf, "tokenizer.ggml.bos_token_id") == 0) {
                    out_tok->bos_token_id = ival;
                } else if (strcmp(key_buf, "tokenizer.ggml.eos_token_id") == 0) {
                    out_tok->eos_token_id = ival;
                } else if (strcmp(key_buf, "tokenizer.ggml.padding_token_id") == 0) {
                    out_tok->pad_token_id = ival;
                }
            } else if (vtype == 7) { // BOOL
                uint8_t bval = 0;
                if (!r_read_u8(&reader, &bval)) goto fail_cleanup;
                if (strcmp(key_buf, "tokenizer.ggml.add_bos_token") == 0) {
                    out_tok->add_bos = (bval != 0);
                } else if (strcmp(key_buf, "tokenizer.ggml.add_eos_token") == 0) {
                    out_tok->add_eos = (bval != 0);
                }
            } else {
                if (!r_skip(&reader, sz)) goto fail_cleanup;
            }
        }
    }

    rudy_mapped_file_close(&mfile);

    // Fail closed if required metadata is absent or unsupported model
    if (!found_tokens || !found_merges || out_tok->vocab_size == 0 || out_tok->merges_count == 0) {
        rudy_native_tokenizer_free(out_tok);
        return false;
    }

    if (out_tok->model_type == RUDY_NATIVE_TOKENIZER_MODEL_UNKNOWN) {
        rudy_native_tokenizer_free(out_tok);
        return false;
    }

    // Fail closed on explicitly unrecognized pre profile
    if (had_unrecognized_pre || out_tok->pre_profile == RUDY_NATIVE_PRE_PROFILE_UNKNOWN) {
        if (!had_unrecognized_pre && out_tok->pre_name[0] == '\0' &&
            out_tok->model_type == RUDY_NATIVE_TOKENIZER_MODEL_GPT2) {
            out_tok->pre_profile = RUDY_NATIVE_PRE_PROFILE_LLAMA3;
        } else {
            rudy_native_tokenizer_free(out_tok);
            return false;
        }
    }

    // Enforce token_types count equality with vocab_size if token_types is present
    if (out_tok->token_types != NULL) {
        if (out_tok->token_types_count != out_tok->vocab_size) {
            rudy_native_tokenizer_free(out_tok);
            return false;
        }
    }

    if (out_tok->pre_profile == RUDY_NATIVE_PRE_PROFILE_LFM2 ||
        out_tok->pre_profile == RUDY_NATIVE_PRE_PROFILE_LLAMA3) {
        out_tok->ignore_merges = true;
    }

    // Populate special tokens table from vocabulary and token_types (fail-closed, bounded)
    out_tok->special_tokens_count = 0;
    for (uint32_t j = 0; j < out_tok->vocab_size; j++) {
        const char* s = out_tok->id_to_token[j];
        uint32_t slen = out_tok->token_lens[j];
        if (!s || slen == 0) continue;

        bool is_special = false;
        if (out_tok->token_types != NULL) {
            int32_t tt = out_tok->token_types[j];
            if (tt == 3 || tt == 4) { // 3 = CONTROL, 4 = USER_DEFINED
                is_special = true;
            }
        } else {
            if (slen >= 3 && s[0] == '<' && s[slen - 1] == '>') {
                is_special = true;
            }
        }

        if (is_special) {
            if (out_tok->special_tokens_count >= RUDY_NATIVE_TOKENIZER_MAX_SPECIAL) {
                rudy_native_tokenizer_free(out_tok);
                return false;
            }
            if (slen >= sizeof(out_tok->special_tokens[0].str)) {
                rudy_native_tokenizer_free(out_tok);
                return false;
            }
            RudyNativeSpecialToken* sp = &out_tok->special_tokens[out_tok->special_tokens_count++];
            memcpy(sp->str, s, slen);
            sp->str[slen] = '\0';
            sp->len = slen;
            sp->id = (int32_t)j;
        }
    }

    // Sort special tokens descending by length for maximal-munch prefix matching in encoder
    if (out_tok->special_tokens_count > 1) {
        qsort(out_tok->special_tokens, out_tok->special_tokens_count,
              sizeof(RudyNativeSpecialToken), compare_special_tokens_len_desc);
    }

    // Populate direct single-byte tokens table (0..255)
    for (int b = 0; b < 256; b++) {
        int cp = byte_to_gpt2_unicode((uint8_t)b);
        char ubuf[8];
        size_t ulen = codepoint_to_utf8((uint32_t)cp, ubuf);
        ubuf[ulen] = '\0';
        int32_t id = vocab_lookup(out_tok, ubuf, (uint32_t)ulen);
        out_tok->byte_to_token_id[b] = id;
    }

    out_tok->is_loaded = true;
    return true;

fail_cleanup:
    rudy_mapped_file_close(&mfile);
    rudy_native_tokenizer_free(out_tok);
    return false;
}

void rudy_native_tokenizer_free(RudyNativeTokenizer* tok) {
    if (!tok) return;

    if (tok->id_to_token) {
        for (uint32_t i = 0; i < tok->vocab_size; i++) {
            if (tok->id_to_token[i]) {
                free(tok->id_to_token[i]);
            }
        }
        free(tok->id_to_token);
        tok->id_to_token = NULL;
    }

    if (tok->token_lens) {
        free(tok->token_lens);
        tok->token_lens = NULL;
    }

    if (tok->vocab_table) {
        free(tok->vocab_table);
        tok->vocab_table = NULL;
    }

    if (tok->merges_table) {
        for (uint32_t i = 0; i <= tok->merges_mask; i++) {
            if (tok->merges_table[i].pair_str) {
                free((void*)tok->merges_table[i].pair_str);
            }
        }
        free(tok->merges_table);
        tok->merges_table = NULL;
    }

    if (tok->token_types) {
        free(tok->token_types);
        tok->token_types = NULL;
    }

    memset(tok, 0, sizeof(RudyNativeTokenizer));
}

// =============================================================================
// 8. Public API: Encode
// =============================================================================

bool rudy_native_tokenizer_encode(const RudyNativeTokenizer* tok,
                                  const char* text,
                                  int64_t text_len,
                                  int32_t* out_tokens,
                                  size_t max_tokens,
                                  size_t* out_count,
                                  bool add_bos,
                                  bool parse_special) {
    if (!tok || !tok->is_loaded || !text || !out_tokens || !out_count) {
        return false;
    }

    size_t in_len = (text_len >= 0) ? (size_t)text_len : strlen(text);
    *out_count = 0;

    // Strict UTF-8 validation: fail closed on malformed UTF-8 input
    if (!utf8_validate((const uint8_t*)text, in_len)) {
        return false;
    }

    if (add_bos && tok->bos_token_id >= 0) {
        if (*out_count >= max_tokens) return false;
        out_tokens[(*out_count)++] = tok->bos_token_id;
    }

    if (in_len == 0) return true;

    // Process text, separating special tokens if parse_special is enabled
    size_t cursor = 0;
    while (cursor < in_len) {
        bool matched_special = false;

        if (parse_special) {
            for (uint32_t i = 0; i < tok->special_tokens_count; i++) {
                const RudyNativeSpecialToken* sp = &tok->special_tokens[i];
                if (cursor + sp->len <= in_len &&
                    memcmp(text + cursor, sp->str, sp->len) == 0) {
                    if (*out_count >= max_tokens) return false;
                    out_tokens[(*out_count)++] = sp->id;
                    cursor += sp->len;
                    matched_special = true;
                    break;
                }
            }
        }

        if (matched_special) continue;

        // Find next special token boundary or end of text
        size_t seg_start = cursor;
        while (cursor < in_len) {
            bool next_is_special = false;
            if (parse_special) {
                for (uint32_t i = 0; i < tok->special_tokens_count; i++) {
                    const RudyNativeSpecialToken* sp = &tok->special_tokens[i];
                    if (cursor + sp->len <= in_len &&
                        memcmp(text + cursor, sp->str, sp->len) == 0) {
                        next_is_special = true;
                        break;
                    }
                }
            }
            if (next_is_special) break;
            cursor++;
        }

        size_t seg_len = cursor - seg_start;
        if (seg_len == 0) continue;

        // Pre-tokenize segment with profile-specific regex pattern
        PreTokenChunk* chunks = NULL;
        size_t chunk_count = 0;
        bool split_ok = false;
        if (tok->pre_profile == RUDY_NATIVE_PRE_PROFILE_LFM2) {
            split_ok = split_lfm2(text + seg_start, seg_len, &chunks, &chunk_count);
        } else {
            split_ok = split_llama3(text + seg_start, seg_len, &chunks, &chunk_count);
        }
        if (!split_ok) {
            return false;
        }

        for (size_t c = 0; c < chunk_count; c++) {
            const char* chunk_ptr = (text + seg_start) + chunks[c].byte_offset;
            size_t chunk_len = chunks[c].byte_len;
            if (!bpe_encode_chunk(tok, chunk_ptr, chunk_len, out_tokens, out_count, max_tokens)) {
                if (chunks) free(chunks);
                return false;
            }
        }

        if (chunks) free(chunks);
    }

    return true;
}

// =============================================================================
// 9. Public API: Decode
// =============================================================================

static bool safe_grow_buffer(char** pbuf, size_t* pcap, size_t needed_len) {
    size_t cap = *pcap;
    if (needed_len >= cap) {
        size_t new_cap = cap;
        while (new_cap <= needed_len) {
            if (new_cap > SIZE_MAX / 2) {
                if (needed_len >= SIZE_MAX - 1) return false;
                new_cap = needed_len + 1;
                break;
            }
            new_cap *= 2;
        }
        char* new_buf = (char*)realloc(*pbuf, new_cap);
        if (!new_buf) return false;
        *pbuf = new_buf;
        *pcap = new_cap;
    }
    return true;
}

char* rudy_native_tokenizer_decode(const RudyNativeTokenizer* tok,
                                   const int32_t* tokens,
                                   size_t count,
                                   bool skip_special,
                                   size_t* out_len) {
    if (!tok || !tok->is_loaded || !tokens) return NULL;
    if (count > (SIZE_MAX - 64) / 8) return NULL;

    size_t cap = count * 8 + 64;
    char* buf = (char*)malloc(cap);
    if (!buf) return NULL;
    size_t len = 0;

    for (size_t i = 0; i < count; i++) {
        int32_t id = tokens[i];
        if (id < 0 || (uint32_t)id >= tok->vocab_size) continue;

        const char* s = tok->id_to_token[id];
        uint32_t slen = tok->token_lens[id];
        if (!s) continue;

        // Check if special token (e.g. <|startoftext|>, <think>, </think>, etc.)
        if (rudy_native_tokenizer_is_special_token(tok, id)) {
            if (!skip_special) {
                if (!safe_grow_buffer(&buf, &cap, len + slen + 1)) {
                    free(buf);
                    return NULL;
                }
                memcpy(buf + len, s, slen);
                len += slen;
            }
            continue;
        }

        // Regular BPE token: decode GPT-2 unicode codepoints to original bytes
        size_t pos = 0;
        while (pos < slen) {
            size_t clen = 0;
            uint32_t cp = utf8_next_codepoint(s, slen, &pos, &clen);
            int b = gpt2_unicode_to_byte((int)cp);
            if (b >= 0) {
                if (!safe_grow_buffer(&buf, &cap, len + 2)) {
                    free(buf);
                    return NULL;
                }
                buf[len++] = (char)(uint8_t)b;
            }
        }
    }

    buf[len] = '\0';
    if (out_len) *out_len = len;
    return buf;
}

// =============================================================================
// 10. Public API: Streaming Detokenizer
// =============================================================================

void rudy_native_streaming_detokenizer_init(RudyNativeStreamingDetokenizer* sdet,
                                           const RudyNativeTokenizer* tok,
                                           bool skip_special) {
    if (!sdet) return;
    memset(sdet, 0, sizeof(RudyNativeStreamingDetokenizer));
    sdet->tokenizer = tok;
    sdet->skip_special = skip_special;
}

bool rudy_native_streaming_detokenizer_feed(RudyNativeStreamingDetokenizer* sdet,
                                           int32_t token_id,
                                           char* out_buf,
                                           size_t out_max_bytes,
                                           size_t* out_emitted_bytes) {
    if (!sdet || !sdet->tokenizer || !out_buf || !out_emitted_bytes) return false;
    *out_emitted_bytes = 0;

    const RudyNativeTokenizer* tok = sdet->tokenizer;
    if (token_id < 0 || (uint32_t)token_id >= tok->vocab_size) return false;

    const char* s = tok->id_to_token[token_id];
    uint32_t slen = tok->token_lens[token_id];
    if (!s) return false;

    // Special token (e.g. <|startoftext|>, <think>, </think>, etc.)
    if (rudy_native_tokenizer_is_special_token(tok, token_id)) {
        if (!sdet->skip_special) {
            if (*out_emitted_bytes + slen > out_max_bytes) return false;
            memcpy(out_buf + *out_emitted_bytes, s, slen);
            *out_emitted_bytes += slen;
        }
        return true;
    }

    // Convert unicode chars to bytes, feeding into UTF-8 state buffer
    size_t pos = 0;
    while (pos < slen) {
        size_t clen = 0;
        uint32_t cp = utf8_next_codepoint(s, slen, &pos, &clen);
        int b = gpt2_unicode_to_byte((int)cp);
        if (b < 0) continue;

        uint8_t byte_val = (uint8_t)b;

        // If starting a new UTF-8 sequence
        if (sdet->utf8_buf_len == 0) {
            if (byte_val < 0x80) {
                // Single-byte ASCII
                if (*out_emitted_bytes >= out_max_bytes) return false;
                out_buf[(*out_emitted_bytes)++] = (char)byte_val;
            } else if ((byte_val & 0xE0) == 0xC0) {
                sdet->utf8_buf[0] = byte_val;
                sdet->utf8_buf_len = 1;
                sdet->utf8_expected_len = 2;
            } else if ((byte_val & 0xF0) == 0xE0) {
                sdet->utf8_buf[0] = byte_val;
                sdet->utf8_buf_len = 1;
                sdet->utf8_expected_len = 3;
            } else if ((byte_val & 0xF8) == 0xF0) {
                sdet->utf8_buf[0] = byte_val;
                sdet->utf8_buf_len = 1;
                sdet->utf8_expected_len = 4;
            } else {
                // Invalid start byte, emit replacement character U+FFFD
                const char* r = "\xEF\xBF\xBD";
                if (*out_emitted_bytes + 3 > out_max_bytes) return false;
                memcpy(out_buf + *out_emitted_bytes, r, 3);
                *out_emitted_bytes += 3;
            }
        } else {
            // Continuation byte
            if ((byte_val & 0xC0) == 0x80) {
                sdet->utf8_buf[sdet->utf8_buf_len++] = byte_val;
                if (sdet->utf8_buf_len == sdet->utf8_expected_len) {
                    // Complete multi-byte sequence
                    if (*out_emitted_bytes + sdet->utf8_buf_len > out_max_bytes) return false;
                    memcpy(out_buf + *out_emitted_bytes, sdet->utf8_buf, sdet->utf8_buf_len);
                    *out_emitted_bytes += sdet->utf8_buf_len;
                    sdet->utf8_buf_len = 0;
                    sdet->utf8_expected_len = 0;
                }
            } else {
                // Broken sequence, emit replacement char U+FFFD and restart
                const char* r = "\xEF\xBF\xBD";
                if (*out_emitted_bytes + 3 > out_max_bytes) return false;
                memcpy(out_buf + *out_emitted_bytes, r, 3);
                *out_emitted_bytes += 3;
                sdet->utf8_buf_len = 0;
                sdet->utf8_expected_len = 0;
            }
        }
    }

    return true;
}

bool rudy_native_streaming_detokenizer_flush(RudyNativeStreamingDetokenizer* sdet,
                                            char* out_buf,
                                            size_t out_max_bytes,
                                            size_t* out_emitted_bytes) {
    if (!sdet || !out_buf || !out_emitted_bytes) return false;
    *out_emitted_bytes = 0;

    // If incomplete sequence remains, emit replacement char U+FFFD
    if (sdet->utf8_buf_len > 0) {
        const char* r = "\xEF\xBF\xBD";
        if (3 > out_max_bytes) return false;
        memcpy(out_buf, r, 3);
        *out_emitted_bytes = 3;
        sdet->utf8_buf_len = 0;
        sdet->utf8_expected_len = 0;
    }
    return true;
}
