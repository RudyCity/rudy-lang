#ifndef RUDY_AI_NATIVE_TOKENIZER_H
#define RUDY_AI_NATIVE_TOKENIZER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RUDY_NATIVE_TOKENIZER_MAX_SPECIAL 512

/* Supported tokenizer models / pre-tokenizer profiles */
typedef enum RudyNativeTokenizerModel {
    RUDY_NATIVE_TOKENIZER_MODEL_UNKNOWN = 0,
    RUDY_NATIVE_TOKENIZER_MODEL_GPT2    = 1, // BPE ByteLevel (used by BitNet b1.58 / Llama-3 / LFM3)
    RUDY_NATIVE_TOKENIZER_MODEL_SPM     = 2  // SentencePiece
} RudyNativeTokenizerModel;

typedef enum RudyNativePreTokenizerProfile {
    RUDY_NATIVE_PRE_PROFILE_UNKNOWN   = 0,
    RUDY_NATIVE_PRE_PROFILE_LLAMA3    = 1, // Canonical Llama-3 / BitNet regex profile
    RUDY_NATIVE_PRE_PROFILE_GPT2      = 2, // Standard GPT-2 regex profile
    RUDY_NATIVE_PRE_PROFILE_DEFAULT   = 3, // Basic whitespace profile
    RUDY_NATIVE_PRE_PROFILE_LFM2      = 4  // Liquid LFM2/LFM3 regex profile (Phase R8-C)
} RudyNativePreTokenizerProfile;

/* Vocabulary entry for fast open-addressing hash table lookup */
typedef struct RudyNativeVocabEntry {
    const char* str;
    uint32_t len;
    uint32_t hash;
    int32_t id;
} RudyNativeVocabEntry;

/* Merge entry for fast open-addressing merge rank lookup */
typedef struct RudyNativeMergeEntry {
    const char* pair_str; // Formatted as "left right"
    uint32_t len;
    uint32_t hash;
    int32_t rank;
} RudyNativeMergeEntry;

/* Special token entry */
typedef struct RudyNativeSpecialToken {
    char str[96];
    uint32_t len;
    int32_t id;
} RudyNativeSpecialToken;

/* Native tokenizer instance holding verified vocabulary & merges */
typedef struct RudyNativeTokenizer {
    char model_path[512];
    RudyNativeTokenizerModel model_type;
    RudyNativePreTokenizerProfile pre_profile;
    char pre_name[32];

    int32_t bos_token_id;
    int32_t eos_token_id;
    int32_t pad_token_id;
    int32_t unk_token_id;
    int32_t eot_token_id; // <|eot_id|>

    uint32_t vocab_size;
    char** id_to_token;         // Array of token strings (size vocab_size)
    uint32_t* token_lens;       // Length of each token string
    int32_t* token_types;       // GGUF token types array (size vocab_size, or NULL)
    uint32_t token_types_count; // Length of token_types array (must equal vocab_size if present)

    // Fast open-addressing vocabulary hash table
    RudyNativeVocabEntry* vocab_table;
    uint32_t vocab_mask;

    // Fast open-addressing merges hash table
    RudyNativeMergeEntry* merges_table;
    uint32_t merges_mask;
    uint32_t merges_count;

    // Special tokens table
    RudyNativeSpecialToken special_tokens[RUDY_NATIVE_TOKENIZER_MAX_SPECIAL];
    uint32_t special_tokens_count;

    // Direct byte-to-token-id table for ByteLevel single byte fallback (0..255)
    int32_t byte_to_token_id[256];

    // Chat template parsed from GGUF (bounded string)
    char chat_template[4096];

    // Status & bounds flags
    bool is_loaded;
    bool add_bos;
    bool add_eos;
    bool ignore_merges;
    size_t memory_allocated;
} RudyNativeTokenizer;

/* Streaming detokenizer context */
typedef struct RudyNativeStreamingDetokenizer {
    const RudyNativeTokenizer* tokenizer;
    uint8_t utf8_buf[4];
    uint8_t utf8_buf_len;
    uint8_t utf8_expected_len;
    bool skip_special;
} RudyNativeStreamingDetokenizer;

/* Load tokenizer directly from GGUF file. Fails closed on malformed input or unsupported profile. */
bool rudy_native_tokenizer_load_gguf(const char* gguf_path, RudyNativeTokenizer* out_tok);

/* Query whether token is special (control or user-defined) */
bool rudy_native_tokenizer_is_special_token(const RudyNativeTokenizer* tok, int32_t token_id);

/* Query token type (3=CONTROL, 4=USER_DEFINED, 1=NORMAL, or -1 if unknown) */
int32_t rudy_native_tokenizer_token_type(const RudyNativeTokenizer* tok, int32_t token_id);

/* Human-readable pre-tokenizer profile name */
const char* rudy_native_pre_profile_name(RudyNativePreTokenizerProfile profile);

/* Free all tokenizer memory */
void rudy_native_tokenizer_free(RudyNativeTokenizer* tok);

/* Encode text to token IDs.
 * text: input UTF-8 string (strictly validated, fails closed if malformed UTF-8)
 * text_len: byte length of text (or -1 if null-terminated)
 * out_tokens: caller-allocated buffer for token IDs
 * max_tokens: maximum capacity of out_tokens
 * out_count: receives number of tokens emitted
 * add_bos: whether to prepend BOS token (e.g. 128000)
 * parse_special: whether to parse special tokens like <|begin_of_text|>, <|eot_id|>
 * Returns true on success, false on error / buffer overflow / malformed input.
 */
bool rudy_native_tokenizer_encode(const RudyNativeTokenizer* tok,
                                  const char* text,
                                  int64_t text_len,
                                  int32_t* out_tokens,
                                  size_t max_tokens,
                                  size_t* out_count,
                                  bool add_bos,
                                  bool parse_special);

/* Detokenize an array of token IDs back into a newly allocated UTF-8 string.
 * Caller must free() the returned string. Returns NULL on error.
 */
char* rudy_native_tokenizer_decode(const RudyNativeTokenizer* tok,
                                   const int32_t* tokens,
                                   size_t count,
                                   bool skip_special,
                                   size_t* out_len);

/* Streaming detokenizer lifecycle */
void rudy_native_streaming_detokenizer_init(RudyNativeStreamingDetokenizer* sdet,
                                           const RudyNativeTokenizer* tok,
                                           bool skip_special);

/* Feed next token ID to streaming detokenizer.
 * Returns bytes emitted into out_buf (up to out_max_bytes).
 * Returns true on success, false on error.
 */
bool rudy_native_streaming_detokenizer_feed(RudyNativeStreamingDetokenizer* sdet,
                                           int32_t token_id,
                                           char* out_buf,
                                           size_t out_max_bytes,
                                           size_t* out_emitted_bytes);

/* Flush any pending bytes at end of stream. */
bool rudy_native_streaming_detokenizer_flush(RudyNativeStreamingDetokenizer* sdet,
                                            char* out_buf,
                                            size_t out_max_bytes,
                                            size_t* out_emitted_bytes);

#ifdef __cplusplus
}
#endif

#endif // RUDY_AI_NATIVE_TOKENIZER_H
