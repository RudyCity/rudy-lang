#ifndef RUDY_AI_RMDL_VOCAB_H
#define RUDY_AI_RMDL_VOCAB_H

#include "rudy/common.h"
#include <stdint.h>
#include <stdbool.h>

typedef struct {
    uint32_t hash;
    uint32_t len;
    char* str;
    int32_t id;
} RmdlVocabEntry;

typedef struct {
    uint32_t hash;
    uint32_t len;
    char* str;
    int32_t rank;
} RmdlMergeEntry;

typedef struct RmdlVocab {
    int32_t count;
    char** id_to_token;
    RmdlVocabEntry* entries;
    uint32_t mask;
    int32_t eos_id;
    int32_t bos_id;
    int32_t eos_ids[16];
    int32_t n_eos_ids;

    /* BPE Merges */
    int32_t n_merges;
    RmdlMergeEntry* merges;
    uint32_t merges_mask;
} RmdlVocab;

/* Architecture hyperparameters parsed from companion GGUF */
typedef struct {
    int64_t dim;              /* embedding_length / hidden_size */
    int64_t intermediate_dim; /* feed_forward_length */
    int32_t n_layers;         /* block_count */
    int32_t n_heads;          /* attention.head_count */
    int32_t n_kv_heads;       /* attention.head_count_kv */
    int32_t head_dim;         /* dim / n_heads (or explicit rope dim) */
    int32_t rope_dim;         /* rope.dimension_count */
    float   rope_theta;       /* rope.freq_base */
    int64_t vocab_size;       /* tokenizer token count */
    char    arch[32];         /* general.architecture (e.g. "llama", "minicpm", "qwen2") */
    bool    valid;            /* true if params were successfully loaded */
} RmdlArchParams;

RmdlVocab*     rmdlVocabLoad(const char* modelFilepath);
RmdlVocab*     rmdlVocabLoadCompanion(const char* modelFilepath);
RmdlVocab*     rmdlVocabParseFromGguf(const char* ggufPath);
bool           rmdlVocabSerialize(const RmdlVocab* vocab, FILE* outF, uint32_t* outLen);
RmdlVocab*     rmdlVocabDeserialize(FILE* inF, uint32_t tokenCount, uint32_t byteLen);
RmdlVocab*     rmdlVocabDeserializeFromMemory(const uint8_t* data, uint32_t tokenCount, uint32_t byteLen);
void           rmdlVocabFree(RmdlVocab* vocab);
int32_t        rmdlVocabLookup(const RmdlVocab* vocab, const char* str, uint32_t len);
int32_t        rmdlVocabLookupMerge(const RmdlVocab* vocab, const char* str, uint32_t len);
bool           rmdlVocabLoadMergesCompanion(RmdlVocab* vocab, const char* modelFilepath);
void           rmdlVocabAddEosId(RmdlVocab* vocab, int32_t eosId);
bool           rmdlVocabIsEos(const RmdlVocab* vocab, int64_t tokenId);
int            rmdlVocabEncode(const RmdlVocab* vocab, const char* text, int64_t* outTokens, int maxTokens);
char*          rmdlVocabDecode(const RmdlVocab* vocab, const int64_t* tokens, int tokenCount);

/* Load architecture hyperparams from companion GGUF (uses same path search as vocab) */
RmdlArchParams rmdlLoadArchFromGguf(const char* modelFilepath);
RmdlArchParams ggufParseArchParams(const char* ggufPath);

#endif /* RUDY_AI_RMDL_VOCAB_H */
