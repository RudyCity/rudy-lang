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

typedef struct RmdlVocab {
    int32_t count;
    char** id_to_token;
    RmdlVocabEntry* entries;
    uint32_t mask;
    int32_t eos_id;
    int32_t bos_id;
} RmdlVocab;

RmdlVocab* rmdlVocabLoadCompanion(const char* modelFilepath);
void rmdlVocabFree(RmdlVocab* vocab);
int32_t rmdlVocabLookup(const RmdlVocab* vocab, const char* str, uint32_t len);
int rmdlVocabEncode(const RmdlVocab* vocab, const char* text, int64_t* outTokens, int maxTokens);
char* rmdlVocabDecode(const RmdlVocab* vocab, const int64_t* tokens, int tokenCount);

#endif // RUDY_AI_RMDL_VOCAB_H
