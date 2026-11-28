#ifndef RUDY_AI_MMBERT_METASPACE_BPE_H
#define RUDY_AI_MMBERT_METASPACE_BPE_H
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#ifdef __cplusplus
extern "C" {
#endif
/* ABI implemented by native Rust library rudy_mmbert_tokenizer.
 * hash pin is mandatory; NULL return signifies fail-closed load.
 * Free must only be called once; caller owns token output buffer.
 */
typedef struct RudyMmBertTokenizerOpaque RudyMmBertTokenizerOpaque;
RudyMmBertTokenizerOpaque* rudy_mmbert_tokenizer_load(const char* path, const char* sha256);
void rudy_mmbert_tokenizer_free(RudyMmBertTokenizerOpaque* tokenizer);
/* 0 OK, -1 bad pointer/capacity, -2 invalid UTF-8, -3 encoding failure,
 * -4 insufficient output capacity (out_count returns required count),
 * -5 panic caught at FFI boundary. */
int32_t rudy_mmbert_tokenizer_encode(const RudyMmBertTokenizerOpaque* tokenizer,
 const uint8_t* text, size_t text_bytes, uint32_t* out_ids,
 size_t capacity, size_t* out_count, bool add_special_tokens);
#ifdef __cplusplus
}
#endif
#endif
