#ifndef RUDY_AI_NATIVE_LFM3_GENERATE_H
#define RUDY_AI_NATIVE_LFM3_GENERATE_H
#include "rudy/ai/native/lfm3_forward.h"
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#ifdef __cplusplus
extern "C" {
#endif

#define RUDY_LFM3_GREEDY_GENERATION_MAX_TOKENS 1024u

/* First-party bounded raw-token greedy decoding (R8-E2).
 * The caller initializes a fresh per-request session with enough GLOBAL
 * capacity for prompt_tokens + max_new_tokens (including decoded tokens).
 * The supplied session MUST have next_token == 0.
 * Every prompt and every generated token is run through all 24 native layers,
 * so model state is committed through the last sampled output.
 * Stop after sampled EOS when requested, inclusive.
 *
 * All outputs are published ONLY on overall success. On any failure, session
 * cache resets and outputs remain unchanged. This API is for already-tokenized
 * input IDs; it does not implement ChatML prompt templating or text decoding.
 * Generation readiness must not be upgraded solely on this API.
 */
bool rudy_lfm3_generate_greedy_ids(RudyLFM3ForwardSession* session,
                                   const uint64_t* prompt_tokens,
                                   size_t prompt_count,
                                   uint32_t max_new_tokens,
                                   bool stop_on_eos,
                                   uint64_t* output_token_ids,
                                   float* output_logits,
                                   size_t output_capacity,
                                   size_t* out_generated_count);

#ifdef __cplusplus
}
#endif
#endif
