#ifndef RUDY_AI_NATIVE_LFM3_CHAT_H
#define RUDY_AI_NATIVE_LFM3_CHAT_H

#include "rudy/ai/native/lfm3_generate.h"
#include "rudy/ai/native/tokenizer.h"

#ifdef __cplusplus
extern "C" {
#endif

#define RUDY_LFM3_CHAT_MAX_INPUT_BYTES 4096u
#define RUDY_LFM3_CHAT_MAX_PROMPT_TOKENS 512u
#define RUDY_LFM3_CHAT_MAX_OUTPUT_BYTES 16384u

/* Strict chat prompt subset of the GGUF LFM3 chat template:
 * optional system message, one user message, assistant generation prefix.
 * The untrusted message content is tokenized with parse_special=false,
 * so it cannot inject <|im_start|>, <|im_end|>, <think>, etc as control IDs.
 * No tools, multimodal content, assistant history or structured content.
 * add_bos=false is deliberate: the structural BOS ID is inserted explicitly.
 *
 * The user/system header and content are encoded together as ordinary text
 * to preserve BPE merges across the newline/header boundary.
 * Caller owns output and receives it only after full validation.
 */
bool rudy_lfm3_chat_encode_user_prompt(const RudyNativeTokenizer* tokenizer,
                                      const char* system_text,
                                      const char* user_text,
                                      bool enable_thinking,
                                      uint64_t* out_prompt_ids,
                                      size_t output_capacity,
                                      size_t* out_prompt_count);

/* Decode generation token IDs to UTF-8 via the verified byte-level tokenizer.
 * skip_special suppresses token markers, not reasoning content.
 * This is not a reasoning filter or safety sanitizer.
 */
bool rudy_lfm3_chat_decode_ids(const RudyNativeTokenizer* tokenizer,
                              const uint64_t* generated_ids,
                              size_t id_count,
                              bool skip_special,
                              char* output_utf8,
                              size_t output_capacity,
                              size_t* out_utf8_bytes);

/* Complete bounded text bridge. Requires a fresh, pre-initialized session
 * matching the GGUF tokenizer. On failure, session reset is attempted and
 * output text, token IDs, scores and length remain untouched. */
bool rudy_lfm3_chat_generate(const RudyNativeTokenizer* tokenizer,
                             RudyLFM3ForwardSession* session,
                             const char* system_text,
                             const char* user_text,
                             bool enable_thinking,
                             uint32_t max_new_tokens,
                             bool stop_on_eos,
                             char* output_utf8,
                             size_t text_capacity,
                             uint64_t* output_token_ids,
                             float* output_logits,
                             size_t output_capacity,
                             size_t* out_generated_count,
                             size_t* out_utf8_bytes);

#ifdef __cplusplus
}
#endif
#endif
