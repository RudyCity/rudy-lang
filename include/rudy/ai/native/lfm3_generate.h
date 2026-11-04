#ifndef RUDY_AI_NATIVE_LFM3_GENERATE_H
#define RUDY_AI_NATIVE_LFM3_GENERATE_H
#include "rudy/ai/native/lfm3_forward.h"
#include "rudy/ai/native/tokenizer.h"
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#ifdef __cplusplus
extern "C" {
#endif

#define RUDY_LFM3_GREEDY_GENERATION_MAX_TOKENS 1024u

/* Cooperative, synchronous cancellation at safe per-token boundaries.
 * Return true to cancel. The callback MUST NOT modify the session, model,
 * tokens, or result buffers and MUST NOT concurrently free their owners.
 * A single 24-layer token evaluation is not preempted mid-operation. */
typedef bool (*RudyLFM3ShouldCancel)(void* user_data);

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
/* Opt-in cancellable variant. On cancellation, returns false, attempts
 * session reset to token 0, and publishes NO output IDs, scores or count.
 * NULL callback preserves the non-cancellable original behavior. */
bool rudy_lfm3_generate_greedy_ids_cancellable(
                                    RudyLFM3ForwardSession* session,
                                    const uint64_t* prompt_tokens,
                                    size_t prompt_count,
                                    uint32_t max_new_tokens,
                                    bool stop_on_eos,
                                    uint64_t* output_token_ids,
                                    float* output_logits,
                                    size_t output_capacity,
                                    size_t* out_generated_count,
                                    RudyLFM3ShouldCancel should_cancel,
                                    void* cancel_user_data);

/* Raw-token streaming contract for native LFM3 (NOT UTF-8 decoding).
 * TOKEN is provisional: only after the full forward for that token succeeds.
 * COMMIT confirms that all public output fields were atomically published.
 * ABORT is sent if any TOKEN was emitted before an error/cancellation, and
 * the whole session is reset. Consumers MUST discard provisional tokens on
 * ABORT or when this function returns false, even if no ABORT was delivered.
 *
 * Callback returning false for TOKEN requests cooperative cancellation;
 * returns from COMMIT and ABORT are ignored. Never mutate/free session or
 * public output memory inside the callback. No concurrent use of session.
 * Synchronous calls; not thread-safe or interruptible mid-24-layer forward.
 */
typedef enum RudyLFM3StreamEvent {
    RUDY_LFM3_STREAM_TOKEN = 1,
    RUDY_LFM3_STREAM_COMMIT = 2,
    RUDY_LFM3_STREAM_ABORT = 3
} RudyLFM3StreamEvent;

typedef bool (*RudyLFM3StreamCallback)(
    RudyLFM3StreamEvent event, uint64_t token_id, float logit,
    size_t token_index, void* user_data);

/* UTF-8 adapter for raw token streaming. TOKEN chunks are provisional;
 * clients discard them if generation returns false or ABORT is delivered.
 * COMMIT may contain a trailing UTF-8 replacement glyph (incomplete suffix).
 * Terminal event callbacks cannot cancel committed generation. All chunks
 * are byte spans, not necessarily NUL-terminated. Callers must initialize
 * the adapter and keep its tokenizer alive until generation completes. */
typedef bool (*RudyLFM3TextStreamCallback)(
    RudyLFM3StreamEvent event, const char* utf8, size_t utf8_len,
    size_t token_index, void* user_data);

typedef struct RudyLFM3TextStreamAdapter {
    RudyNativeStreamingDetokenizer decoder;
    RudyLFM3TextStreamCallback on_text;
    void* user_data;
    size_t next_token_index;
    bool initialized;
    bool terminal;
} RudyLFM3TextStreamAdapter;

bool rudy_lfm3_text_stream_adapter_init(
    RudyLFM3TextStreamAdapter* adapter,
    const RudyNativeTokenizer* tokenizer, bool skip_special,
    RudyLFM3TextStreamCallback on_text, void* user_data);

/* Pass as on_event with adapter as event_user_data to the stream API.
 * A false result on a TOKEN asks the generator to roll back all caches. */
bool rudy_lfm3_text_stream_adapter_event(
    RudyLFM3StreamEvent event, uint64_t token_id, float logit,
    size_t token_index, void* user_data);

bool rudy_lfm3_generate_greedy_ids_stream(
                                    RudyLFM3ForwardSession* session,
                                    const uint64_t* prompt_tokens,
                                    size_t prompt_count,
                                    uint32_t max_new_tokens,
                                    bool stop_on_eos,
                                    uint64_t* output_token_ids,
                                    float* output_logits,
                                    size_t output_capacity,
                                    size_t* out_generated_count,
                                    RudyLFM3ShouldCancel should_cancel,
                                    void* cancel_user_data,
                                    RudyLFM3StreamCallback on_event,
                                    void* event_user_data);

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
