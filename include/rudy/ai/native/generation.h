#ifndef RUDY_AI_NATIVE_GENERATION_H
#define RUDY_AI_NATIVE_GENERATION_H

#include "rudy/ai/native/bitnet.h"
#include "rudy/ai/native/tokenizer.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Streaming UTF-8 token callback.
 * piece: decoded UTF-8 chunk (emitted when full characters complete)
 * piece_len: length in bytes of piece
 * token_id: the generated token ID (or -1 on end-of-stream flush)
 * userdata: caller-provided opaque context pointer
 * return: true to continue generation, false to abort generation immediately.
 *
 * TRANSACTIONAL CALLBACK & STREAMING CONTRACT (P1-G4):
 * - Streaming emissions via on_token are synchronous, forward-only side effects.
 * - Once emitted, token pieces are non-rollbackable by the generation runtime.
 * - Callers/consumers must treat the final boolean return value of
 *   rudy_bitnet_generate_greedy / rudy_bitnet_generate_text as the authoritative
 *   transaction commit indicator.
 * - If generation encounters an error, buffer truncation, detokenizer failure,
 *   or an abort requested by on_token (returning false):
 *     1. Generation stops immediately without further token projection.
 *     2. The KV cache is rolled back to its pre-call committed state (start_len).
 *     3. The function returns false.
 *     4. The result structure is reset to an explicit failure state:
 *        generated_count = 0, cache_length = 0, finish_reason = RUDY_BITNET_FINISH_NONE.
 *     5. For rudy_bitnet_generate_text, out_text is cleared to an empty string ("").
 * - Consumers streaming to external sinks (e.g. HTTP SSE, WebSocket, terminal)
 *   must observe this abort: if the function returns false, any previously
 *   streamed chunks belong to an uncommitted transaction and MUST be discarded
 *   or explicitly marked as aborted in the client protocol.
 */
typedef bool (*RudyBitNetTokenCallback)(const char* piece, size_t piece_len, int32_t token_id, void* userdata);

/* First-party BitNet R5 greedy-only decoding options.
 * EOS/EOT token IDs may be -1 to disable each stop criterion.
 * If tokenizer and on_token are non-NULL, decoded UTF-8 chunks are streamed
 * incrementally via RudyNativeStreamingDetokenizer without heap allocations.
 */
typedef struct RudyBitNetGenerateOptions {
    size_t max_new_tokens;
    int32_t eos_token_id;
    int32_t eot_token_id;
    RudyBitLinearMode mode;
    const RudyNativeTokenizer* tokenizer; /* optional: enables streaming UTF-8 decode */
    RudyBitNetTokenCallback on_token;      /* optional: streaming callback */
    void* userdata;                        /* optional: passed to on_token */
} RudyBitNetGenerateOptions;

typedef enum RudyBitNetFinishReason {
    RUDY_BITNET_FINISH_NONE = 0,
    RUDY_BITNET_FINISH_MAX_TOKENS = 1,
    RUDY_BITNET_FINISH_CONTEXT = 2,
    RUDY_BITNET_FINISH_EOS = 3,
    RUDY_BITNET_FINISH_EOT = 4
} RudyBitNetFinishReason;

typedef struct RudyBitNetGenerateResult {
    size_t generated_count;
    uint64_t cache_length;
    RudyBitNetFinishReason finish_reason;
} RudyBitNetGenerateResult;

/* Pure deterministic scalar argmax, ties favor the smallest token ID.
 * NaN and +/-infinity are excluded. Zero heap allocation. */
bool rudy_bitnet_greedy_sample(const float* logits, size_t n_logits, int32_t* out_token);

/* Start a new session with an EMPTY, already initialized KV cache.
 * Caller supplies a scratchpad, 128256-float logits buffer, and output tokens.
 * Prevalidates the full request before cache mutation. Stops at EOS/EOT, max
 * tokens or context bound. Every emitted token (including stop token) is
 * committed to the KV cache. On mid-run failure, resets the cache to empty and
 * sets result.generated_count=0. No allocation inside generation loop.
 * Retain KV by reusing/reinitializing as needed; reset explicitly before a
 * new call.
 */
bool rudy_bitnet_generate_greedy(
    const RudyBitNetModel* model,
    const int32_t* prompt_tokens, size_t prompt_count,
    RudyBitNetKVCache* kv, RudyBitNetScratchpad* scratch,
    float* logits, size_t logits_capacity,
    int32_t* output_tokens, size_t output_capacity,
    const RudyBitNetGenerateOptions* options,
    RudyBitNetGenerateResult* result);

/* Continue an existing non-empty session by appending additional prompt
 * tokens at kv->current_len and then greedy-decoding into the remaining
 * context. On failure, the previously committed cache prefix is preserved.
 * Exactly the same allocation, capacity, and stop-token rules apply.
 */
bool rudy_bitnet_generate_greedy_append(
    const RudyBitNetModel* model,
    const int32_t* appended_tokens, size_t appended_count,
    RudyBitNetKVCache* kv, RudyBitNetScratchpad* scratch,
    float* logits, size_t logits_capacity,
    int32_t* output_tokens, size_t output_capacity,
    const RudyBitNetGenerateOptions* options,
    RudyBitNetGenerateResult* result);

/* Bounded end-to-end prompt text -> generated text greedy generation.
 * Encodes prompt within bounded context, checks process KV quota admission,
 * executes 30-layer prefill + greedy decode, streams UTF-8 tokens to optional callback,
 * and writes the null-terminated decoded output string into out_text.
 * Zero-malloc during decode steps; memory admitted via process KV quota accounting.
 *
 * FAIL-CLOSED INTEGRITY & BOUNDARY SEMANTICS:
 * - Rejects max_new_tokens == 0 or max_new_tokens > RUDY_BITNET_CONTEXT_LENGTH.
 * - Safely checks arithmetic bounds (rejects SIZE_MAX / overflow attempts).
 * - Detects insufficient out_text_capacity: if generated text cannot fit completely
 *   including the null terminator, generation immediately aborts, out_text is cleared
 *   to "", result is reset to all zeros, and false is returned (no silent truncation).
 * - If streaming detokenizer feed or flush fails, or if on_token aborts (returns false),
 *   generation terminates immediately with rollback, leaving caller in explicit failure.
 */
bool rudy_bitnet_generate_text(
    const RudyBitNetModel* model,
    const RudyNativeTokenizer* tokenizer,
    const char* prompt,
    size_t max_new_tokens,
    char* out_text,
    size_t out_text_capacity,
    RudyBitNetTokenCallback on_token,
    void* userdata,
    RudyBitNetGenerateResult* result);

#ifdef __cplusplus
}
#endif
#endif /* RUDY_AI_NATIVE_GENERATION_H */
