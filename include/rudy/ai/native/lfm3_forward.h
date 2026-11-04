#ifndef RUDY_AI_NATIVE_LFM3_FORWARD_H
#define RUDY_AI_NATIVE_LFM3_FORWARD_H

#include "rudy/ai/native/lfm3.h"
#include "rudy/ai/native/lfm3_attention.h"
#include "rudy/ai/native/lfm3_shortconv.h"

#ifdef __cplusplus
extern "C" {
#endif

#define RUDY_LFM3_FORWARD_SESSION_MAGIC UINT32_C(0x4C334657)

/* This first-party R8-D3 full-block assembler has a strict per-sequence
 * ownership contract. Caller must initialize the session object to zero.
 * Not thread-safe: do not share one session between requests.
 */
typedef struct RudyLFM3ForwardSession {
    const RudyLFM3ModelDescriptor* model;
    RudyLFM3ShortConvState* conv_state; /* heap: 13 x 7 x 2048 floats */
    RudyLFM3AttentionState attention_states[RUDY_LFM3_LAYER_COUNT];
    uint64_t next_token;
    uint32_t global_capacity;
    uint32_t magic;
} RudyLFM3ForwardSession;

/* global_capacity: max sequence length for all six GLOBAL KV caches.
 * SWA buffers are always 256, so session cannot silently discard global KV.
 * max_cache_bytes: admission limit over 13-layer conv state and all eleven
 * attention KV+position buffers. This is not a total-process RSS limit.
 * Memory mappings remain owned by the model descriptor, not the session.
 */
/* Pure preflight estimate of all F32 global/SWA KV + position arrays and
 * ShortConv state, without touching model or allocating. Returns false for
 * invalid/overflow capacities. Does NOT include GGUF mappings or runtime RSS.
 * A 256K context is valid architecturally, but may exceed a small-host budget.
 */
bool rudy_lfm3_forward_required_cache_bytes(uint32_t global_capacity,
                                             size_t* out_bytes);

bool rudy_lfm3_forward_session_init(RudyLFM3ForwardSession* session,
                                    const RudyLFM3ModelDescriptor* model,
                                    uint32_t global_capacity,
                                    size_t max_cache_bytes);
/* Experimental opt-in paged FP16 KV; FP32 remains default.
 * Each attention layer owns a conservative fixed share of the total budget. */
bool rudy_lfm3_forward_session_init_paged_fp16(
    RudyLFM3ForwardSession* session,const RudyLFM3ModelDescriptor* model,
    uint32_t global_capacity,size_t max_cache_bytes);
size_t rudy_lfm3_forward_paged_fp16_charged_bytes(
    const RudyLFM3ForwardSession* session);
/* Switch all attention layers together while the session is empty;
 * requires explicit opt-in and preserves the default two-pass algorithm. */
bool rudy_lfm3_forward_session_set_streaming(
    RudyLFM3ForwardSession* session,bool enable);
bool rudy_lfm3_forward_session_reset(RudyLFM3ForwardSession* session);
void rudy_lfm3_forward_session_free(RudyLFM3ForwardSession* session);

/* Execute all 24 layers for ONE input token (embedding lookup included):
 * conv/attention sandwich RMSNorm + residual -> FFN SwiGLU + residual,
 * then final output_norm RMSNorm for tied LM head scoring.
 * Success: commit all per-layer state and copy both 2048-float outputs.
 * Failure: rollback convolution and attention state for this token;
 *          outputs remain untouched and next_token is unchanged.
 * Optional per_layer_norms[24] is only updated after a successful step.
 */
/* Early prompt token: preserve full per-token causal cache updates and rollback,
 * but skip unneeded final RMSNorm and diagnostic norm output. Use the regular
 * forward_token API for the last prompt token that must feed the sampler. */
bool rudy_lfm3_forward_token_prefill(RudyLFM3ForwardSession* session,
                                     uint64_t token_id);

bool rudy_lfm3_forward_token(RudyLFM3ForwardSession* session,
                             uint64_t token_id,
                             float* out_last_hidden,
                             float* out_final_normed,
                             float* per_layer_norms);

#ifdef __cplusplus
}
#endif
#endif
