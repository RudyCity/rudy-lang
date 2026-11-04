#ifndef RUDY_AI_NATIVE_LFM3_ATTENTION_H
#define RUDY_AI_NATIVE_LFM3_ATTENTION_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RUDY_LFM3_ATTN_HEADS        16u
#define RUDY_LFM3_ATTN_KV_HEADS      4u
#define RUDY_LFM3_ATTN_HEAD_DIM    128u
#define RUDY_LFM3_ATTN_SWA_WINDOW  256u
#define RUDY_LFM3_ATTN_MAGIC UINT32_C(0x4C334154)

/* One sequence, one attention layer. All float arrays are caller-owned inputs;
 * cache buffers are owned by this state. Successfully written KV slots are
 * securely cleared on reset/free; untouched calloc-zero pages are not faulted
 * into RSS merely to clear the unused configured capacity. */
typedef enum RudyLFM3AttentionKind {
    RUDY_LFM3_ATTENTION_GLOBAL = 1,
    RUDY_LFM3_ATTENTION_SWA = 2
} RudyLFM3AttentionKind;

typedef struct RudyLFM3AttentionConfig {
    uint32_t query_heads; /* LFM3 model: 16 */
    uint32_t kv_heads;    /* LFM3 model: 4 */
    uint32_t head_dim;    /* LFM3 model: 128 */
    uint32_t capacity;    /* global: caller budget, SWA: must equal window */
    uint32_t window;      /* global: 0, SWA: model uses 256 */
    RudyLFM3AttentionKind kind;
    float rope_theta;     /* global: 1e6, SWA: 1e4 */
} RudyLFM3AttentionConfig;

struct RudyLFM3PagedFp16KVCache;
typedef struct RudyLFM3AttentionState {
    RudyLFM3AttentionConfig config;
    float* key_cache;     /* [capacity,kv_heads,head_dim], RoPE already applied */
    float* value_cache;   /* [capacity,kv_heads,head_dim] */
    uint64_t* positions;  /* exact absolute token positions for ring validation */
    uint64_t next_position;
    size_t cached_tokens;
    uint32_t magic;
    struct RudyLFM3PagedFp16KVCache* paged_fp16; /* opt-in only, owned */
    bool experimental_streaming; /* opt-in, reset preserves policy */
} RudyLFM3AttentionState;

typedef struct RudyLFM3AttentionCheckpoint {
    uint64_t next_position;
    uint64_t position_at_slot;
    size_t cached_tokens;
    float key[512], value[512];
    uint16_t key_half[512], value_half[512];
    bool had_page;
    bool paged_mode;
} RudyLFM3AttentionCheckpoint;
/* One-token transactional state, including any newly allocated page.
 * Caller should snapshot before a token and restore after any later failure. */
bool rudy_lfm3_attention_checkpoint(
    const RudyLFM3AttentionState* state,RudyLFM3AttentionCheckpoint* out);
bool rudy_lfm3_attention_rollback(
    RudyLFM3AttentionState* state,const RudyLFM3AttentionCheckpoint* before);


/* Zero-init the state before first use. Never init over live state: free first.
 * max_cache_bytes is an explicit admission budget; no hidden huge global cache. */
bool rudy_lfm3_attention_state_init(RudyLFM3AttentionState* state,
                                   const RudyLFM3AttentionConfig* config,
                                   size_t max_cache_bytes);
bool rudy_lfm3_attention_state_init_paged_fp16(
    RudyLFM3AttentionState* state,const RudyLFM3AttentionConfig* config,
    size_t max_cache_bytes);
/* Experimental online softmax: no scores buffer and one chronological
 * K/V pass. Changes floating-point rounding. May only enable or disable
 * while the sequence is empty; regular two-pass attention is the default. */
bool rudy_lfm3_attention_set_streaming(
    RudyLFM3AttentionState* state,bool enable);
bool rudy_lfm3_attention_state_reset(RudyLFM3AttentionState* state);
void rudy_lfm3_attention_state_free(RudyLFM3AttentionState* state);

/* Auditable branch execution counters for long-context E35/E36 telemetry */
void rudy_lfm3_attention_get_branch_stats(uint64_t* out_total_steps,
                                         uint64_t* out_time_major_steps,
                                         uint64_t* out_legacy_f32_steps,
                                         uint64_t* out_paged_fp16_steps);
void rudy_lfm3_attention_reset_branch_stats(void);

/* RoPE pairs at indices (j, j + head_dim/2).
 * GLOBAL applies first quarter of such pairs (half of total dimensions).
 * SWA applies every pair. Input/output can alias.
 */
bool rudy_lfm3_attention_apply_rope(float* head, uint32_t head_dim,
                                   uint64_t position, float theta,
                                   RudyLFM3AttentionKind kind);

/* One checked step of head-wise gated causal GQA attention, before O projection.
 * q:[query_heads,head_dim], k/v:[kv_heads,head_dim], raw_head_gate:[query_heads].
 * Q/K are expected to have ALREADY passed the model-specific per-head QKNorm.
 * On any failure cache and next_position are unchanged (transactional).
 * State is sequence-owned, not safely shareable between concurrent threads.
 */
bool rudy_lfm3_attention_step(RudyLFM3AttentionState* state,
                             const float* q, const float* k, const float* v,
                             const float* raw_head_gate,
                             uint64_t absolute_position,
                             float* out, size_t out_capacity);

#ifdef __cplusplus
}
#endif

#endif
