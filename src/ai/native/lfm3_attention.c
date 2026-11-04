#include "rudy/ai/native/lfm3_attention.h"
#include "rudy/ai/native/lfm3_kv_fp16.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define RUDY_LFM3_ATTN_LIMIT (UINT64_C(262144))
#define RUDY_LFM3_ATTN_MAX_HEAD_DIM 128u
#define RUDY_LFM3_ATTN_MAX_QUERY_HEADS 16u
#define RUDY_LFM3_ATTN_MAX_KV_HEADS 4u

static bool all_finite(const float* values, size_t count) {
    if (!values) return false;
    for (size_t i = 0; i < count; ++i) if (!isfinite(values[i])) return false;
    return true;
}

static void zero_bytes_volatile(void* p, size_t n) {
    volatile unsigned char* v = (volatile unsigned char*)p;
    while (n--) *v++ = 0;
}

static uint64_t g_lfm3_attn_steps_total = 0;
static uint64_t g_lfm3_attn_steps_time_major = 0;
static uint64_t g_lfm3_attn_steps_legacy_f32 = 0;
static uint64_t g_lfm3_attn_steps_paged_fp16 = 0;

void rudy_lfm3_attention_get_branch_stats(uint64_t* out_total_steps,
                                         uint64_t* out_time_major_steps,
                                         uint64_t* out_legacy_f32_steps,
                                         uint64_t* out_paged_fp16_steps) {
    if (out_total_steps) *out_total_steps = g_lfm3_attn_steps_total;
    if (out_time_major_steps) *out_time_major_steps = g_lfm3_attn_steps_time_major;
    if (out_legacy_f32_steps) *out_legacy_f32_steps = g_lfm3_attn_steps_legacy_f32;
    if (out_paged_fp16_steps) *out_paged_fp16_steps = g_lfm3_attn_steps_paged_fp16;
}

void rudy_lfm3_attention_reset_branch_stats(void) {
    g_lfm3_attn_steps_total = 0;
    g_lfm3_attn_steps_time_major = 0;
    g_lfm3_attn_steps_legacy_f32 = 0;
    g_lfm3_attn_steps_paged_fp16 = 0;
}

static bool config_valid(const RudyLFM3AttentionConfig* c) {
    if (!c || c->query_heads == 0 || c->query_heads > RUDY_LFM3_ATTN_MAX_QUERY_HEADS ||
        c->kv_heads == 0 || c->kv_heads > RUDY_LFM3_ATTN_MAX_KV_HEADS ||
        c->query_heads % c->kv_heads != 0 ||
        c->head_dim == 0 || c->head_dim > RUDY_LFM3_ATTN_MAX_HEAD_DIM ||
        c->head_dim % 4u != 0u || c->capacity == 0 ||
        c->capacity > RUDY_LFM3_ATTN_LIMIT ||
        !isfinite(c->rope_theta) || c->rope_theta <= 1.0f) return false;
    if (c->kind == RUDY_LFM3_ATTENTION_SWA)
        return c->window > 0 && c->capacity == c->window &&
               c->window <= RUDY_LFM3_ATTN_SWA_WINDOW;
    if (c->kind == RUDY_LFM3_ATTENTION_GLOBAL)
        return c->window == 0u;
    return false;
}

bool rudy_lfm3_attention_state_init(RudyLFM3AttentionState* state,
                                   const RudyLFM3AttentionConfig* config,
                                   size_t max_cache_bytes) {
    if (!state || !config_valid(config) || state->magic == RUDY_LFM3_ATTN_MAGIC)
        return false;
    memset(state, 0, sizeof(*state));
    const size_t n = (size_t)config->capacity * config->kv_heads * config->head_dim;
    /* config_valid caps capacity at 262144; its uint64 position array
     * therefore always fits even a 32-bit size_t. Keep checked KV sizing. */
    if (n > SIZE_MAX / (2u * sizeof(float))) return false;
    const size_t data_bytes = n * 2u * sizeof(float);
    const size_t pos_bytes = (size_t)config->capacity * sizeof(uint64_t);
    if (data_bytes > max_cache_bytes || pos_bytes > max_cache_bytes - data_bytes)
        return false;
    state->key_cache = (float*)calloc(n, sizeof(float));
    state->value_cache = (float*)calloc(n, sizeof(float));
    state->positions = (uint64_t*)calloc(config->capacity, sizeof(uint64_t));
    if (!state->key_cache || !state->value_cache || !state->positions) {
        rudy_lfm3_attention_state_free(state);
        return false;
    }
    state->config = *config;
    state->magic = RUDY_LFM3_ATTN_MAGIC;
    return true;
}


bool rudy_lfm3_attention_state_init_paged_fp16(
    RudyLFM3AttentionState* state,const RudyLFM3AttentionConfig* cfg,
    size_t max_cache_bytes) {
    if(!state || !config_valid(cfg) ||
       state->magic==RUDY_LFM3_ATTN_MAGIC) return false;
    memset(state,0,sizeof(*state));
    RudyLFM3PagedFp16KVCache* p=
        (RudyLFM3PagedFp16KVCache*)calloc(1,sizeof(*p));
    if(!p) return false;
    if(!rudy_lfm3_paged_fp16_kv_init(p,cfg,max_cache_bytes)) {
        free(p);
        return false;
    }
    state->config=*cfg;
    state->paged_fp16=p;
    state->magic=RUDY_LFM3_ATTN_MAGIC;
    return true;
}
bool rudy_lfm3_attention_checkpoint(
    const RudyLFM3AttentionState* state,
    RudyLFM3AttentionCheckpoint* out) {
    if(!state || state->magic!=RUDY_LFM3_ATTN_MAGIC || !out ||
       !state->config.capacity ||
       state->next_position>=RUDY_LFM3_ATTN_LIMIT ||
       (state->config.kind==RUDY_LFM3_ATTENTION_GLOBAL &&
        state->next_position>=state->config.capacity))
        return false;
    RudyLFM3AttentionCheckpoint snap={0};
    snap.next_position=state->next_position;
    snap.cached_tokens=state->cached_tokens;
    if(state->paged_fp16) {
        RudyLFM3PagedFp16KVSnapshot half={0};
        if(!rudy_lfm3_paged_fp16_kv_checkpoint(
                state->paged_fp16,&half) ||
           half.next_position!=state->next_position ||
           half.cached_tokens!=state->cached_tokens)
            return false;
        snap.paged_mode=true;
        snap.had_page=half.had_page;
        snap.position_at_slot=half.position_at_slot;
        memcpy(snap.key_half,half.key,sizeof(half.key));
        memcpy(snap.value_half,half.value,sizeof(half.value));
    } else {
        if(!state->key_cache || !state->value_cache || !state->positions ||
           state->cached_tokens>state->config.capacity) return false;
        const size_t stride=(size_t)state->config.kv_heads*
                            state->config.head_dim;
        const size_t slot=(size_t)(state->next_position%
                                   state->config.capacity);
        snap.position_at_slot=state->positions[slot];
        memcpy(snap.key,state->key_cache+slot*stride,
               stride*sizeof(float));
        memcpy(snap.value,state->value_cache+slot*stride,
               stride*sizeof(float));
    }
    *out=snap;
    return true;
}
bool rudy_lfm3_attention_rollback(
    RudyLFM3AttentionState* state,
    const RudyLFM3AttentionCheckpoint* snap) {
    if(!state || state->magic!=RUDY_LFM3_ATTN_MAGIC || !snap ||
       (state->paged_fp16!=NULL)!=snap->paged_mode ||
       state->next_position<snap->next_position ||
       state->next_position-snap->next_position>1u)
        return false;
    if(state->paged_fp16) {
        RudyLFM3PagedFp16KVSnapshot half={0};
        half.next_position=snap->next_position;
        half.cached_tokens=snap->cached_tokens;
        half.position_at_slot=snap->position_at_slot;
        half.had_page=snap->had_page;
        memcpy(half.key,snap->key_half,sizeof(half.key));
        memcpy(half.value,snap->value_half,sizeof(half.value));
        if(!rudy_lfm3_paged_fp16_kv_rollback(state->paged_fp16,&half))
            return false;
    } else {
        if(!state->key_cache || !state->value_cache ||
           !state->positions) return false;
        const size_t stride=(size_t)state->config.kv_heads*
                            state->config.head_dim;
        const size_t slot=(size_t)(snap->next_position%
                                   state->config.capacity);
        memcpy(state->key_cache+slot*stride,snap->key,
               stride*sizeof(float));
        memcpy(state->value_cache+slot*stride,snap->value,
               stride*sizeof(float));
        state->positions[slot]=snap->position_at_slot;
    }
    state->next_position=snap->next_position;
    state->cached_tokens=snap->cached_tokens;
    return true;
}

/* Arrays are initially zero-filled by calloc and only a successful causal
 * attention step publishes one KV slot. Therefore an in-use sequence owns
 * exactly cached_tokens slots (with a wrap-around only for SWA).
 *
 * Do not write to untouched pages in large global caches on reset/free:
 * fully clearing a 256K-token virtual capacity faults gigabytes of zero
 * pages into RSS. A volatile store preserves secure scrubbing for live KV.
 * Validate the ring before writing anything so failed resets are atomic. */
static bool scrub_live_cache(RudyLFM3AttentionState* state) {
    const size_t cap = state->config.capacity;
    const size_t used = state->cached_tokens;
    if (!cap || used > cap ||
        state->next_position < (uint64_t)used ||
        !state->key_cache || !state->value_cache || !state->positions)
        return false;
    const size_t stride = (size_t)state->config.kv_heads *
                          state->config.head_dim;
    const uint64_t first = state->next_position - (uint64_t)used;
    for (size_t i = 0; i < used; ++i) {
        const uint64_t position = first + (uint64_t)i;
        const size_t slot = (size_t)(position % cap);
        if (state->positions[slot] != position) return false;
    }
    for (size_t i = 0; i < used; ++i) {
        const size_t slot = (size_t)((first + (uint64_t)i) % cap);
        zero_bytes_volatile(state->key_cache + slot * stride,
                            stride * sizeof(float));
        zero_bytes_volatile(state->value_cache + slot * stride,
                            stride * sizeof(float));
        zero_bytes_volatile(&state->positions[slot], sizeof(uint64_t));
    }
    return true;
}

bool rudy_lfm3_attention_state_reset(RudyLFM3AttentionState* state) {
    if (!state || state->magic != RUDY_LFM3_ATTN_MAGIC) return false;
    if (state->paged_fp16) {
        if(!rudy_lfm3_paged_fp16_kv_reset(state->paged_fp16)) return false;
    } else if (!scrub_live_cache(state)) return false;
    state->cached_tokens = 0;
    state->next_position = 0;
    return true;
}

void rudy_lfm3_attention_state_free(RudyLFM3AttentionState* state) {
    if (!state) return;
    if (state->paged_fp16) {
        rudy_lfm3_paged_fp16_kv_free(state->paged_fp16);
        free(state->paged_fp16);
        memset(state,0,sizeof(*state));
        return;
    }
    if (state->magic == RUDY_LFM3_ATTN_MAGIC &&
        !scrub_live_cache(state)) {
        /* Malformed state metadata: fall back to clearing the entire
         * allocation instead of leaving unknown sensitive cache slots. */
        const size_t n = (size_t)state->config.capacity *
                         state->config.kv_heads * state->config.head_dim;
        if (state->key_cache)
            zero_bytes_volatile(state->key_cache, n * sizeof(float));
        if (state->value_cache)
            zero_bytes_volatile(state->value_cache, n * sizeof(float));
        if (state->positions)
            zero_bytes_volatile(state->positions,
                                state->config.capacity * sizeof(uint64_t));
    }
    free(state->key_cache);
    free(state->value_cache);
    free(state->positions);
    memset(state, 0, sizeof(*state));
}

bool rudy_lfm3_attention_apply_rope(float* head, uint32_t head_dim,
                                   uint64_t position, float theta,
                                   RudyLFM3AttentionKind kind) {
    if (!head || head_dim == 0 || head_dim > 128 || (head_dim % 4u) ||
        position >= RUDY_LFM3_ATTN_LIMIT || !isfinite(theta) || theta <= 1.0f ||
        (kind != RUDY_LFM3_ATTENTION_GLOBAL &&
         kind != RUDY_LFM3_ATTENTION_SWA) ||
        !all_finite(head, head_dim)) return false;
    const uint32_t half = head_dim / 2;
    const uint32_t active_pairs =
        (kind == RUDY_LFM3_ATTENTION_GLOBAL) ? half / 2u : half;
    for (uint32_t i = 0; i < active_pairs; ++i) {
        const double angle = (double)position *
            pow((double)theta, -(2.0 * (double)i / (double)head_dim));
        const float co = (float)cos(angle);
        const float si = (float)sin(angle);
        const float left = head[i], right = head[i + half];
        head[i] = left * co - right * si;
        head[i + half] = left * si + right * co;
        if (!isfinite(head[i]) || !isfinite(head[i + half])) return false;
    }
    return true;
}

/* One position has identical RoPE angles for every Q/K head. Precompute once
 * per attention step rather than repeating 20 sets of pow/cos/sin calls.
 * Keep the exported single-head implementation intact as a parity reference.
 * The coefficient formula and FP32 rounding are intentionally identical. */
static bool prepare_rope_coefficients(uint32_t head_dim, uint64_t position,
                                      float theta, RudyLFM3AttentionKind kind,
                                      float co[64], float si[64]) {
    const uint32_t half = head_dim / 2u;
    const uint32_t pairs =
        kind == RUDY_LFM3_ATTENTION_GLOBAL ? half / 2u : half;
    for (uint32_t i = 0; i < pairs; ++i) {
        const double angle = (double)position *
            pow((double)theta, -(2.0 * (double)i / (double)head_dim));
        co[i] = (float)cos(angle);
        si[i] = (float)sin(angle);
        if (!isfinite(co[i]) || !isfinite(si[i])) return false;
    }
    return true;
}

static bool apply_rope_coefficients(float* head, uint32_t head_dim,
                                    RudyLFM3AttentionKind kind,
                                    const float co[64], const float si[64]) {
    const uint32_t half = head_dim / 2u;
    const uint32_t pairs =
        kind == RUDY_LFM3_ATTENTION_GLOBAL ? half / 2u : half;
    for (uint32_t i = 0; i < pairs; ++i) {
        const float left = head[i], right = head[i + half];
        head[i] = left * co[i] - right * si[i];
        head[i + half] = left * si[i] + right * co[i];
        if (!isfinite(head[i]) || !isfinite(head[i + half])) return false;
    }
    return true;
}

/* Experimental single-pass causal/online softmax. All accumulation is
 * double precision and scaled by max-subtraction before exponentiation.
 * No score vector is materialized; each past K/V row is read only once.
 * The current token is deliberately not published until the entire head
 * group succeeds. Failed reads/non-finite values leave state/output intact.
 * The older two-pass implementation is the default numerical oracle.
 */
static bool attention_streaming_output(
    const RudyLFM3AttentionState* state,
    const float* qrot,const float* krot,const float* current_v,
    const float* gates,uint64_t pos,float* result) {
    const RudyLFM3AttentionConfig* c=&state->config;
    const size_t past=state->cached_tokens;
    if(past>c->capacity || pos<(uint64_t)past) return false;
    const double scale=1.0/sqrt((double)c->head_dim);
    const uint64_t earliest=
        (c->kind==RUDY_LFM3_ATTENTION_SWA && pos+1u>c->window)
        ? pos+1u-c->window : 0u;
    for(uint32_t head=0;head<c->query_heads;++head) {
        const uint32_t kvh=head/(c->query_heads/c->kv_heads);
        const float* qh=qrot+(size_t)head*c->head_dim;
        double largest=-DBL_MAX;
        double denominator=0.0;
        double numerators[128]={0};
        for(size_t t=0;t<=past;++t) {
            const bool candidate=t==past;
            const uint64_t position=pos-(uint64_t)past+(uint64_t)t;
            if(position<earliest) continue;
            float decoded_key[128],decoded_value[128];
            const float* key=NULL;
            const float* value=NULL;
            if(candidate) {
                key=krot+(size_t)kvh*c->head_dim;
                value=current_v+(size_t)kvh*c->head_dim;
            } else if(state->paged_fp16) {
                if(!rudy_lfm3_paged_fp16_kv_read_head(
                    state->paged_fp16,position,kvh,
                    decoded_key,decoded_value,c->head_dim)) return false;
                key=decoded_key;
                value=decoded_value;
            } else {
                const size_t slot=(size_t)(position%c->capacity);
                if(!state->positions || !state->key_cache ||
                   !state->value_cache ||
                   state->positions[slot]!=position) return false;
                key=state->key_cache+
                    (slot*c->kv_heads+kvh)*c->head_dim;
                value=state->value_cache+
                    (slot*c->kv_heads+kvh)*c->head_dim;
            }
            double dot=0.0;
            for(uint32_t j=0;j<c->head_dim;++j)
                dot+=(double)qh[j]*(double)key[j];
            const double score=dot*scale;
            if(!isfinite(score)) return false;
            /* First token has no preceding maximum, so it has full weight. */
            const double new_largest=score>largest?score:largest;
            const double old_weight=denominator==0.0?0.0:
                exp(largest-new_largest);
            const double new_weight=exp(score-new_largest);
            denominator=denominator*old_weight+new_weight;
            if(!isfinite(denominator) || denominator<=0.0) return false;
            for(uint32_t j=0;j<c->head_dim;++j) {
                numerators[j]=numerators[j]*old_weight+
                    new_weight*(double)value[j];
                if(!isfinite(numerators[j])) return false;
            }
            largest=new_largest;
        }
        if(denominator<=0.0 || !isfinite(denominator)) return false;
        const double gate=1.0/(1.0+exp(-(double)gates[head]));
        for(uint32_t j=0;j<c->head_dim;++j) {
            const double output=gate*numerators[j]/denominator;
            if(!isfinite(output) || fabs(output)>FLT_MAX) return false;
            result[(size_t)head*c->head_dim+j]=(float)output;
        }
    }
    return true;
}
bool rudy_lfm3_attention_set_streaming(
    RudyLFM3AttentionState* state,bool enable) {
    if(!state || state->magic!=RUDY_LFM3_ATTN_MAGIC ||
       state->cached_tokens || state->next_position) return false;
    state->experimental_streaming=enable;
    return true;
}

bool rudy_lfm3_attention_step(RudyLFM3AttentionState* state,
                             const float* q, const float* k, const float* v,
                             const float* raw_head_gate,
                             uint64_t absolute_position,
                             float* out, size_t out_capacity) {
    if (!state || state->magic != RUDY_LFM3_ATTN_MAGIC ||
        !q || !k || !v || !raw_head_gate || !out) return false;
    const RudyLFM3AttentionConfig* c = &state->config;
    if (absolute_position != state->next_position ||
        absolute_position >= RUDY_LFM3_ATTN_LIMIT ||
        (c->kind == RUDY_LFM3_ATTENTION_GLOBAL &&
         absolute_position >= c->capacity) ||
        out_capacity < (size_t)c->query_heads * c->head_dim) return false;
    const size_t qelems = (size_t)c->query_heads * c->head_dim;
    const size_t kele = (size_t)c->kv_heads * c->head_dim;
    if (!all_finite(q, qelems) || !all_finite(k, kele) ||
        !all_finite(v, kele) || !all_finite(raw_head_gate, c->query_heads)) return false;

    float qrot[16u * 128u], krot[4u * 128u];
    float next_out[16u * 128u];
    memcpy(qrot, q, qelems * sizeof(float));
    memcpy(krot, k, kele * sizeof(float));
    float rope_co[64], rope_si[64];
    if (!prepare_rope_coefficients(c->head_dim, absolute_position,
                                   c->rope_theta, c->kind, rope_co, rope_si))
        return false;
    for (uint32_t h = 0; h < c->query_heads; ++h)
        if (!apply_rope_coefficients(qrot + (size_t)h * c->head_dim,
                                     c->head_dim, c->kind, rope_co, rope_si))
            return false;
    for (uint32_t h = 0; h < c->kv_heads; ++h)
        if (!apply_rope_coefficients(krot + (size_t)h * c->head_dim,
                                     c->head_dim, c->kind, rope_co, rope_si))
            return false;

    if(state->experimental_streaming) {
        if(!attention_streaming_output(state,qrot,krot,v,
                                       raw_head_gate,absolute_position,
                                       next_out)) return false;
        /* Exact same commit rules as the checked two-pass implementation. */
        const size_t slot=(size_t)(absolute_position%c->capacity);
        if(state->paged_fp16) {
            if(!rudy_lfm3_paged_fp16_kv_append(
                state->paged_fp16,absolute_position,krot,v)) return false;
        } else {
            if(!state->key_cache || !state->value_cache || !state->positions)
                return false;
            memcpy(state->key_cache+slot*kele,krot,kele*sizeof(float));
            memcpy(state->value_cache+slot*kele,v,kele*sizeof(float));
            state->positions[slot]=absolute_position;
        }
        if(state->cached_tokens<c->capacity) ++state->cached_tokens;
        ++state->next_position;
        memcpy(out,next_out,qelems*sizeof(float));
        return true;
    }

    const size_t past = state->cached_tokens;
    /* existing cache is at most capacity-1: in SWA, oldest slot gets evicted
     * by the candidate, but stays untouched until the transaction commits. */
    const size_t available = past + 1u;
    if (available == 0 || available > SIZE_MAX / sizeof(double)) return false;
    /* SWA uses at most 256 live tokens. Keep the 257-score softmax
     * scratch on the stack for SWA and short global contexts, avoiding a
     * malloc/free pair on every generated token. Larger global contexts
     * retain checked heap allocation so stack use stays bounded.
     * RUDY_LFM3_ATTN_FORCE_HEAP_SCORES is a benchmark-only control. */
    double local_scores[RUDY_LFM3_ATTN_SWA_WINDOW + 1u];
    double* scores = local_scores;
    bool heap_scores = false;
#if defined(RUDY_LFM3_ATTN_FORCE_HEAP_SCORES)
    const bool use_heap_scores = true;
#else
    const bool use_heap_scores =
        available > RUDY_LFM3_ATTN_SWA_WINDOW + 1u;
#endif
    if (use_heap_scores) {
        scores = (double*)malloc(available * sizeof(double));
        if (!scores) return false;
        heap_scores = true;
    }
    const double scale = 1.0 / sqrt((double)c->head_dim);
    const uint64_t earliest =
        (c->kind == RUDY_LFM3_ATTENTION_SWA &&
         absolute_position + 1u > c->window)
            ? absolute_position + 1u - c->window : 0u;
    const char* e35_mode=getenv("RUDY_LFM3_EXPERIMENTAL_F32_TIME_MAJOR");
    /* Short-context model A/B did not improve consistently. Only select
     * time-major at the measured long-history cross-over; unrequested
     * inference and tiny contexts keep the established FP32 algorithm. */
    const bool sufficiently_long=(c->kind==RUDY_LFM3_ATTENTION_SWA)
        ? past>=128u : past>=512u;
    const bool use_time_major=
        !state->paged_fp16 && sufficiently_long &&
        e35_mode && strcmp(e35_mode,"1")==0;
    if (state->paged_fp16) {
        g_lfm3_attn_steps_paged_fp16++;
    } else if (use_time_major) {
        g_lfm3_attn_steps_time_major++;
    } else {
        g_lfm3_attn_steps_legacy_f32++;
    }
    g_lfm3_attn_steps_total++;
    bool success = true;
    for (uint32_t head = 0; head < c->query_heads && success; ++head) {
        const size_t kvh = (size_t)head / (c->query_heads / c->kv_heads);
        const float* qh = qrot + (size_t)head * c->head_dim;
        size_t count = 0;
        double highest = -DBL_MAX;
        for (size_t t = 0; t < past && success; ++t) {
            const uint64_t pos = absolute_position - (uint64_t)past + (uint64_t)t;
            if (pos < earliest) continue;
            const size_t slot = (size_t)(pos % c->capacity);
            float decoded_k[128];
            if(state->paged_fp16) {
                if(!rudy_lfm3_paged_fp16_kv_read_head(
                        state->paged_fp16,pos,(uint32_t)kvh,
                        decoded_k,NULL,c->head_dim)) {
                    success=false;break;
                }
            } else if(state->positions[slot] != pos) {
                success=false;break;
            }
            const float* pk = state->paged_fp16
                ? decoded_k
                : state->key_cache+(slot*c->kv_heads+kvh)*c->head_dim;
            double score = 0.0;
            for (uint32_t j = 0; j < c->head_dim; ++j)
                score += (double)qh[j] * (double)pk[j];
            score *= scale;
            if (!isfinite(score)) { success = false; break; }
            scores[count++] = score;
            if (score > highest) highest = score;
        }
        double current = 0.0;
        for (uint32_t j = 0; j < c->head_dim; ++j)
            current += (double)qh[j] * (double)krot[kvh * c->head_dim + j];
        current *= scale;
        if (!isfinite(current)) { success = false; break; }
        scores[count++] = current;
        if (current > highest) highest = current;
        double denominator = 0.0;
        for (size_t i = 0; i < count; ++i) {
            scores[i] = exp(scores[i] - highest);
            denominator += scores[i];
        }
        if (!isfinite(denominator) || denominator <= 0.0) {
            success = false; break;
        }
        const double gate = 1.0 / (1.0 + exp(-(double)raw_head_gate[head]));
        if (state->paged_fp16) {
            /* Time-major loop: each V head is decoded ONCE per past token,
             * instead of once per output dimension. Accumulate in double
             * in the same token order as the original scalar FP32 path. */
            double numerators[128]={0};
            size_t score_idx=0;
            for(size_t t=0;t<past && success;++t) {
                const uint64_t pos=absolute_position-(uint64_t)past+
                                   (uint64_t)t;
                if(pos<earliest) continue;
                float decoded_v[128];
                if(!rudy_lfm3_paged_fp16_kv_read_head(
                        state->paged_fp16,pos,(uint32_t)kvh,
                        NULL,decoded_v,c->head_dim)) {
                    success=false;
                    break;
                }
                const double weight=scores[score_idx++];
                for(uint32_t j=0;j<c->head_dim;++j)
                    numerators[j]+=weight*(double)decoded_v[j];
            }
            if(!success) break;
            for(uint32_t j=0;j<c->head_dim;++j) {
                const double numerator=numerators[j]+
                    scores[count-1u]*(double)v[kvh*c->head_dim+j];
                const double value=gate*numerator/denominator;
                if(!isfinite(value) || fabs(value)>3.402823466e38) {
                    success=false;
                    break;
                }
                next_out[(size_t)head*c->head_dim+j]=(float)value;
            }
        } else {
            /* E35: optional time-major value accumulation. Every output
             * dimension still sees scores in the same chronological order
             * and performs the same F64 operations as the original path.
             * Improves spatial locality for long GLOBAL and wrapped SWA KV.
             * Opt-in only pending full-model and production benchmarks. */
            if(use_time_major) {
                double numerators[128]={0};
                size_t score_idx=0;
                for(size_t t=0;t<past;++t) {
                    const uint64_t pos=absolute_position-(uint64_t)past+
                                       (uint64_t)t;
                    if(pos<earliest)continue;
                    const size_t slot=(size_t)(pos%c->capacity);
                    const float* pv=state->value_cache+
                        (slot*c->kv_heads+kvh)*c->head_dim;
                    const double weight=scores[score_idx++];
                    for(uint32_t j=0;j<c->head_dim;++j)
                        numerators[j]+=weight*(double)pv[j];
                }
                for(uint32_t j=0;j<c->head_dim && success;++j) {
                    const double numerator=numerators[j]+
                        scores[count-1u]*(double)v[kvh*c->head_dim+j];
                    const double value=gate*numerator/denominator;
                    if(!isfinite(value) || fabs(value)>3.402823466e38) {
                        success=false;
                        break;
                    }
                    next_out[(size_t)head*c->head_dim+j]=(float)value;
                }
            } else for (uint32_t j=0;j<c->head_dim && success;++j) {
                double numerator=0.0;
                size_t score_idx=0;
                for(size_t t=0;t<past;++t) {
                    const uint64_t pos=absolute_position-(uint64_t)past+
                                       (uint64_t)t;
                    if(pos<earliest) continue;
                    const size_t slot=(size_t)(pos%c->capacity);
                    const float* pv=state->value_cache+
                        (slot*c->kv_heads+kvh)*c->head_dim;
                    numerator+=scores[score_idx++]*(double)pv[j];
                }
                numerator+=scores[count-1u]*
                           (double)v[kvh*c->head_dim+j];
                const double value=gate*numerator/denominator;
                if(!isfinite(value) || fabs(value)>3.402823466e38) {
                    success=false;
                    break;
                }
                next_out[(size_t)head*c->head_dim+j]=(float)value;
            }
        }
    }
    if (heap_scores) free(scores);
    if (!success) return false;

    const size_t slot = (size_t)(absolute_position % c->capacity);
    if(state->paged_fp16) {
        if(!rudy_lfm3_paged_fp16_kv_append(
                state->paged_fp16,absolute_position,krot,v)) return false;
    } else {
        memcpy(state->key_cache + slot * kele, krot, kele * sizeof(float));
        memcpy(state->value_cache + slot * kele, v, kele * sizeof(float));
        state->positions[slot] = absolute_position;
    }
    if (state->cached_tokens < c->capacity) state->cached_tokens++;
    state->next_position++;
    memcpy(out, next_out, qelems * sizeof(float));
    return true;
}
