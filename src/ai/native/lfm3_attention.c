#include "rudy/ai/native/lfm3_attention.h"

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
    if (n > SIZE_MAX / (2u * sizeof(float)) ||
        (size_t)config->capacity > SIZE_MAX / sizeof(uint64_t)) return false;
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

bool rudy_lfm3_attention_state_reset(RudyLFM3AttentionState* state) {
    if (!state || state->magic != RUDY_LFM3_ATTN_MAGIC) return false;
    const size_t n = (size_t)state->config.capacity *
                     state->config.kv_heads * state->config.head_dim;
    memset(state->key_cache, 0, n * sizeof(float));
    memset(state->value_cache, 0, n * sizeof(float));
    memset(state->positions, 0, state->config.capacity * sizeof(uint64_t));
    state->cached_tokens = 0;
    state->next_position = 0;
    return true;
}

void rudy_lfm3_attention_state_free(RudyLFM3AttentionState* state) {
    if (!state) return;
    if (state->magic == RUDY_LFM3_ATTN_MAGIC) {
        const size_t n = (size_t)state->config.capacity *
                         state->config.kv_heads * state->config.head_dim;
        if (state->key_cache) zero_bytes_volatile(state->key_cache, n * sizeof(float));
        if (state->value_cache) zero_bytes_volatile(state->value_cache, n * sizeof(float));
        if (state->positions) zero_bytes_volatile(
            state->positions, state->config.capacity * sizeof(uint64_t));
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

    const size_t past = state->cached_tokens;
    /* existing cache is at most capacity-1: in SWA, oldest slot gets evicted
     * by the candidate, but stays untouched until the transaction commits. */
    const size_t available = past + 1u;
    if (available == 0 || available > SIZE_MAX / sizeof(double)) return false;
    double* scores = (double*)malloc(available * sizeof(double));
    if (!scores) return false;
    const double scale = 1.0 / sqrt((double)c->head_dim);
    const uint64_t earliest =
        (c->kind == RUDY_LFM3_ATTENTION_SWA &&
         absolute_position + 1u > c->window)
            ? absolute_position + 1u - c->window : 0u;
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
            if (state->positions[slot] != pos) { success = false; break; }
            const float* pk = state->key_cache +
                (slot * c->kv_heads + kvh) * c->head_dim;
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
        for (uint32_t j = 0; j < c->head_dim && success; ++j) {
            double numerator = 0.0;
            size_t score_idx = 0;
            for (size_t t = 0; t < past; ++t) {
                const uint64_t pos = absolute_position - (uint64_t)past + (uint64_t)t;
                if (pos < earliest) continue;
                const size_t slot = (size_t)(pos % c->capacity);
                const float* pv = state->value_cache +
                    (slot * c->kv_heads + kvh) * c->head_dim;
                numerator += scores[score_idx++] * (double)pv[j];
            }
            numerator += scores[count - 1u] * (double)v[kvh * c->head_dim + j];
            const double value = gate * numerator / denominator;
            if (!isfinite(value) || fabs(value) > 3.402823466e38) {
                success = false; break;
            }
            next_out[(size_t)head * c->head_dim + j] = (float)value;
        }
    }
    free(scores);
    if (!success) return false;

    const size_t slot = (size_t)(absolute_position % c->capacity);
    memcpy(state->key_cache + slot * kele, krot, kele * sizeof(float));
    memcpy(state->value_cache + slot * kele, v, kele * sizeof(float));
    state->positions[slot] = absolute_position;
    if (state->cached_tokens < c->capacity) state->cached_tokens++;
    state->next_position++;
    memcpy(out, next_out, qelems * sizeof(float));
    return true;
}
