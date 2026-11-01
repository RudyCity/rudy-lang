#include "rudy/ai/native/lfm3_attention_model.h"
#include "rudy/ai/native/cpu/scalar.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

static bool load_f32_norm(const RudyNativeTensorView* view, size_t expected,
                          float* out) {
    if (!view || !view->is_valid || !view->desc || !view->data_ptr ||
        view->desc->quant_type != RUDY_NATIVE_QUANT_F32 ||
        view->desc->n_dims != 1 || view->desc->dims[0] != expected ||
        expected > SIZE_MAX / sizeof(float) ||
        view->byte_length < expected * sizeof(float) || !out) return false;
    memcpy(out, view->data_ptr, expected * sizeof(float));
    for (size_t i = 0; i < expected; ++i)
        if (!isfinite(out[i])) return false;
    return true;
}

static bool project(const RudyNativeTensorView* view,
                    const float* input, size_t columns,
                    float* output, size_t rows) {
    if (!view || !view->is_valid || !view->desc || !input || !output ||
        view->desc->n_dims != 2 || view->desc->dims[0] != columns ||
        view->desc->dims[1] != rows) return false;
    for (size_t r = 0; r < rows; ++r) {
        if (!rudy_native_tensor_view_row_dot_f32(view, r, input, columns,
                                                  &output[r]) ||
            !isfinite(output[r])) return false;
    }
    return true;
}

static bool valid_config(const RudyLFM3AttnLayerWeights* w,
                         const RudyLFM3AttentionState* s,
                         uint32_t idx) {
    if (!w || !w->is_valid || !s || s->magic != RUDY_LFM3_ATTN_MAGIC ||
        idx != w->layer_idx || idx >= RUDY_LFM3_LAYER_COUNT ||
        w->type != rudy_lfm3_expected_layer_type(idx)) return false;
    const RudyLFM3AttentionConfig* c = &s->config;
    const RudyLFM3AttentionKind kind = w->type == RUDY_LFM3_LAYER_ATTN_SWA
        ? RUDY_LFM3_ATTENTION_SWA : RUDY_LFM3_ATTENTION_GLOBAL;
    if (w->type != RUDY_LFM3_LAYER_ATTN_SWA &&
        w->type != RUDY_LFM3_LAYER_ATTN_GLOBAL) return false;
    return c->query_heads == 16 && c->kv_heads == 4 && c->head_dim == 128 &&
        c->kind == kind &&
        (kind == RUDY_LFM3_ATTENTION_SWA
             ? c->capacity == 256 && c->window == 256 &&
               c->rope_theta == 10000.0f
             : c->window == 0 && c->rope_theta == 1000000.0f);
}

bool rudy_lfm3_attention_block_step(const RudyLFM3AttnLayerWeights* weights,
                                    RudyLFM3AttentionState* state,
                                    uint32_t layer_idx,
                                    float rms_eps,
                                    const float* hidden_in,
                                    float* hidden_out) {
    if (!hidden_in || !hidden_out ||
        !valid_config(weights, state, layer_idx) ||
        !isfinite(rms_eps) || rms_eps <= 0.0f) return false;

    enum { D = 2048, H = 128, NK = 512, NH = 16 };
    float pre_scale[D], post_scale[D], q_scale[H], k_scale[H];
    float normed[D], q[D], k[NK], v[NK], gate[NH], attended[D];
    float projected[D], post[D];

    if (!load_f32_norm(&weights->attn_norm, D, pre_scale) ||
        !load_f32_norm(&weights->post_attention_norm, D, post_scale) ||
        !load_f32_norm(&weights->attn_q_norm, H, q_scale) ||
        !load_f32_norm(&weights->attn_k_norm, H, k_scale) ||
        !rudy_native_scalar_rmsnorm(hidden_in, pre_scale, normed, D, rms_eps))
        return false;

    if (!project(&weights->attn_q, normed, D, q, D) ||
        !project(&weights->attn_k, normed, D, k, NK) ||
        !project(&weights->attn_v, normed, D, v, NK) ||
        !project(&weights->attn_gate, normed, D, gate, NH))
        return false;

    for (uint32_t h = 0; h < NH; ++h) {
        float tmp[H];
        if (!rudy_native_scalar_rmsnorm(q + h * H, q_scale, tmp, H, rms_eps))
            return false;
        memcpy(q + h * H, tmp, sizeof(tmp));
    }
    for (uint32_t h = 0; h < 4u; ++h) {
        float tmp[H];
        if (!rudy_native_scalar_rmsnorm(k + h * H, k_scale, tmp, H, rms_eps))
            return false;
        memcpy(k + h * H, tmp, sizeof(tmp));
    }

    /* Cache rollback record for exactly one slot. No allocation, state stays
     * unchanged when projection fails after the causal attention step. */
    const size_t kv_elements = (size_t)state->config.kv_heads *
                               state->config.head_dim;
    if (kv_elements != NK || !state->config.capacity) return false;
    const size_t slot = (size_t)(state->next_position % state->config.capacity);
    const uint64_t prior_position = state->positions[slot];
    const uint64_t prior_next = state->next_position;
    const size_t prior_cached = state->cached_tokens;
    float saved_k[NK], saved_v[NK];
    memcpy(saved_k, state->key_cache + slot * NK, sizeof(saved_k));
    memcpy(saved_v, state->value_cache + slot * NK, sizeof(saved_v));

    if (!rudy_lfm3_attention_step(state, q, k, v, gate, prior_next,
                                  attended, D))
        return false;

    if (!project(&weights->attn_output, attended, D, projected, D) ||
        !rudy_native_scalar_rmsnorm(projected, post_scale, post, D, rms_eps))
        goto rollback;
    for (size_t i = 0; i < D; ++i)
        if (!isfinite(hidden_in[i]) || !isfinite(post[i]) ||
            !isfinite(hidden_in[i] + post[i])) goto rollback;

    for (size_t i = 0; i < D; ++i)
        hidden_out[i] = hidden_in[i] + post[i];
    return true;

rollback:
    memcpy(state->key_cache + slot * NK, saved_k, sizeof(saved_k));
    memcpy(state->value_cache + slot * NK, saved_v, sizeof(saved_v));
    state->positions[slot] = prior_position;
    state->next_position = prior_next;
    state->cached_tokens = prior_cached;
    return false;
}
