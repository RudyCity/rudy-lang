#include "rudy/ai/native/lfm3_forward.h"
#include "rudy/ai/native/lfm3_ffn.h"
#include "rudy/ai/native/lfm3_attention_model.h"
#include "rudy/ai/native/cpu/scalar.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct RudyLFM3StepKVBackup {
    uint64_t next_position;
    uint64_t position_at_slot;
    size_t cached_tokens;
    size_t slot;
    float key[512];
    float value[512];
    bool active;
} RudyLFM3StepKVBackup;

static bool checked_cache_admission(uint32_t capacity,
                                    size_t* out_bytes) {
    if (!out_bytes || capacity == 0 || capacity > RUDY_LFM3_CONTEXT_LENGTH)
        return false;
    const size_t num_floats = (size_t)capacity *
                    RUDY_LFM3_HEAD_COUNT_KV * RUDY_LFM3_HEAD_DIM;
    if (num_floats > (SIZE_MAX - (size_t)capacity * sizeof(uint64_t)) /
                           (2 * sizeof(float))) return false;
    *out_bytes = num_floats * 2 * sizeof(float) +
                 (size_t)capacity * sizeof(uint64_t);
    return true;
}

static bool valid_model(const RudyLFM3ModelDescriptor* model) {
    if (!model || !model->is_fully_validated ||
        model->lifecycle_state != RUDY_LFM3_STATE_LOADED ||
        !model->base.is_tensor_bound ||
        !model->base.output_norm_view.is_valid ||
        !model->base.has_tied_lm_head ||
        model->layer_norm_rms_epsilon <= 0.f ||
        !isfinite(model->layer_norm_rms_epsilon)) return false;
    for (uint32_t i = 0; i < RUDY_LFM3_LAYER_COUNT; ++i)
        if (!model->layers[i].is_valid ||
            model->layers[i].type != rudy_lfm3_expected_layer_type(i) ||
            model->layers[i].layer_idx != i) return false;
    return true;
}

/* Auditable memory admission before any allocation. In particular a
 * 256K F32 six-global-layer KV cache exceeds six GiB; callers must supply
 * a real, enforced per-session budget, not only an advertised context size. */
bool rudy_lfm3_forward_required_cache_bytes(uint32_t global_capacity,
                                             size_t* out_bytes) {
    if (!out_bytes || global_capacity == 0 ||
        global_capacity > RUDY_LFM3_CONTEXT_LENGTH) return false;
    size_t total = sizeof(RudyLFM3ShortConvState);
    for (uint32_t i=0; i<RUDY_LFM3_LAYER_COUNT; ++i) {
        if (!rudy_lfm3_is_attn_layer(i)) continue;
        const uint32_t capacity = rudy_lfm3_is_swa_layer(i)
            ? RUDY_LFM3_SLIDING_WINDOW : global_capacity;
        size_t current = 0;
        if (!checked_cache_admission(capacity,&current) ||
            current > SIZE_MAX - total) return false;
        total += current;
    }
    *out_bytes = total;
    return true;
}

void rudy_lfm3_forward_session_free(RudyLFM3ForwardSession* session) {
    if (!session) return;
    for (uint32_t i = 0; i < RUDY_LFM3_LAYER_COUNT; ++i)
        rudy_lfm3_attention_state_free(&session->attention_states[i]);
    if (session->conv_state) {
        rudy_lfm3_shortconv_state_free(session->conv_state);
        free(session->conv_state);
    }
    memset(session, 0, sizeof(*session));
}

bool rudy_lfm3_forward_session_init(RudyLFM3ForwardSession* session,
                                    const RudyLFM3ModelDescriptor* model,
                                    uint32_t global_capacity,
                                    size_t max_cache_bytes) {
    if (!session || session->magic == RUDY_LFM3_FORWARD_SESSION_MAGIC ||
        !valid_model(model) || global_capacity == 0 ||
        global_capacity > RUDY_LFM3_CONTEXT_LENGTH) return false;
    /* Object must be zero initialized; do not initialize over active session. */
    memset(session, 0, sizeof(*session));
    size_t required = 0;
    if (!rudy_lfm3_forward_required_cache_bytes(global_capacity, &required) ||
        required > max_cache_bytes) return false;
    session->model = model;
    session->global_capacity = global_capacity;
    session->conv_state =
        (RudyLFM3ShortConvState*)calloc(1, sizeof(RudyLFM3ShortConvState));
    if (!session->conv_state) goto fail;
    rudy_lfm3_shortconv_state_init(session->conv_state);
    for (uint32_t i = 0; i < RUDY_LFM3_LAYER_COUNT; ++i) {
        if (!rudy_lfm3_is_attn_layer(i)) continue;
        const bool swa = rudy_lfm3_is_swa_layer(i);
        const uint32_t capacity = swa
            ? RUDY_LFM3_SLIDING_WINDOW : global_capacity;
        RudyLFM3AttentionConfig config = {
            RUDY_LFM3_HEAD_COUNT, RUDY_LFM3_HEAD_COUNT_KV,
            RUDY_LFM3_HEAD_DIM, capacity,
            swa ? RUDY_LFM3_SLIDING_WINDOW : 0u,
            swa ? RUDY_LFM3_ATTENTION_SWA : RUDY_LFM3_ATTENTION_GLOBAL,
            swa ? RUDY_LFM3_ROPE_FREQ_BASE_SWA : RUDY_LFM3_ROPE_FREQ_BASE
        };
        size_t per_layer_bytes = 0;
        if (!checked_cache_admission(capacity, &per_layer_bytes) ||
            !rudy_lfm3_attention_state_init(
                &session->attention_states[i], &config, per_layer_bytes))
            goto fail;
    }
    session->magic = RUDY_LFM3_FORWARD_SESSION_MAGIC;
    return true;
fail:
    rudy_lfm3_forward_session_free(session);
    return false;
}

bool rudy_lfm3_forward_session_reset(RudyLFM3ForwardSession* session) {
    if (!session || session->magic != RUDY_LFM3_FORWARD_SESSION_MAGIC ||
        !session->conv_state ||
        !rudy_lfm3_shortconv_state_reset(session->conv_state))
        return false;
    for (uint32_t i = 0; i < RUDY_LFM3_LAYER_COUNT; ++i)
        if (rudy_lfm3_is_attn_layer(i) &&
            !rudy_lfm3_attention_state_reset(&session->attention_states[i]))
            return false;
    session->next_token = 0;
    return true;
}

static void restore_state(RudyLFM3ForwardSession* session,
                          const RudyLFM3ShortConvState* conv_backup,
                          const RudyLFM3StepKVBackup* kv_backup) {
    if (session->conv_state && conv_backup)
        memcpy(session->conv_state, conv_backup, sizeof(*conv_backup));
    for (uint32_t i = 0; i < RUDY_LFM3_LAYER_COUNT; ++i) {
        const RudyLFM3StepKVBackup* src = &kv_backup[i];
        if (!src->active) continue;
        RudyLFM3AttentionState* att = &session->attention_states[i];
        const size_t dim = RUDY_LFM3_HEAD_COUNT_KV * RUDY_LFM3_HEAD_DIM;
        memcpy(att->key_cache + src->slot * dim, src->key,
               dim * sizeof(float));
        memcpy(att->value_cache + src->slot * dim, src->value,
               dim * sizeof(float));
        att->positions[src->slot] = src->position_at_slot;
        att->next_position = src->next_position;
        att->cached_tokens = src->cached_tokens;
    }
}

static bool save_kv_state(const RudyLFM3ForwardSession* session,
                          RudyLFM3StepKVBackup* kv) {
    memset(kv, 0, RUDY_LFM3_LAYER_COUNT * sizeof(*kv));
    for (uint32_t i = 0; i < RUDY_LFM3_LAYER_COUNT; ++i) {
        if (!rudy_lfm3_is_attn_layer(i)) continue;
        const RudyLFM3AttentionState* att = &session->attention_states[i];
        if (att->magic != RUDY_LFM3_ATTN_MAGIC ||
            att->next_position != session->next_token ||
            !att->config.capacity || !att->key_cache ||
            !att->value_cache || !att->positions ||
            att->config.kv_heads * att->config.head_dim != 512u)
            return false;
        RudyLFM3StepKVBackup* out = &kv[i];
        out->slot = (size_t)(att->next_position % att->config.capacity);
        out->next_position = att->next_position;
        out->cached_tokens = att->cached_tokens;
        out->position_at_slot = att->positions[out->slot];
        memcpy(out->key, att->key_cache + out->slot * 512u,
               sizeof(out->key));
        memcpy(out->value, att->value_cache + out->slot * 512u,
               sizeof(out->value));
        out->active = true;
    }
    return true;
}

static bool rudy_lfm3_forward_token_core(RudyLFM3ForwardSession* session,
                             uint64_t token_id,
                             float* out_last_hidden,
                             float* out_final_normed,
                             float* per_layer_norms, bool publish_outputs) {
    if (!session || session->magic != RUDY_LFM3_FORWARD_SESSION_MAGIC ||
        !valid_model(session->model) || !session->conv_state ||
        (publish_outputs && (!out_last_hidden || !out_final_normed)) ||
        token_id >= RUDY_LFM3_VOCAB_SIZE ||
        session->next_token >= session->global_capacity ||
        session->next_token >= RUDY_LFM3_CONTEXT_LENGTH)
        return false;

    const RudyLFM3ModelDescriptor* model = session->model;
    RudyLFM3ShortConvState* conv_backup =
        (RudyLFM3ShortConvState*)malloc(sizeof(*conv_backup));
    RudyLFM3StepKVBackup* kv_backup =
        (RudyLFM3StepKVBackup*)calloc(RUDY_LFM3_LAYER_COUNT, sizeof(*kv_backup));
    if (!conv_backup || !kv_backup) {
        free(conv_backup);
        free(kv_backup);
        return false;
    }
    memcpy(conv_backup, session->conv_state, sizeof(*conv_backup));
    if (!save_kv_state(session, kv_backup)) {
        free(conv_backup);
        free(kv_backup);
        return false;
    }
    float current[RUDY_LFM3_EMBEDDING_DIM];
    float after_operator[RUDY_LFM3_EMBEDDING_DIM];
    float next[RUDY_LFM3_EMBEDDING_DIM];
    float norms[RUDY_LFM3_LAYER_COUNT];
    bool ok = rudy_native_lookup_embedding(
        &model->base, token_id, current, RUDY_LFM3_EMBEDDING_DIM);
    for (uint32_t i = 0; ok && i < RUDY_LFM3_LAYER_COUNT; ++i) {
        const RudyLFM3LayerDescriptor* layer = &model->layers[i];
        if (layer->type == RUDY_LFM3_LAYER_CONV)
            ok = rudy_lfm3_shortconv_block_step(
                &layer->conv, session->conv_state, i,
                model->layer_norm_rms_epsilon, current, after_operator);
        else
            ok = rudy_lfm3_attention_block_step(
                &layer->attn, &session->attention_states[i], i,
                model->layer_norm_rms_epsilon, current, after_operator);
        if (!ok) break;
        ok = rudy_lfm3_ffn_block_step(
            layer, model->layer_norm_rms_epsilon, after_operator, next);
        if (!ok) break;
        double sq = 0.0;
        for (uint32_t j = 0; j < RUDY_LFM3_EMBEDDING_DIM; ++j) {
            if (!isfinite(next[j])) { ok = false; break; }
            sq += (double)next[j] * (double)next[j];
        }
        if (!ok || !isfinite(sq)) { ok = false; break; }
        if (per_layer_norms) norms[i] = (float)sqrt(sq);
        memcpy(current, next, sizeof(current));
    }
    float final_hidden[RUDY_LFM3_EMBEDDING_DIM];
    if (ok && publish_outputs) {
        const RudyNativeTensorView* norm =
            &model->base.output_norm_view;
        if (!norm->is_valid || !norm->data_ptr || !norm->desc ||
            norm->desc->quant_type != RUDY_NATIVE_QUANT_F32 ||
            norm->desc->n_dims != 1 ||
            norm->desc->dims[0] != RUDY_LFM3_EMBEDDING_DIM ||
            norm->byte_length < sizeof(final_hidden))
            ok = false;
        else
            ok = rudy_native_scalar_rmsnorm(
                current, (const float*)norm->data_ptr, final_hidden,
                RUDY_LFM3_EMBEDDING_DIM, model->layer_norm_rms_epsilon);
    }
    if (ok && publish_outputs) {
        for (uint32_t j = 0; j < RUDY_LFM3_EMBEDDING_DIM; ++j)
            if (!isfinite(final_hidden[j])) { ok = false; break; }
    }
    if (!ok) restore_state(session, conv_backup, kv_backup);
    else {
        if (publish_outputs) {
            memcpy(out_last_hidden, current, sizeof(current));
            memcpy(out_final_normed, final_hidden, sizeof(final_hidden));
            if (per_layer_norms)
                memcpy(per_layer_norms, norms, sizeof(norms));
        }
        session->next_token++;
    }
    free(conv_backup);
    free(kv_backup);
    return ok;
}

/* Stateful, strictly causal prompt token without unused final RMSNorm output. */
bool rudy_lfm3_forward_token_prefill(RudyLFM3ForwardSession* session,
                                     uint64_t token_id) {
    return rudy_lfm3_forward_token_core(session, token_id,
                                        NULL, NULL, NULL, false);
}

bool rudy_lfm3_forward_token(RudyLFM3ForwardSession* session,
                              uint64_t token_id,
                              float* out_last_hidden,
                              float* out_final_normed,
                              float* per_layer_norms) {
    return rudy_lfm3_forward_token_core(session, token_id,
                                        out_last_hidden, out_final_normed,
                                        per_layer_norms, true);
}
