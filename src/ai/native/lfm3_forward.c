#include "rudy/ai/native/lfm3_forward.h"
#include "rudy/ai/native/lfm3_ffn.h"
#include "rudy/ai/native/lfm3_kv_fp16.h"
#include "rudy/ai/native/lfm3_attention_model.h"
#include "rudy/ai/native/cpu/scalar.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

typedef struct RudyLFM3StepKVBackup {
    RudyLFM3AttentionCheckpoint state;
    bool active;
} RudyLFM3StepKVBackup;

/* E31 diagnostic profiler. Kept separate from generation phase profiling so
 * detailed per-layer printf calls cannot contaminate latency benchmarks. */
static bool lfm3_forward_profile_enabled(void) {
    const char* flag = getenv("RUDY_LFM3_PROFILE_LAYERS");
    return flag && strcmp(flag, "1") == 0;
}

static double lfm3_forward_perf_clock(void) {
#ifdef _WIN32
    LARGE_INTEGER count, freq;
    if (!QueryPerformanceCounter(&count) || !QueryPerformanceFrequency(&freq) ||
        freq.QuadPart <= 0) return 0.0;
    return (double)count.QuadPart / (double)freq.QuadPart;
#elif defined(CLOCK_MONOTONIC)
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t) != 0) return 0.0;
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
#else
    struct timespec t;
    if (timespec_get(&t, TIME_UTC) != TIME_UTC) return 0.0;
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
#endif
}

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

bool rudy_lfm3_forward_session_init_paged_fp16(
    RudyLFM3ForwardSession* session,const RudyLFM3ModelDescriptor* model,
    uint32_t global_capacity,size_t max_cache_bytes) {
    if(!session || session->magic==RUDY_LFM3_FORWARD_SESSION_MAGIC ||
       !valid_model(model) || !global_capacity ||
       global_capacity>RUDY_LFM3_CONTEXT_LENGTH ||
       max_cache_bytes<sizeof(RudyLFM3ShortConvState)) return false;
    memset(session,0,sizeof(*session));
    /* Eleven fixed shares guarantee total charged bytes never exceed
     * the admission budget; no other layer can borrow an unused share. */
    const size_t per_layer=
        (max_cache_bytes-sizeof(RudyLFM3ShortConvState))/11u;
    session->model=model;
    session->global_capacity=global_capacity;
    session->conv_state=(RudyLFM3ShortConvState*)calloc(
        1,sizeof(RudyLFM3ShortConvState));
    if(!session->conv_state) goto failed;
    rudy_lfm3_shortconv_state_init(session->conv_state);
    for(uint32_t i=0;i<RUDY_LFM3_LAYER_COUNT;++i) {
        if(!rudy_lfm3_is_attn_layer(i)) continue;
        const bool swa=rudy_lfm3_is_swa_layer(i);
        const uint32_t cap=swa?RUDY_LFM3_SLIDING_WINDOW:global_capacity;
        RudyLFM3AttentionConfig cfg={
            RUDY_LFM3_HEAD_COUNT,RUDY_LFM3_HEAD_COUNT_KV,RUDY_LFM3_HEAD_DIM,
            cap,swa?RUDY_LFM3_SLIDING_WINDOW:0u,
            swa?RUDY_LFM3_ATTENTION_SWA:RUDY_LFM3_ATTENTION_GLOBAL,
            swa?RUDY_LFM3_ROPE_FREQ_BASE_SWA:RUDY_LFM3_ROPE_FREQ_BASE
        };
        if(!rudy_lfm3_attention_state_init_paged_fp16(
            &session->attention_states[i],&cfg,per_layer)) goto failed;
    }
    session->magic=RUDY_LFM3_FORWARD_SESSION_MAGIC;
    return true;
failed:
    rudy_lfm3_forward_session_free(session);
    return false;
}
size_t rudy_lfm3_forward_paged_fp16_charged_bytes(
    const RudyLFM3ForwardSession* session) {
    if(!session || session->magic!=RUDY_LFM3_FORWARD_SESSION_MAGIC ||
       !session->conv_state) return 0u;
    size_t total=sizeof(RudyLFM3ShortConvState);
    for(uint32_t i=0;i<RUDY_LFM3_LAYER_COUNT;++i) {
        if(!rudy_lfm3_is_attn_layer(i)) continue;
        const RudyLFM3AttentionState* a=&session->attention_states[i];
        if(!a->paged_fp16) return 0u;
        const size_t n=rudy_lfm3_paged_fp16_kv_allocated_bytes(a->paged_fp16);
        if(n>SIZE_MAX-total) return 0u;
        total+=n;
    }
    return total;
}

bool rudy_lfm3_forward_session_set_streaming(
    RudyLFM3ForwardSession* session,bool enable) {
    if(!session || session->magic!=RUDY_LFM3_FORWARD_SESSION_MAGIC ||
       session->next_token!=0u) return false;
    /* Transactional policy preflight: reject mixed/partially-used sessions
     * before changing any layer's policy. */
    for(uint32_t i=0;i<RUDY_LFM3_LAYER_COUNT;++i) {
        if(!rudy_lfm3_is_attn_layer(i)) continue;
        const RudyLFM3AttentionState* a=&session->attention_states[i];
        if(a->magic!=RUDY_LFM3_ATTN_MAGIC ||
           a->cached_tokens || a->next_position) return false;
    }
    for(uint32_t i=0;i<RUDY_LFM3_LAYER_COUNT;++i)
        if(rudy_lfm3_is_attn_layer(i))
            if(!rudy_lfm3_attention_set_streaming(
                &session->attention_states[i],enable)) return false;
    return true;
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
    if(session->conv_state && conv_backup)
        memcpy(session->conv_state,conv_backup,sizeof(*conv_backup));
    for(uint32_t i=0;i<RUDY_LFM3_LAYER_COUNT;++i) {
        if(!kv_backup[i].active) continue;
        (void)rudy_lfm3_attention_rollback(
            &session->attention_states[i],&kv_backup[i].state);
    }
}
static bool save_kv_state(const RudyLFM3ForwardSession* session,
                          RudyLFM3StepKVBackup* kv) {
    memset(kv,0,RUDY_LFM3_LAYER_COUNT*sizeof(*kv));
    for(uint32_t i=0;i<RUDY_LFM3_LAYER_COUNT;++i) {
        if(!rudy_lfm3_is_attn_layer(i)) continue;
        RudyLFM3StepKVBackup* dst=&kv[i];
        if(session->attention_states[i].next_position!=session->next_token ||
           !rudy_lfm3_attention_checkpoint(
               &session->attention_states[i],&dst->state)) return false;
        dst->active=true;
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
    const bool profile = lfm3_forward_profile_enabled();
    const uint64_t profile_token_index = session->next_token;
    const double profile_token_start =
        profile ? lfm3_forward_perf_clock() : 0.0;
    double profile_snapshot_ms = 0.0;
    double profile_embedding_ms = 0.0;
    double profile_layers_ms = 0.0;
    double profile_final_norm_ms = 0.0;
    double profile_publish_ms = 0.0;
    double profile_stage_start =
        profile ? lfm3_forward_perf_clock() : 0.0;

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
    if (profile)
        profile_snapshot_ms =
            1000.0 * (lfm3_forward_perf_clock() - profile_stage_start);

    float current[RUDY_LFM3_EMBEDDING_DIM];
    float after_operator[RUDY_LFM3_EMBEDDING_DIM];
    float next[RUDY_LFM3_EMBEDDING_DIM];
    float norms[RUDY_LFM3_LAYER_COUNT];
    profile_stage_start = profile ? lfm3_forward_perf_clock() : 0.0;
    bool ok = rudy_native_lookup_embedding(
        &model->base, token_id, current, RUDY_LFM3_EMBEDDING_DIM);
    if (profile)
        profile_embedding_ms =
            1000.0 * (lfm3_forward_perf_clock() - profile_stage_start);

    for (uint32_t i = 0; ok && i < RUDY_LFM3_LAYER_COUNT; ++i) {
        const RudyLFM3LayerDescriptor* layer = &model->layers[i];
        const double layer_start =
            profile ? lfm3_forward_perf_clock() : 0.0;
        const double operator_start = layer_start;
        if (layer->type == RUDY_LFM3_LAYER_CONV)
            ok = rudy_lfm3_shortconv_block_step(
                &layer->conv, session->conv_state, i,
                model->layer_norm_rms_epsilon, current, after_operator);
        else
            ok = rudy_lfm3_attention_block_step(
                &layer->attn, &session->attention_states[i], i,
                model->layer_norm_rms_epsilon, current, after_operator);
        const double operator_ms = profile
            ? 1000.0 * (lfm3_forward_perf_clock() - operator_start) : 0.0;
        if (!ok) {
            if (profile) {
                printf("[LFM3_PROFILE_V2] section=layer token_index=%llu layer=%u kind=%s operator_ms=%.3f ffn_ms=0.000 post_ms=0.000 total_ms=%.3f ok=0\n",
                       (unsigned long long)profile_token_index, i,
                       rudy_lfm3_layer_type_name(layer->type),
                       operator_ms, operator_ms);
                fflush(stdout);
                profile_layers_ms += operator_ms;
            }
            break;
        }

        const double ffn_start =
            profile ? lfm3_forward_perf_clock() : 0.0;
        ok = rudy_lfm3_ffn_block_step(
            layer, model->layer_norm_rms_epsilon, after_operator, next);
        const double ffn_ms = profile
            ? 1000.0 * (lfm3_forward_perf_clock() - ffn_start) : 0.0;
        if (!ok) {
            if (profile) {
                const double total_ms =
                    1000.0 * (lfm3_forward_perf_clock() - layer_start);
                printf("[LFM3_PROFILE_V2] section=layer token_index=%llu layer=%u kind=%s operator_ms=%.3f ffn_ms=%.3f post_ms=0.000 total_ms=%.3f ok=0\n",
                       (unsigned long long)profile_token_index, i,
                       rudy_lfm3_layer_type_name(layer->type),
                       operator_ms, ffn_ms, total_ms);
                fflush(stdout);
                profile_layers_ms += total_ms;
            }
            break;
        }

        const double post_start =
            profile ? lfm3_forward_perf_clock() : 0.0;
        double sq = 0.0;
        for (uint32_t j = 0; j < RUDY_LFM3_EMBEDDING_DIM; ++j) {
            if (!isfinite(next[j])) { ok = false; break; }
            sq += (double)next[j] * (double)next[j];
        }
        if (!isfinite(sq)) ok = false;
        if (ok && per_layer_norms) norms[i] = (float)sqrt(sq);
        if (ok) memcpy(current, next, sizeof(current));
        if (profile) {
            const double now = lfm3_forward_perf_clock();
            const double post_ms = 1000.0 * (now - post_start);
            const double total_ms = 1000.0 * (now - layer_start);
            profile_layers_ms += total_ms;
            printf("[LFM3_PROFILE_V2] section=layer token_index=%llu layer=%u kind=%s operator_ms=%.3f ffn_ms=%.3f post_ms=%.3f total_ms=%.3f ok=%d\n",
                   (unsigned long long)profile_token_index, i,
                   rudy_lfm3_layer_type_name(layer->type),
                   operator_ms, ffn_ms, post_ms, total_ms, ok ? 1 : 0);
            fflush(stdout);
        }
        if (!ok) break;
    }

    float final_hidden[RUDY_LFM3_EMBEDDING_DIM];
    if (ok && publish_outputs) {
        profile_stage_start = profile ? lfm3_forward_perf_clock() : 0.0;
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
        if (profile)
            profile_final_norm_ms =
                1000.0 * (lfm3_forward_perf_clock() - profile_stage_start);
    }
    if (ok && publish_outputs) {
        for (uint32_t j = 0; j < RUDY_LFM3_EMBEDDING_DIM; ++j)
            if (!isfinite(final_hidden[j])) { ok = false; break; }
    }

    profile_stage_start = profile ? lfm3_forward_perf_clock() : 0.0;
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
    if (profile)
        profile_publish_ms =
            1000.0 * (lfm3_forward_perf_clock() - profile_stage_start);
    free(conv_backup);
    free(kv_backup);

    if (profile) {
        const double total_ms =
            1000.0 * (lfm3_forward_perf_clock() - profile_token_start);
        printf("[LFM3_PROFILE_V2] section=token token_index=%llu token_id=%llu publish_outputs=%d snapshot_ms=%.3f embedding_ms=%.3f layers_ms=%.3f final_norm_ms=%.3f commit_or_rollback_ms=%.3f total_ms=%.3f ok=%d\n",
               (unsigned long long)profile_token_index,
               (unsigned long long)token_id, publish_outputs ? 1 : 0,
               profile_snapshot_ms, profile_embedding_ms, profile_layers_ms,
               profile_final_norm_ms, profile_publish_ms, total_ms,
               ok ? 1 : 0);
        fflush(stdout);
    }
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
