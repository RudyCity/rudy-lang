#include "rudy/ai/native/lfm3_generate.h"
#include "rudy/ai/native/lfm3_sampling.h"
#include <math.h>
#include <stddef.h>
#include <string.h>
#include <stdio.h>
#include <stdlib.h>

#include <time.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

/* Profiling-only monotonic timer, disabled in production unless requested. */
static double lfm3_perf_clock(void) {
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

static bool lfm3_perf_enabled(void) {
    const char* flag = getenv("RUDY_LFM3_PROFILE_PHASES");
    return flag && strcmp(flag, "1") == 0;
}

static bool rudy_lfm3_generate_core(RudyLFM3ForwardSession* session,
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
                                   void* event_user_data) {
    if (!session || session->magic != RUDY_LFM3_FORWARD_SESSION_MAGIC ||
        !session->model || !session->model->is_fully_validated ||
        session->next_token != 0 || !prompt_tokens ||
        prompt_count == 0 || !output_token_ids || !out_generated_count ||
        max_new_tokens == 0 ||
        max_new_tokens > RUDY_LFM3_GREEDY_GENERATION_MAX_TOKENS ||
        output_capacity < max_new_tokens ||
        prompt_count > session->global_capacity ||
        max_new_tokens > session->global_capacity - prompt_count ||
        max_new_tokens > RUDY_LFM3_CONTEXT_LENGTH - prompt_count)
        return false;

    uint64_t next_ids[RUDY_LFM3_GREEDY_GENERATION_MAX_TOKENS];
    float logits[RUDY_LFM3_GREEDY_GENERATION_MAX_TOKENS];
    float last_hidden[RUDY_LFM3_EMBEDDING_DIM];
    float normed[RUDY_LFM3_EMBEDDING_DIM];
    size_t produced = 0;
    size_t notified = 0;
    const RudyLFM3ModelDescriptor* model = session->model;
    const bool perf = lfm3_perf_enabled();
    double prefill_start = perf ? lfm3_perf_clock() : 0.0;
    double prefill_ms = 0.0, sample_ms = 0.0, decode_ms = 0.0;

    /* Preserve causal state for every token; only the last needs logits.
     * An explicit legacy switch allows controlled numerical/perf A/B runs. */
    const char* legacy = getenv("RUDY_LFM3_PREFILL_LEGACY");
    const bool light = !(legacy && strcmp(legacy, "1") == 0);
    if (should_cancel && should_cancel(cancel_user_data)) goto fail;
    for (size_t i = 0; i < prompt_count; ++i) {
        if (should_cancel && should_cancel(cancel_user_data)) goto fail;
        const bool full = !light || i + 1u == prompt_count;
        const bool ok = full
            ? rudy_lfm3_forward_token(session, prompt_tokens[i],
                                      last_hidden, normed, NULL)
            : rudy_lfm3_forward_token_prefill(session, prompt_tokens[i]);
        if (!ok) goto fail;
    }
    if (perf) prefill_ms = 1000.0 * (lfm3_perf_clock() - prefill_start);
    for (uint32_t t = 0; t < max_new_tokens; ++t) {
        if (should_cancel && should_cancel(cancel_user_data)) goto fail;
        uint64_t token_id = 0;
        float score = 0.0f;
        double start_phase = perf ? lfm3_perf_clock() : 0.0;
        if (!rudy_lfm3_greedy_top1(model, normed, &token_id, &score) ||
            !isfinite(score)) goto fail;
        if (perf) sample_ms += 1000.0 * (lfm3_perf_clock() - start_phase);
        next_ids[produced] = token_id;
        logits[produced] = score;
        produced++;
        start_phase = perf ? lfm3_perf_clock() : 0.0;
        if (!rudy_lfm3_forward_token(session, token_id,
                                    last_hidden, normed, NULL))
            goto fail;
        if (perf) decode_ms += 1000.0 * (lfm3_perf_clock() - start_phase);
        /* Provisional token is emitted only after the full native forward.
         * An error/cancellation after emission invalidates every TOKEN. */
        if (on_event) {
            notified++;
            if (!on_event(RUDY_LFM3_STREAM_TOKEN, token_id, score,
                          produced - 1u, event_user_data)) goto fail;
        }
        if (stop_on_eos && (int64_t)token_id == model->eos_token_id) break;
    }
    if (should_cancel && should_cancel(cancel_user_data)) goto fail;
    memcpy(output_token_ids, next_ids, produced * sizeof(uint64_t));
    if (output_logits)
        memcpy(output_logits, logits, produced * sizeof(float));
    *out_generated_count = produced;
    if (on_event)
        (void)on_event(RUDY_LFM3_STREAM_COMMIT, 0, 0.f,
                       produced, event_user_data);
    if (perf) {
        printf("[LFM3_PROFILE_V1] section=generation prompt_tokens=%zu generated_tokens=%zu prefill_ms=%.3f sample_ms=%.3f decode_ms=%.3f\n",
               prompt_count, produced, prefill_ms, sample_ms, decode_ms);
        fflush(stdout);
    }
    return true;

fail:
    /* Abandon the entire partially decoded sequence, not just the last step.
     * State is reusable from token 0 after an error or cancellation. */
    (void)rudy_lfm3_forward_session_reset(session);
    if (on_event && notified)
        (void)on_event(RUDY_LFM3_STREAM_ABORT, 0, 0.f,
                       notified, event_user_data);
    return false;
}

/* Adapter converts provisional raw IDs to complete UTF-8 byte chunks without
 * allocating per token or assuming token boundaries align with codepoints.
 * Retains the raw stream's transactional TOKEN/COMMIT/ABORT semantics. */
bool rudy_lfm3_text_stream_adapter_init(
    RudyLFM3TextStreamAdapter* adapter,
    const RudyNativeTokenizer* tokenizer, bool skip_special,
    RudyLFM3TextStreamCallback on_text, void* user_data) {
    if (!adapter || !tokenizer || !tokenizer->is_loaded || !on_text)
        return false;
    memset(adapter, 0, sizeof(*adapter));
    rudy_native_streaming_detokenizer_init(
        &adapter->decoder, tokenizer, skip_special);
    adapter->on_text = on_text;
    adapter->user_data = user_data;
    adapter->initialized = true;
    return true;
}

bool rudy_lfm3_text_stream_adapter_event(
    RudyLFM3StreamEvent event, uint64_t token_id, float logit,
    size_t token_index, void* user_data) {
    RudyLFM3TextStreamAdapter* a = (RudyLFM3TextStreamAdapter*)user_data;
    (void)logit;
    if (!a || !a->initialized || a->terminal)
        return false;

    if (event == RUDY_LFM3_STREAM_TOKEN) {
        char utf8[8192];
        size_t n = 0;
        if (token_index != a->next_token_index ||
            token_id > INT32_MAX ||
            !rudy_native_streaming_detokenizer_feed(
                &a->decoder, (int32_t)token_id, utf8, sizeof(utf8), &n))
            return false;
        a->next_token_index++;
        /* No callback on an incomplete UTF-8 codepoint. */
        return n == 0 || a->on_text(
            RUDY_LFM3_STREAM_TOKEN, utf8, n, token_index, a->user_data);
    }

    if (event == RUDY_LFM3_STREAM_ABORT) {
        a->terminal = true;
        (void)a->on_text(RUDY_LFM3_STREAM_ABORT, NULL, 0,
                         token_index, a->user_data);
        return true;
    }
    if (event == RUDY_LFM3_STREAM_COMMIT) {
        /* Existing detokenizer flush requires at most 3 replacement bytes.
         * Publication of raw IDs has already occurred, so terminal callbacks
         * are notifications (their return is deliberately ignored). */
        char tail[4];
        size_t n = 0;
        bool ok = token_index == a->next_token_index &&
                  rudy_native_streaming_detokenizer_flush(
                      &a->decoder, tail, sizeof(tail), &n);
        a->terminal = true;
        (void)a->on_text(RUDY_LFM3_STREAM_COMMIT,
                         ok && n ? tail : NULL, ok ? n : 0,
                         token_index, a->user_data);
        return ok;
    }
    return false;
}

/* Opt-in synchronous raw-token streaming; TOKEN output is provisional. */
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
                                    void* event_user_data) {
    return rudy_lfm3_generate_core(
        session,prompt_tokens,prompt_count,max_new_tokens,stop_on_eos,
        output_token_ids,output_logits,output_capacity,out_generated_count,
        should_cancel,cancel_user_data,on_event,event_user_data);
}

/* Backward-compatible cancel callback path without speculative emission. */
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
                                    void* cancel_user_data) {
    return rudy_lfm3_generate_core(
        session,prompt_tokens,prompt_count,max_new_tokens,stop_on_eos,
        output_token_ids,output_logits,output_capacity,out_generated_count,
        should_cancel,cancel_user_data,NULL,NULL);
}

/* Existing ABI preserves the exact non-cancellable semantics. */
bool rudy_lfm3_generate_greedy_ids(RudyLFM3ForwardSession* session,
                                    const uint64_t* prompt_tokens,
                                    size_t prompt_count,
                                    uint32_t max_new_tokens,
                                    bool stop_on_eos,
                                    uint64_t* output_token_ids,
                                    float* output_logits,
                                    size_t output_capacity,
                                    size_t* out_generated_count) {
    return rudy_lfm3_generate_greedy_ids_cancellable(
        session,prompt_tokens,prompt_count,max_new_tokens,stop_on_eos,
        output_token_ids,output_logits,output_capacity,out_generated_count,
        NULL,NULL);
}
