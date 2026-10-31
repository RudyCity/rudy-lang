#include "rudy/ai/native/generation.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

bool rudy_bitnet_greedy_sample(const float* logits, size_t count, int32_t* out_token) {
    if (!logits || !out_token || count == 0 || count > INT32_MAX) return false;
    bool found = false;
    float best = 0.0f;
    int32_t best_id = 0;
    for (size_t i = 0; i < count; ++i) {
        float value = logits[i];
        if (!isfinite(value)) continue;
        if (!found || value > best) {
            best = value;
            best_id = (int32_t)i;
            found = true;
        }
    }
    if (!found) return false;
    *out_token = best_id;
    return true;
}

static bool generate_impl(
    const RudyBitNetModel* model,
    const int32_t* prompt_tokens, size_t prompt_count,
    RudyBitNetKVCache* kv, RudyBitNetScratchpad* scratch,
    float* logits, size_t logits_capacity,
    int32_t* output_tokens, size_t output_capacity,
    const RudyBitNetGenerateOptions* options,
    RudyBitNetGenerateResult* result,
    bool append)
{
    if (result) {
        result->generated_count = 0;
        result->cache_length = 0;
        result->finish_reason = RUDY_BITNET_FINISH_NONE;
    }
    if (!result || !model || !prompt_tokens || !kv || !scratch ||
        !logits || !output_tokens || !options ||
        prompt_count == 0 || prompt_count >= RUDY_BITNET_CONTEXT_LENGTH ||
        options->max_new_tokens == 0 || options->max_new_tokens > RUDY_BITNET_CONTEXT_LENGTH ||
        output_capacity == 0 ||
        logits_capacity < RUDY_BITNET_VOCAB_SIZE ||
        (options->mode != RUDY_BITLINEAR_F32 && options->mode != RUDY_BITLINEAR_I8_S) ||
        options->eos_token_id < -1 || options->eot_token_id < -1 ||
        options->eos_token_id >= RUDY_BITNET_VOCAB_SIZE ||
        options->eot_token_id >= RUDY_BITNET_VOCAB_SIZE)
        return false;

    for (size_t i = 0; i < prompt_count; ++i)
        if (prompt_tokens[i] < 0 || prompt_tokens[i] >= RUDY_BITNET_VOCAB_SIZE)
            return false;

    if (!rudy_bitnet_model_borrow(model)) return false;
    if (!rudy_bitnet_kv_cache_acquire(kv)) {
        rudy_bitnet_model_unborrow(model);
        return false;
    }

    bool ok = false;
    size_t limit = 0;
    uint64_t start_len = kv->current_len;

    if (!model->is_fully_bound || !kv->is_allocated || !kv->k_data || !kv->v_data ||
        kv->max_seq_len == 0 || kv->max_seq_len > RUDY_BITNET_CONTEXT_LENGTH ||
        (!append && kv->current_len != 0) ||
        (append && kv->current_len == 0) ||
        kv->current_len >= kv->max_seq_len ||
        prompt_count >= kv->max_seq_len - kv->current_len)
        goto cleanup;

    size_t remaining = (size_t)(kv->max_seq_len - kv->current_len - prompt_count);
    limit = options->max_new_tokens < remaining ? options->max_new_tokens : remaining;
    if (output_capacity < limit) goto cleanup;

    if (!append) {
        if (!rudy_bitnet_forward_prefill(model, prompt_tokens, (uint64_t)prompt_count,
                                         kv, scratch, logits, options->mode)) {
            goto rollback;
        }
    } else {
        for (size_t t = 0; t < prompt_count; ++t) {
            float* step_logits = (t + 1 == prompt_count) ? logits : NULL;
            if (!rudy_bitnet_forward_token(model, (uint64_t)prompt_tokens[t],
                                          kv->current_len, kv, scratch,
                                          step_logits, options->mode)) {
                goto rollback;
            }
        }
    }

    RudyNativeStreamingDetokenizer sdet;
    bool do_stream = (options->tokenizer != NULL && options->on_token != NULL);
    if (do_stream) {
        rudy_native_streaming_detokenizer_init(&sdet, options->tokenizer, true);
    }

    for (size_t i = 0; i < limit; ++i) {
        int32_t next = -1;
        if (!rudy_bitnet_greedy_sample(logits, RUDY_BITNET_VOCAB_SIZE, &next))
            goto rollback;

        bool eos = (options->eos_token_id >= 0 && next == options->eos_token_id);
        bool eot = (options->eot_token_id >= 0 && next == options->eot_token_id);
        /* The last/terminal token still commits to KV, but does not require
         * another expensive 128k-vocabulary projection. */
        float* next_logits = (i + 1 < limit && !eos && !eot) ? logits : NULL;
        if (!rudy_bitnet_forward_token(model, (uint64_t)next, kv->current_len,
                                      kv, scratch, next_logits, options->mode))
            goto rollback;

        output_tokens[i] = next;
        result->generated_count = i + 1;
        result->cache_length = kv->current_len;

        if (do_stream) {
            char piece[256];
            size_t emitted = 0;
            if (!rudy_native_streaming_detokenizer_feed(&sdet, next, piece, sizeof(piece), &emitted)) {
                goto rollback;
            }
            if (emitted > 0) {
                if (!options->on_token(piece, emitted, next, options->userdata)) {
                    goto rollback;
                }
            }
        }

        if (eos || eot) {
            result->finish_reason = eos ? RUDY_BITNET_FINISH_EOS : RUDY_BITNET_FINISH_EOT;
            ok = true;
            goto stream_flush;
        }
    }

    result->finish_reason = (options->max_new_tokens > remaining) ?
                            RUDY_BITNET_FINISH_CONTEXT : RUDY_BITNET_FINISH_MAX_TOKENS;
    ok = true;

stream_flush:
    if (do_stream) {
        char piece[256];
        size_t emitted = 0;
        if (!rudy_native_streaming_detokenizer_flush(&sdet, piece, sizeof(piece), &emitted)) {
            goto rollback;
        }
        if (emitted > 0) {
            if (!options->on_token(piece, emitted, -1, options->userdata)) {
                goto rollback;
            }
        }
    }
    goto cleanup;

rollback:
    /* Preserve the previously committed prefix on failed continuation.
     * The same thread owns the outer cache guard; truncate is reentrant. */
    if (!rudy_bitnet_kv_cache_truncate(kv, start_len)) {
        /* Leave caller with failure; cache reuse is not guaranteed. */
    }
    if (output_tokens && limit > 0) {
        memset(output_tokens, 0, limit * sizeof(*output_tokens));
    }
    if (result) {
        result->generated_count = 0;
        result->cache_length = 0;
        result->finish_reason = RUDY_BITNET_FINISH_NONE;
    }
    ok = false;

cleanup:
    rudy_bitnet_kv_cache_release(kv);
    rudy_bitnet_model_unborrow(model);
    return ok;
}

bool rudy_bitnet_generate_greedy(
    const RudyBitNetModel* model,
    const int32_t* prompt_tokens, size_t prompt_count,
    RudyBitNetKVCache* kv, RudyBitNetScratchpad* scratch,
    float* logits, size_t logits_capacity,
    int32_t* output_tokens, size_t output_capacity,
    const RudyBitNetGenerateOptions* options,
    RudyBitNetGenerateResult* result)
{
    return generate_impl(model, prompt_tokens, prompt_count, kv, scratch,
                         logits, logits_capacity, output_tokens, output_capacity,
                         options, result, false);
}

bool rudy_bitnet_generate_greedy_append(
    const RudyBitNetModel* model,
    const int32_t* appended_tokens, size_t appended_count,
    RudyBitNetKVCache* kv, RudyBitNetScratchpad* scratch,
    float* logits, size_t logits_capacity,
    int32_t* output_tokens, size_t output_capacity,
    const RudyBitNetGenerateOptions* options,
    RudyBitNetGenerateResult* result)
{
    return generate_impl(model, appended_tokens, appended_count, kv, scratch,
                         logits, logits_capacity, output_tokens, output_capacity,
                         options, result, true);
}

typedef struct TextAccumContext {
    char* out_text;
    size_t out_capacity;
    size_t written;
    bool truncated;
    RudyBitNetTokenCallback user_cb;
    void* user_data;
} TextAccumContext;

static bool text_accum_callback(const char* piece, size_t piece_len, int32_t token_id, void* userdata) {
    TextAccumContext* ctx = (TextAccumContext*)userdata;
    if (!ctx) return false;
    if (piece && piece_len > 0) {
        if (!ctx->out_text || ctx->written >= ctx->out_capacity || piece_len >= ctx->out_capacity - ctx->written) {
            ctx->truncated = true;
            return false; /* Insufficient output buffer: fail-closed immediately */
        }
        memcpy(ctx->out_text + ctx->written, piece, piece_len);
        ctx->written += piece_len;
        ctx->out_text[ctx->written] = '\0';
    }
    if (ctx->user_cb) {
        if (!ctx->user_cb(piece, piece_len, token_id, ctx->user_data)) {
            return false; /* User callback requested abort */
        }
    }
    return true;
}

bool rudy_bitnet_generate_text(
    const RudyBitNetModel* model,
    const RudyNativeTokenizer* tokenizer,
    const char* prompt,
    size_t max_new_tokens,
    char* out_text,
    size_t out_text_capacity,
    RudyBitNetTokenCallback on_token,
    void* userdata,
    RudyBitNetGenerateResult* result)
{
    if (result) {
        result->generated_count = 0;
        result->cache_length = 0;
        result->finish_reason = RUDY_BITNET_FINISH_NONE;
    }
    if (out_text && out_text_capacity > 0) {
        out_text[0] = '\0';
    }
    if (!model || !tokenizer || !prompt || !out_text || out_text_capacity == 0 ||
        max_new_tokens == 0 || max_new_tokens > RUDY_BITNET_CONTEXT_LENGTH || !result) {
        return false;
    }

    /* 1. Bounded prompt encoding: validate and encode within context bound */
    int32_t prompt_tokens[RUDY_BITNET_CONTEXT_LENGTH];
    size_t prompt_count = 0;
    if (!rudy_native_tokenizer_encode(tokenizer, prompt, -1, prompt_tokens,
                                      RUDY_BITNET_CONTEXT_LENGTH, &prompt_count,
                                      true, true)) {
        return false;
    }
    if (prompt_count == 0 || prompt_count >= RUDY_BITNET_CONTEXT_LENGTH) {
        return false;
    }

    /* 2. Determine bounded context budget and effective token limit */
    size_t max_generatable = RUDY_BITNET_CONTEXT_LENGTH - prompt_count;
    size_t effective_tokens = (max_new_tokens < max_generatable) ? max_new_tokens : max_generatable;
    if (effective_tokens == 0) {
        return false;
    }

    size_t total_seq = prompt_count + effective_tokens;
    if (total_seq > RUDY_BITNET_CONTEXT_LENGTH) {
        total_seq = RUDY_BITNET_CONTEXT_LENGTH;
    }

    /* Checked byte computation for process KV quota */
    if (total_seq > UINT64_MAX / RUDY_BITNET_KV_BYTES_PER_TOKEN) {
        return false;
    }
    uint64_t needed_bytes = (uint64_t)total_seq * RUDY_BITNET_KV_BYTES_PER_TOKEN;
    uint64_t quota = rudy_bitnet_get_process_kv_quota_bytes();
    uint64_t allocated = rudy_bitnet_get_process_kv_allocated_bytes();
    if (quota > 0 && (needed_bytes > quota || allocated > quota - needed_bytes)) {
        return false; /* Memory admission failure: process KV quota exceeded */
    }

    /* 3. Allocate bounded KV cache */
    RudyBitNetKVCache kv = {0};
    if (!rudy_bitnet_kv_cache_init(&kv, total_seq)) {
        return false;
    }

    /* 4. Allocate temporary buffers with checked multiplication */
    if (effective_tokens > SIZE_MAX / sizeof(int32_t)) {
        rudy_bitnet_kv_cache_free(&kv);
        return false;
    }
    size_t output_alloc_bytes = effective_tokens * sizeof(int32_t);

    RudyBitNetScratchpad* scratch = (RudyBitNetScratchpad*)calloc(1, sizeof(*scratch));
    float* logits = (float*)malloc(RUDY_BITNET_VOCAB_SIZE * sizeof(float));
    int32_t* output_tokens = (int32_t*)malloc(output_alloc_bytes);
    if (!scratch || !logits || !output_tokens) {
        free(scratch);
        free(logits);
        free(output_tokens);
        rudy_bitnet_kv_cache_free(&kv);
        return false;
    }

    /* 5. Setup text accumulator context */
    TextAccumContext accum_ctx;
    accum_ctx.out_text = out_text;
    accum_ctx.out_capacity = out_text_capacity;
    accum_ctx.written = 0;
    accum_ctx.truncated = false;
    accum_ctx.user_cb = on_token;
    accum_ctx.user_data = userdata;

    RudyBitNetGenerateOptions opts;
    opts.max_new_tokens = max_new_tokens;
    opts.eos_token_id = tokenizer->eos_token_id;
    opts.eot_token_id = tokenizer->eot_token_id;
    opts.mode = RUDY_BITLINEAR_F32;
    opts.tokenizer = tokenizer;
    opts.on_token = text_accum_callback;
    opts.userdata = &accum_ctx;

    /* 6. Execute greedy generation */
    bool ok = rudy_bitnet_generate_greedy(model, prompt_tokens, prompt_count,
                                          &kv, scratch, logits, RUDY_BITNET_VOCAB_SIZE,
                                          output_tokens, effective_tokens,
                                          &opts, result);

    /* 7. Ensure fail-closed semantics on any truncation or error */
    if (!ok || accum_ctx.truncated) {
        out_text[0] = '\0';
        if (result) {
            result->generated_count = 0;
            result->cache_length = 0;
            result->finish_reason = RUDY_BITNET_FINISH_NONE;
        }
        ok = false;
    } else {
        out_text[accum_ctx.written] = '\0';
    }

    /* 8. Teardown buffers and KV cache */
    free(output_tokens);
    free(logits);
    free(scratch);
    rudy_bitnet_kv_cache_free(&kv);
    return ok;
}
