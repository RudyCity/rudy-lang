#include "rudy/ai/native/generation.h"
#include "rudy/ai/native/tokenizer.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static void r8e23_generation_mark(const char* stage) {
    const char* enabled=getenv("RUDY_NATIVE_R8E23_TRACE");
    if(!enabled || strcmp(enabled,"1")!=0) return;
    fprintf(stderr,"[R8-E23] BitNet R5 stage=%s cpu_seconds=%.3f\n",
            stage,(double)clock()/CLOCKS_PER_SEC);
    fflush(stderr);
}

typedef struct {
    char text[128];
    size_t len;
    int call_count;
} StreamTestCollector;

static bool test_stream_cb(const char* piece, size_t piece_len, int32_t token_id, void* userdata) {
    StreamTestCollector* c = (StreamTestCollector*)userdata;
    (void)token_id;
    if (!c || !piece || piece_len == 0) return true;
    if (c->len + piece_len < sizeof(c->text)) {
        memcpy(c->text + c->len, piece, piece_len);
        c->len += piece_len;
        c->text[c->len] = '\0';
    }
    c->call_count++;
    return true;
}

typedef struct {
    int calls_before_abort;
    int calls_observed;
    char text[128];
    size_t len;
} AbortTestCollector;

static bool test_abort_cb(const char* piece, size_t piece_len, int32_t token_id, void* userdata) {
    AbortTestCollector* c = (AbortTestCollector*)userdata;
    (void)token_id;
    if (!c) return false;
    c->calls_observed++;
    if (piece && piece_len > 0 && c->len + piece_len < sizeof(c->text)) {
        memcpy(c->text + c->len, piece, piece_len);
        c->len += piece_len;
        c->text[c->len] = '\0';
    }
    if (c->calls_observed >= c->calls_before_abort) {
        return false; /* Simulate early consumer abort / stream disconnection */
    }
    return true;
}

/* R5: first-party native greedy decode, tested with real BitNet GGUF weights. */
void testBitNetNativeGeneration(void) {
    /* Independently bounded E25 R5 diagnostic partitions. Full behavior
     * remains unchanged when unset; every partition advertises that it is
     * not a substitute for complete suite #223 certification. */
    const char* r5_part = getenv("RUDY_BITNET_R5_PART");
    const bool r5_greedy = r5_part && strcmp(r5_part,"greedy")==0;
    const bool r5_text = r5_part && strcmp(r5_part,"text")==0;
    const bool r5_failures = r5_part && strcmp(r5_part,"failures")==0;
    if (r5_part && *r5_part && !r5_greedy && !r5_text && !r5_failures) {
        fprintf(stderr,"Invalid RUDY_BITNET_R5_PART\n");
        abort();
    }
    if (r5_part && *r5_part)
        fprintf(stderr,"[R8-E25] R5 diagnostic subset=%s (not full suite)\n",r5_part);
    const char* fail_part=getenv("RUDY_BITNET_R5_FAILURE_PART");
    const bool fail_tiny=fail_part && strcmp(fail_part,"tiny")==0;
    const bool fail_detok=fail_part && strcmp(fail_part,"detok")==0;
    const bool fail_abort=fail_part && strcmp(fail_part,"abort")==0;
    if (fail_part && *fail_part &&
        (!r5_failures || (!fail_tiny && !fail_detok && !fail_abort))) {
        fprintf(stderr,"Invalid RUDY_BITNET_R5_FAILURE_PART\n");
        abort();
    }
    int32_t chosen = -1;
    uint32_t nan_bits = 0x7fc00000u;
    uint32_t inf_bits = 0x7f800000u;
    float qnan = 0.0f, pos_inf = 0.0f;
    memcpy(&qnan, &nan_bits, sizeof(qnan));
    memcpy(&pos_inf, &inf_bits, sizeof(pos_inf));
    float scores[] = {2.0f, 3.0f, 3.0f, qnan, -pos_inf, pos_inf};
    assert(rudy_bitnet_greedy_sample(scores, 6, &chosen) && chosen == 1);
    float all_bad[] = {qnan, -pos_inf, pos_inf};
    assert(!rudy_bitnet_greedy_sample(all_bad, 3, &chosen));
    assert(!rudy_bitnet_greedy_sample(NULL, 0, &chosen));
    assert(!rudy_bitnet_greedy_sample(scores, 6, NULL));

    r8e23_generation_mark("start");
    const char* model_path = "models/ggml-model-i2_s.gguf";
    FILE* f = fopen(model_path, "rb");
    if (!f) {
        printf("  [SKIP] Real BitNet R5 GGUF fixture missing\n");
        return;
    }
    fclose(f);

    RudyBitNetModel model = {0};
    assert(rudy_bitnet_model_load(model_path, &model));
    RudyNativeTokenizer tok = {0};
    assert(rudy_native_tokenizer_load_gguf(model_path, &tok));

    const char* prompt = "User: Who wrote Hamlet?<|eot_id|>Assistant: ";
    int32_t ids[64] = {0};
    size_t n_prompt = 0;
    assert(rudy_native_tokenizer_encode(&tok, prompt, -1, ids, 64,
                                        &n_prompt, true, true));
    assert(n_prompt == 12);
    RudyBitNetKVCache kv = {0};
    assert(rudy_bitnet_kv_cache_init(&kv, n_prompt + 3));

    RudyBitNetScratchpad* scratch = calloc(1, sizeof(*scratch));
    float* logits = malloc(RUDY_BITNET_VOCAB_SIZE * sizeof(float));
    assert(scratch && logits);
    int32_t generated[8] = {0};
    RudyBitNetGenerateResult result = {0};
    RudyBitNetGenerateOptions opts = {5, -1, -1, RUDY_BITLINEAR_F32, NULL, NULL, NULL};
    StreamTestCollector collector = {0};
    char out_text[128] = {0};
    RudyBitNetGenerateResult text_res = {0};

    if (r5_text || r5_failures) {
        rudy_bitnet_kv_cache_free(&kv);
        if (r5_failures) {
            if (fail_detok) goto detokenizer_phase;
            if (fail_abort) goto callback_abort_phase;
            goto tiny_buffer_tests;
        }
        goto text_phase;
    }

    /* Fail-closed guards never alter the cache. */
    assert(!rudy_bitnet_generate_greedy(&model, ids, n_prompt, &kv, scratch,
                                        logits, RUDY_BITNET_VOCAB_SIZE - 1,
                                        generated, 8, &opts, &result));
    assert(!rudy_bitnet_generate_greedy(&model, ids, n_prompt, &kv, scratch,
                                        logits, RUDY_BITNET_VOCAB_SIZE,
                                        generated, 2, &opts, &result));
    assert(kv.current_len == 0);
    int32_t invalid_ids[64] = {0};
    memcpy(invalid_ids, ids, n_prompt * sizeof(int32_t));
    invalid_ids[n_prompt - 1] = RUDY_BITNET_VOCAB_SIZE;
    assert(!rudy_bitnet_generate_greedy(&model, invalid_ids, n_prompt, &kv,
                                        scratch, logits, RUDY_BITNET_VOCAB_SIZE,
                                        generated, 8, &opts, &result));
    assert(kv.current_len == 0);

    /* Real reference: token 1 (quote), then 41041 ('Ham'), then 1169 ('let').
     * Capacity 12+3 guarantees context-finish with 5 requested tokens. */
    assert(rudy_bitnet_generate_greedy(&model, ids, n_prompt, &kv, scratch,
                                        logits, RUDY_BITNET_VOCAB_SIZE,
                                        generated, 3, &opts, &result));
    assert(result.finish_reason == RUDY_BITNET_FINISH_CONTEXT);
    assert(result.generated_count == 3);
    assert(result.cache_length == n_prompt + 3);
    assert(kv.current_len == n_prompt + 3);
    assert(generated[0] == 1 && generated[1] == 41041 && generated[2] == 1169);
    printf("  [PASS] R5 actual GGUF greedy 3-token parity (1, 41041, 1169)\n");

    /* Cache cannot be reused silently without an explicit reset. */
    assert(!rudy_bitnet_generate_greedy(&model, ids, n_prompt, &kv, scratch,
                                        logits, RUDY_BITNET_VOCAB_SIZE,
                                        generated, 3, &opts, &result));
    assert(kv.current_len == n_prompt + 3);
    assert(rudy_bitnet_kv_cache_reset(&kv));

    /* Known first greedy token is 1; treat it as configured EOS. */
    opts.max_new_tokens = 2;
    opts.eos_token_id = 1;
    assert(rudy_bitnet_generate_greedy(&model, ids, n_prompt, &kv, scratch,
                                        logits, RUDY_BITNET_VOCAB_SIZE,
                                        generated, 2, &opts, &result));
    assert(result.finish_reason == RUDY_BITNET_FINISH_EOS);
    assert(result.generated_count == 1 && generated[0] == 1);
    assert(result.cache_length == n_prompt + 1);
    assert(kv.current_len == n_prompt + 1);
    printf("  [PASS] R5 explicit EOS and reset/reuse\n");

    /* Multi-turn continuation: append a real token after the prior session
     * without clearing historical KV; only one slot remains in this cache. */
    opts.eos_token_id = -1;
    opts.max_new_tokens = 1;
    int32_t follow_up[] = {1};
    assert(rudy_bitnet_generate_greedy_append(&model, follow_up, 1, &kv,
                 scratch, logits, RUDY_BITNET_VOCAB_SIZE,
                 generated, 1, &opts, &result));
    assert(result.generated_count == 1);
    assert(result.finish_reason == RUDY_BITNET_FINISH_MAX_TOKENS);
    assert(result.cache_length == n_prompt + 3);
    assert(kv.current_len == n_prompt + 3);
    printf("  [PASS] R5 append-to-existing-KV multi-turn continuation\n");

    rudy_bitnet_kv_cache_free(&kv);

    /* Test streaming callback UTF-8 emission with rudy_bitnet_generate_greedy */
    assert(rudy_bitnet_kv_cache_init(&kv, n_prompt + 3));
    opts.max_new_tokens = 3;
    opts.eos_token_id = -1;
    opts.tokenizer = &tok;
    opts.on_token = test_stream_cb;
    opts.userdata = &collector;
    assert(rudy_bitnet_generate_greedy(&model, ids, n_prompt, &kv, scratch,
                                       logits, RUDY_BITNET_VOCAB_SIZE,
                                       generated, 3, &opts, &result));
    assert(result.generated_count == 3);
    assert(collector.call_count >= 1);
    assert(strstr(collector.text, "Ham") != NULL);
    printf("  [PASS] R5 streaming detokenizer callback emitted: '%s'\n", collector.text);
    rudy_bitnet_kv_cache_free(&kv);
    if (r5_greedy) {
        rudy_native_tokenizer_free(&tok);
        rudy_bitnet_model_free(&model);
        free(logits);
        free(scratch);
        fprintf(stderr,"[R8-E25] PASS R5 subset=greedy real GGUF streaming + KV\n");
        return;
    }

text_phase:
    r8e23_generation_mark("high-level-text-start");
    /* Test high-level bounded text generation rudy_bitnet_generate_text */
    assert(rudy_bitnet_generate_text(&model, &tok, prompt, 3, out_text, sizeof(out_text), NULL, NULL, &text_res));
    assert(text_res.generated_count == 3);
    assert(strstr(out_text, "Ham") != NULL);
    printf("  [PASS] R5 bounded text generation output: '%s'\n", out_text);

    /* Memory admission quota rejection test */
    uint64_t orig_quota = rudy_bitnet_get_process_kv_quota_bytes();
    assert(rudy_bitnet_set_process_kv_quota_bytes(100)); // Impossibly small quota
    char fail_text[64] = {0};
    RudyBitNetGenerateResult fail_res = {0};
    assert(!rudy_bitnet_generate_text(&model, &tok, prompt, 3, fail_text, sizeof(fail_text), NULL, NULL, &fail_res));
    assert(fail_res.generated_count == 0);
    assert(rudy_bitnet_set_process_kv_quota_bytes(orig_quota));
    printf("  [PASS] R5 process KV memory admission & quota enforcement\n");

    /* Defensive fail-closed checks on rudy_bitnet_generate_text */
    assert(!rudy_bitnet_generate_text(NULL, &tok, prompt, 3, out_text, sizeof(out_text), NULL, NULL, &text_res));
    assert(!rudy_bitnet_generate_text(&model, NULL, prompt, 3, out_text, sizeof(out_text), NULL, NULL, &text_res));
    assert(!rudy_bitnet_generate_text(&model, &tok, NULL, 3, out_text, sizeof(out_text), NULL, NULL, &text_res));
    assert(!rudy_bitnet_generate_text(&model, &tok, prompt, 0, out_text, sizeof(out_text), NULL, NULL, &text_res));
    assert(!rudy_bitnet_generate_text(&model, &tok, prompt, 3, NULL, sizeof(out_text), NULL, NULL, &text_res));
    assert(!rudy_bitnet_generate_text(&model, &tok, prompt, 3, out_text, 0, NULL, NULL, &text_res));
    assert(!rudy_bitnet_generate_text(&model, &tok, prompt, 3, out_text, sizeof(out_text), NULL, NULL, NULL));
    printf("  [PASS] R5 defensive fail-closed validation on invalid arguments\n");

    /* P0-G1: max_new_tokens overflow, boundary, and unchecked allocation fail-closed */
    assert(!rudy_bitnet_generate_text(&model, &tok, prompt, SIZE_MAX, out_text, sizeof(out_text), NULL, NULL, &text_res));
    assert(text_res.generated_count == 0 && out_text[0] == '\0');
    assert(!rudy_bitnet_generate_text(&model, &tok, prompt, (SIZE_MAX / sizeof(int32_t)) + 1, out_text, sizeof(out_text), NULL, NULL, &text_res));
    assert(text_res.generated_count == 0 && out_text[0] == '\0');
    assert(!rudy_bitnet_generate_text(&model, &tok, prompt, RUDY_BITNET_CONTEXT_LENGTH + 1, out_text, sizeof(out_text), NULL, NULL, &text_res));
    assert(text_res.generated_count == 0 && out_text[0] == '\0');

    opts.max_new_tokens = SIZE_MAX;
    opts.tokenizer = NULL;
    opts.on_token = NULL;
    assert(!rudy_bitnet_generate_greedy(&model, ids, n_prompt, &kv, scratch, logits, RUDY_BITNET_VOCAB_SIZE, generated, 8, &opts, &result));
    opts.max_new_tokens = RUDY_BITNET_CONTEXT_LENGTH + 1;
    assert(!rudy_bitnet_generate_greedy(&model, ids, n_prompt, &kv, scratch, logits, RUDY_BITNET_VOCAB_SIZE, generated, 8, &opts, &result));
    opts.max_new_tokens = 0;
    assert(!rudy_bitnet_generate_greedy(&model, ids, n_prompt, &kv, scratch, logits, RUDY_BITNET_VOCAB_SIZE, generated, 8, &opts, &result));
    opts.max_new_tokens = 3;
    assert(!rudy_bitnet_generate_greedy(&model, ids, n_prompt, &kv, scratch, logits, RUDY_BITNET_VOCAB_SIZE, generated, 0, &opts, &result));
    printf("  [PASS] R5 P0-G1 max_new_tokens bounds, integer overflow & allocation fail-closed\n");
    if (r5_text) {
        rudy_native_tokenizer_free(&tok);
        rudy_bitnet_model_free(&model);
        free(logits);
        free(scratch);
        fprintf(stderr,"[R8-E25] PASS R5 subset=text+quota+input-bounds\n");
        return;
    }

tiny_buffer_tests:
    r8e23_generation_mark("tiny-buffer-tests-start");
    /* P1-G2: Silent output truncation prevention with boundary-exact & tiny capacities */
    char tiny1[1] = {0};
    memset(&text_res, 0xAA, sizeof(text_res));
    assert(!rudy_bitnet_generate_text(&model, &tok, prompt, 3, tiny1, sizeof(tiny1), NULL, NULL, &text_res));
    assert(text_res.generated_count == 0 && text_res.finish_reason == RUDY_BITNET_FINISH_NONE && tiny1[0] == '\0');

    char tiny2[2] = {0};
    memset(&text_res, 0xAA, sizeof(text_res));
    assert(!rudy_bitnet_generate_text(&model, &tok, prompt, 3, tiny2, sizeof(tiny2), NULL, NULL, &text_res));
    assert(text_res.generated_count == 0 && text_res.finish_reason == RUDY_BITNET_FINISH_NONE && tiny2[0] == '\0');

    /* Exactly 7 bytes: '"Hamlet' (3 tokens = 1 + 3 + 3 = 7 bytes).
     * Capacity 7 cannot fit the trailing null terminator, so it MUST fail-closed! */
    char exact7[7] = {0};
    memset(&text_res, 0xAA, sizeof(text_res));
    assert(!rudy_bitnet_generate_text(&model, &tok, prompt, 3, exact7, sizeof(exact7), NULL, NULL, &text_res));
    assert(text_res.generated_count == 0 && text_res.finish_reason == RUDY_BITNET_FINISH_NONE && exact7[0] == '\0');

    /* Capacity 8 fits 7 bytes + '\0' perfectly */
    char exact8[8] = {0};
    memset(&text_res, 0xAA, sizeof(text_res));
    assert(rudy_bitnet_generate_text(&model, &tok, prompt, 3, exact8, sizeof(exact8), NULL, NULL, &text_res));
    assert(text_res.generated_count == 3 && strcmp(exact8, "\"Hamlet") == 0);
    printf("  [PASS] R5 P1-G2 truncation defense: tiny buffer fail-closed & exact-boundary validation\n");
    if (fail_tiny) {
        rudy_native_tokenizer_free(&tok);
        rudy_bitnet_model_free(&model);
        free(logits);
        free(scratch);
        fprintf(stderr,"[R8-E25] PASS R5 failure subset=tiny buffer\n");
        return;
    }

detokenizer_phase:
    r8e23_generation_mark("detokenizer-failure-start");
    /* P1-G3: Streaming detokenizer failure detection */
    /* Temporarily invalidate token 1 string representation */
    char* saved_tok1 = tok.id_to_token[1];
    tok.id_to_token[1] = NULL;
    char detok_fail_text[64] = {0};
    memset(&text_res, 0xAA, sizeof(text_res));
    assert(!rudy_bitnet_generate_text(&model, &tok, prompt, 3, detok_fail_text, sizeof(detok_fail_text), NULL, NULL, &text_res));
    assert(text_res.generated_count == 0 && text_res.finish_reason == RUDY_BITNET_FINISH_NONE && detok_fail_text[0] == '\0');

    assert(rudy_bitnet_kv_cache_init(&kv, n_prompt + 3));
    opts.max_new_tokens = 3;
    opts.eos_token_id = -1;
    opts.tokenizer = &tok;
    opts.on_token = test_stream_cb;
    opts.userdata = &collector;
    memset(&result, 0xAA, sizeof(result));
    assert(!rudy_bitnet_generate_greedy(&model, ids, n_prompt, &kv, scratch, logits, RUDY_BITNET_VOCAB_SIZE, generated, 3, &opts, &result));
    assert(result.generated_count == 0 && result.finish_reason == RUDY_BITNET_FINISH_NONE);
    assert(kv.current_len == 0);
    rudy_bitnet_kv_cache_free(&kv);
    tok.id_to_token[1] = saved_tok1; /* Restore */
    printf("  [PASS] R5 P1-G3 detokenizer feed failure detection & transactional rollback\n");
    if (fail_detok) {
        rudy_native_tokenizer_free(&tok);
        rudy_bitnet_model_free(&model);
        free(logits);
        free(scratch);
        fprintf(stderr,"[R8-E25] PASS R5 failure subset=detok rollback\n");
        return;
    }

callback_abort_phase:
    r8e23_generation_mark("callback-abort-start");
    /* P1-G4: Transactional callback semantics & abort propagation */
    AbortTestCollector abort_col = {1, 0, {0}, 0}; /* Abort immediately after 1st token */
    assert(rudy_bitnet_kv_cache_init(&kv, n_prompt + 3));
    opts.max_new_tokens = 3;
    opts.eos_token_id = -1;
    opts.tokenizer = &tok;
    opts.on_token = test_abort_cb;
    opts.userdata = &abort_col;
    memset(&result, 0xAA, sizeof(result));
    assert(!rudy_bitnet_generate_greedy(&model, ids, n_prompt, &kv, scratch, logits, RUDY_BITNET_VOCAB_SIZE, generated, 3, &opts, &result));
    assert(abort_col.calls_observed == 1);
    assert(result.generated_count == 0 && result.finish_reason == RUDY_BITNET_FINISH_NONE);
    assert(kv.current_len == 0); /* Cache rolled back to 0 on abort */
    rudy_bitnet_kv_cache_free(&kv);

    /* Abort in rudy_bitnet_generate_text */
    abort_col.calls_before_abort = 1;
    abort_col.calls_observed = 0;
    abort_col.text[0] = '\0';
    char abort_text[64] = {0};
    memset(&text_res, 0xAA, sizeof(text_res));
    assert(!rudy_bitnet_generate_text(&model, &tok, prompt, 3, abort_text, sizeof(abort_text), test_abort_cb, &abort_col, &text_res));
    assert(abort_col.calls_observed == 1);
    assert(text_res.generated_count == 0 && text_res.finish_reason == RUDY_BITNET_FINISH_NONE);
    assert(abort_text[0] == '\0'); /* Output text cleared on aborted generation */

    /* Append rollback on abort: previous committed session prefix preserved */
    assert(rudy_bitnet_kv_cache_init(&kv, n_prompt + 3));
    opts.max_new_tokens = 1;
    opts.tokenizer = NULL;
    opts.on_token = NULL;
    assert(rudy_bitnet_generate_greedy(&model, ids, n_prompt, &kv, scratch, logits, RUDY_BITNET_VOCAB_SIZE, generated, 1, &opts, &result));
    assert(kv.current_len == n_prompt + 1);
    uint64_t preserved_len = kv.current_len;

    /* Now attempt append with aborting callback */
    abort_col.calls_before_abort = 1;
    abort_col.calls_observed = 0;
    opts.max_new_tokens = 2;
    opts.tokenizer = &tok;
    opts.on_token = test_abort_cb;
    opts.userdata = &abort_col;
    int32_t append_prompt[] = {41041};
    assert(!rudy_bitnet_generate_greedy_append(&model, append_prompt, 1, &kv, scratch, logits, RUDY_BITNET_VOCAB_SIZE, generated, 2, &opts, &result));
    assert(kv.current_len == preserved_len); /* Exactly preserved to pre-call prefix */
    assert(result.generated_count == 0);
    rudy_bitnet_kv_cache_free(&kv);
    printf("  [PASS] R5 P1-G4 transactional callback abort & multi-turn append rollback\n");


    r8e23_generation_mark("overflow-failure-start");
    /* P0-G6: advertised capacity may exceed actual bounded token allocation.
     * Failure rollback must clear at most the validated token count. */
    assert(rudy_bitnet_kv_cache_init(&kv, n_prompt + 3));
    opts.max_new_tokens = 3;
    opts.eos_token_id = -1;
    opts.eot_token_id = -1;
    opts.tokenizer = &tok;
    opts.on_token = test_abort_cb;
    opts.userdata = &abort_col;
    abort_col.calls_before_abort = 1;
    abort_col.calls_observed = 0;
    generated[3] = 0x12345678;
    assert(!rudy_bitnet_generate_greedy(&model, ids, n_prompt, &kv, scratch,
                logits, RUDY_BITNET_VOCAB_SIZE,
                generated, SIZE_MAX, &opts, &result));
    assert(result.generated_count == 0 && kv.current_len == 0);
    assert(generated[3] == 0x12345678);
    rudy_bitnet_kv_cache_free(&kv);
    assert(rudy_bitnet_get_process_kv_active_cache_count() == 0);
    rudy_native_tokenizer_free(&tok);
    rudy_bitnet_model_free(&model);
    free(logits);
    free(scratch);
    r8e23_generation_mark("complete");
    if (r5_failures)
        fprintf(stderr,"[R8-E25] PASS R5 subset=failures/rollback/overflow%s\n",
                fail_abort ? " (abort partition)" : "");
}
