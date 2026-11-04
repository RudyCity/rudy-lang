#include "rudy/ai/native/lfm3_forward.h"
#include "rudy/ai/native/lfm3_sampling.h"
#include "rudy/ai/native/lfm3_chat.h"
#include "rudy/ai/native/model.h"
#include "test_suites.h"
#include "fixtures/lfm3_full24_token0_reference.inc"
#include "fixtures/lfm3_full24_two_token_reference.inc"
#include "fixtures/lfm3_full24_three_token_reference.inc"

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#include <io.h>
#define access _access
#else
#include <unistd.h>
#endif

static const char* real_lfm3_model_path(void) {
    const char* s = getenv("RUDY_LFM3_GGUF_PATH");
    if (!s || !s[0]) s = getenv("LFM3_GGUF_PATH");
    if (s && s[0]) return s;
#ifdef _WIN32
    return "G:\\project\\cika\\build\\lfm3_rudy\\LFM3-1.7B-Q4_K_M.gguf";
#else
    return "/mnt/g/project/cika/build/lfm3_rudy/LFM3-1.7B-Q4_K_M.gguf";
#endif
}

static void test_lfm3_real_24_layer_one_token(void) {
    printf("[RUN ] test_lfm3_real_24_layer_one_token (R8-D3 composer)\n");
    const char* file = real_lfm3_model_path();
    if (access(file, 0) != 0) {
        const char* required = getenv("LFM3_REAL_GGUF_REQUIRED");
        assert((!required || strcmp(required, "1") != 0) &&
                "Required LFM3 GGUF is missing");
        printf("[SKIP] Real GGUF unavailable\n");
        return;
    }
    RudyLFM3ModelDescriptor* model =
        (RudyLFM3ModelDescriptor*)calloc(1, sizeof(RudyLFM3ModelDescriptor));
    RudyLFM3ForwardSession* session =
        (RudyLFM3ForwardSession*)calloc(1, sizeof(RudyLFM3ForwardSession));
    assert(model && session);
    rudy_lfm3_descriptor_init(model);
    assert(rudy_lfm3_descriptor_load(file, model));
    assert(model->is_fully_validated);
    /* Budget denial must not leave live state or allocate an unbounded KV cache. */
    assert(!rudy_lfm3_forward_session_init(session, model, 2, 1024));
    assert(session->magic == 0 && session->conv_state == NULL);
    /* Full 256K metadata must not trigger a multi-GiB allocation when the
     * tenant admission budget is only 8MiB. Reject before cache allocation. */
    assert(!rudy_lfm3_forward_session_init(
        session,model,RUDY_LFM3_CONTEXT_LENGTH,8u*1024u*1024u));
    assert(session->magic == 0 && session->conv_state == NULL);
    assert(rudy_lfm3_forward_session_init(
        session, model, 2, 8u * 1024u * 1024u));
    assert(session->next_token == 0);
    float last[2048], normed[2048], layer_l2[24];
    for (size_t i = 0; i < 2048; ++i) {
        last[i] = 10.f;
        normed[i] = -10.f;
    }
    assert(!rudy_lfm3_forward_token(session, 0, NULL, normed, layer_l2));
    assert(!rudy_lfm3_forward_token(session, 128000, last, normed, layer_l2));
    assert(session->next_token == 0 && last[0] == 10.f && normed[0] == -10.f);

    const clock_t begin = clock();
    assert(rudy_lfm3_forward_token(session, 0, last, normed, layer_l2));
    double elapsed = (double)(clock() - begin) / CLOCKS_PER_SEC;
    assert(session->next_token == 1);
    assert(session->conv_state->layers[0].valid_count == 1);
    unsigned n_conv = 0, n_swa = 0, n_global = 0;
    for (uint32_t i = 0; i < 24; ++i) {
        assert(layer_l2[i] > 0.f && isfinite(layer_l2[i]));
        if (rudy_lfm3_is_conv_layer(i)) {
            int slot = rudy_lfm3_conv_layer_to_slot(i);
            assert(slot >= 0 && slot < 13);
            assert(session->conv_state->layers[slot].valid_count == 1);
            n_conv++;
        } else {
            assert(session->attention_states[i].next_position == 1);
            assert(session->attention_states[i].cached_tokens == 1);
            if (rudy_lfm3_is_swa_layer(i)) n_swa++;
            else n_global++;
        }
        printf("  L%02u %-11s output_l2=%.8g\n",
               i, rudy_lfm3_layer_type_name(model->layers[i].type),
               (double)layer_l2[i]);
    }
    assert(n_conv == 13 && n_swa == 5 && n_global == 6);
    /* End-to-end per-layer reference comes from a completely separate
     * GGUF+NumPy forward program, not this C implementation. */
    for (uint32_t i = 0; i < 24; ++i) {
        double expected = k_lfm3_full24_layer_l2[i];
        assert(fabs((double)layer_l2[i] - expected) <=
               2e-4 * (1.0 + fabs(expected)));
    }
    for (size_t i = 0; i < 8; ++i) {
        assert(fabs((double)last[i] - k_lfm3_full24_last_first8[i]) <=
               2e-4 * (1.0 + fabs((double)k_lfm3_full24_last_first8[i])));
        assert(fabs((double)normed[i] - k_lfm3_full24_final_first8[i]) <=
               2e-4 * (1.0 + fabs((double)k_lfm3_full24_final_first8[i])));
    }
    double l2 = 0.0, final_l2 = 0.0;
    for (size_t i = 0; i < 2048; ++i) {
        assert(isfinite(last[i]) && isfinite(normed[i]));
        l2 += (double)last[i] * last[i];
        final_l2 += (double)normed[i] * normed[i];
    }
    float logit0 = 0.f, logit_eos = 0.f;
    assert(rudy_native_compute_logit(&model->base, normed, 0, &logit0));
    assert(rudy_native_compute_logit(&model->base, normed, 124900, &logit_eos));
    assert(isfinite(logit0) && isfinite(logit_eos));
    assert(fabs(sqrt(l2) - k_lfm3_full24_last_l2) <=
           2e-4 * (1.0 + k_lfm3_full24_last_l2));
    assert(fabs(sqrt(final_l2) - k_lfm3_full24_final_l2) <=
           2e-4 * (1.0 + k_lfm3_full24_final_l2));
    assert(fabs((double)logit0 - k_lfm3_full24_logit0) <=
           2e-4 * (1.0 + fabs(k_lfm3_full24_logit0)));
    assert(fabs((double)logit_eos - k_lfm3_full24_eos) <=
           2e-4 * (1.0 + fabs(k_lfm3_full24_eos)));
    printf("[PASS] independent NumPy GGUF 24-layer, hidden, final norm, logits parity\n");
    printf("[PASS] 24 real layers: 13 conv, 5 SWA, 6 global, 24 FFN\n");
    printf("       last L2=%.9g final L2=%.9g, logit[0]=%.9g EOS=%.9g elapsed_cpu_s=%.4g\n",
           sqrt(l2), sqrt(final_l2), (double)logit0, (double)logit_eos,
           elapsed);
    assert(rudy_lfm3_forward_session_reset(session));
    assert(session->next_token == 0 && session->attention_states[2].cached_tokens == 0);
    assert(session->conv_state->layers[0].valid_count == 0);
    rudy_lfm3_forward_session_free(session);
    assert(session->model == NULL && session->conv_state == NULL);
    rudy_lfm3_descriptor_free(model);
    free(session);
    free(model);
}



/* A late-layer failure after 13 ShortConv and 11 GQA updates must roll back
 * the entire per-token state, not only the failing final FFN. */
static void test_second_token_late_layer_rollback(
    RudyLFM3ModelDescriptor* model,
    RudyLFM3ForwardSession* session,
    float* last, float* final, float* norms) {
    assert(model && session && session->next_token == 1);
    RudyLFM3ShortConvState* saved_conv=malloc(sizeof(*saved_conv));
    assert(saved_conv);
    memcpy(saved_conv,session->conv_state,sizeof(*saved_conv));
    typedef struct SavedKVSlot {
        float key[512];
        float value[512];
        uint64_t position;
        uint64_t next;
        size_t cached;
        bool active;
    } SavedKVSlot;
    SavedKVSlot* saved=calloc(24,sizeof(*saved));
    assert(saved);
    for (size_t layer=0;layer<24;++layer) {
        if (!rudy_lfm3_is_attn_layer((uint32_t)layer)) continue;
        const RudyLFM3AttentionState* state=&session->attention_states[layer];
        assert(state->next_position==1 && state->config.capacity>1);
        const size_t slot=1u%state->config.capacity;
        memcpy(saved[layer].key,state->key_cache+slot*512,2048);
        memcpy(saved[layer].value,state->value_cache+slot*512,2048);
        saved[layer].position=state->positions[slot];
        saved[layer].next=state->next_position;
        saved[layer].cached=state->cached_tokens;
        saved[layer].active=true;
    }
    const bool was_valid=model->layers[23].conv.ffn_down.is_valid;
    assert(was_valid);
    model->layers[23].conv.ffn_down.is_valid=false;
    for(size_t i=0;i<2048;++i) {
        last[i]=12345.0f;
        final[i]=-12345.0f;
    }
    for(size_t i=0;i<24;++i) norms[i]=777.0f;
    assert(!rudy_lfm3_forward_token(session,1,last,final,norms));
    model->layers[23].conv.ffn_down.is_valid=was_valid;
    assert(session->next_token==1);
    assert(memcmp(saved_conv,session->conv_state,sizeof(*saved_conv))==0);
    for(size_t layer=0;layer<24;++layer) {
        if (!saved[layer].active) continue;
        const RudyLFM3AttentionState* state=&session->attention_states[layer];
        const size_t slot=1u%state->config.capacity;
        assert(state->next_position==saved[layer].next);
        assert(state->cached_tokens==saved[layer].cached);
        assert(state->positions[slot]==saved[layer].position);
        assert(memcmp(state->key_cache+slot*512,saved[layer].key,2048)==0);
        assert(memcmp(state->value_cache+slot*512,saved[layer].value,2048)==0);
    }
    for(size_t i=0;i<2048;++i) {
        assert(last[i]==12345.0f && final[i]==-12345.0f);
    }
    for(size_t i=0;i<24;++i) assert(norms[i]==777.0f);
    free(saved);
    free(saved_conv);
    printf("[PASS] late layer23 FFN corruption: all 13 conv and 11 KV caches rollback atomically\n");
}

static void test_lfm3_two_token_independent_full_model_oracle(void) {
    printf("[RUN ] full 24-layer 2-token GGUF NumPy causal/cache oracle\n");
    const char* file=real_lfm3_model_path();
    if (access(file, 0) != 0) {
        const char* required=getenv("LFM3_REAL_GGUF_REQUIRED");
        assert((!required || strcmp(required,"1")!=0) && "Real GGUF required");
        printf("[SKIP] GGUF missing\n");
        return;
    }
    RudyLFM3ModelDescriptor* model=calloc(1,sizeof(*model));
    RudyLFM3ForwardSession* session=calloc(1,sizeof(*session));
    assert(model && session);
    rudy_lfm3_descriptor_init(model);
    assert(rudy_lfm3_descriptor_load(file,model));
    assert(rudy_lfm3_forward_session_init(session,model,4,8u*1024u*1024u));
    const double* expected_norms[2]={
        k_lfm3_two_tok_0_layer_l2,k_lfm3_two_tok_1_layer_l2
    };
    const float* expected_last_first[2]={
        k_lfm3_two_tok_0_last_first8,k_lfm3_two_tok_1_last_first8
    };
    const float* expected_final_first[2]={
        k_lfm3_two_tok_0_final_first8,k_lfm3_two_tok_1_final_first8
    };
    const double expected_final_l2[2]={
        k_lfm3_two_tok_0_final_l2,k_lfm3_two_tok_1_final_l2
    };
    const double expected_logit0[2]={
        k_lfm3_two_tok_0_logit_0,k_lfm3_two_tok_1_logit_0
    };
    const double expected_logit1[2]={
        k_lfm3_two_tok_0_logit_1,k_lfm3_two_tok_1_logit_1
    };
    const double expected_eos[2]={
        k_lfm3_two_tok_0_logit_124900,k_lfm3_two_tok_1_logit_124900
    };
    float last[2048], final[2048], norms[24];
    for(uint64_t step=0;step<2;++step) {
        if(step==1)
            test_second_token_late_layer_rollback(model,session,last,final,norms);
        assert(rudy_lfm3_forward_token(session,step,last,final,norms));
        double max_layer_delta=0.0;
        for(size_t layer=0;layer<24;++layer) {
            const double expected=expected_norms[step][layer];
            const double delta=fabs((double)norms[layer]-expected);
            if(delta>max_layer_delta) max_layer_delta=delta;
            if(delta>2e-4*(1.+fabs(expected))) {
                fprintf(stderr,"FULL TWO TOKEN MISMATCH: token=%llu layer=%zu observed=%.9g expected=%.9g\n",
                  (unsigned long long)step,layer,(double)norms[layer],expected);
                assert(0);
            }
        }
        for(size_t i=0;i<8;++i) {
            assert(fabs((double)last[i]-(double)expected_last_first[step][i])
                <= 2e-4*(1.+fabs((double)expected_last_first[step][i])));
            assert(fabs((double)final[i]-(double)expected_final_first[step][i])
                <= 2e-4*(1.+fabs((double)expected_final_first[step][i])));
        }
        double final_sq=0;
        for(size_t i=0;i<2048;++i) final_sq+=(double)final[i]*(double)final[i];
        assert(fabs(sqrt(final_sq)-expected_final_l2[step])
            <=2e-4*(1.+expected_final_l2[step]));
        float logits[3];
        assert(rudy_native_compute_logit(&model->base,final,0,&logits[0]));
        assert(rudy_native_compute_logit(&model->base,final,1,&logits[1]));
        assert(rudy_native_compute_logit(&model->base,final,124900,&logits[2]));
        const double expected_logits[3]={
            expected_logit0[step],expected_logit1[step],expected_eos[step]};
        for(size_t i=0;i<3;++i)
            assert(fabs((double)logits[i]-expected_logits[i])
                <=2e-4*(1.+fabs(expected_logits[i])));
        assert(session->next_token==step+1);
        assert(session->attention_states[2].cached_tokens==step+1);
        assert(session->attention_states[4].cached_tokens==step+1);
        assert(session->conv_state->layers[0].valid_count==step+1);
        printf("[PASS] independent token=%llu: 24 causal layer norms max delta %.9g, final L2 %.9g, logits [0,1,EOS]=[%.9g,%.9g,%.9g]\n",
             (unsigned long long)step,max_layer_delta,sqrt(final_sq),
             (double)logits[0],(double)logits[1],(double)logits[2]);
    }
    rudy_lfm3_forward_session_free(session);
    rudy_lfm3_descriptor_free(model);
    free(session); free(model);
}


/* R8-E6: independently computed third causal token validates chained
 * ShortConv histories and both attention cache kinds beyond the second step. */
static void test_lfm3_three_token_gguf_numpy_oracle(void) {
    printf("[RUN ] R8-E6 independent full-model 3-token causal GGUF oracle\n");
    const char* file=real_lfm3_model_path();
    if (access(file,0)!=0) {
        const char* req=getenv("LFM3_REAL_GGUF_REQUIRED");
        assert((!req || strcmp(req,"1")!=0));
        printf("[SKIP] missing real model\n");
        return;
    }
    RudyLFM3ModelDescriptor* model=calloc(1,sizeof(*model));
    RudyLFM3ForwardSession* session=calloc(1,sizeof(*session));
    assert(model && session);
    rudy_lfm3_descriptor_init(model);
    assert(rudy_lfm3_descriptor_load(file,model));
    assert(rudy_lfm3_forward_session_init(session,model,4,8u*1024u*1024u));
    const double* norms_ref[3]={
        k_lfm3_three_tok_0_layer_l2,
        k_lfm3_three_tok_1_layer_l2,
        k_lfm3_three_tok_2_layer_l2,
    };
    const float* first8_ref[3]={
        k_lfm3_three_tok_0_final_first8,
        k_lfm3_three_tok_1_final_first8,
        k_lfm3_three_tok_2_final_first8,
    };
    const double final_l2_ref[3]={
        k_lfm3_three_tok_0_final_l2,
        k_lfm3_three_tok_1_final_l2,
        k_lfm3_three_tok_2_final_l2,
    };
    const double logit0_ref[3]={
        k_lfm3_three_tok_0_logit_0,
        k_lfm3_three_tok_1_logit_0,
        k_lfm3_three_tok_2_logit_0,
    };
    const double logit1_ref[3]={
        k_lfm3_three_tok_0_logit_1,
        k_lfm3_three_tok_1_logit_1,
        k_lfm3_three_tok_2_logit_1,
    };
    const double eos_ref[3]={
        k_lfm3_three_tok_0_logit_124900,
        k_lfm3_three_tok_1_logit_124900,
        k_lfm3_three_tok_2_logit_124900,
    };
    float hidden[2048], normed[2048], norms[24];
    for(uint64_t tok=0;tok<3;++tok) {
        assert(rudy_lfm3_forward_token(session,tok,hidden,normed,norms));
        double max_delta=0.0, final_sq=0.0;
        for(size_t i=0;i<24;++i) {
            const double delta=fabs((double)norms[i]-norms_ref[tok][i]);
            if(delta>max_delta)max_delta=delta;
            assert(delta<=2e-4*(1.+fabs(norms_ref[tok][i])));
        }
        for(size_t j=0;j<8;++j)
            assert(fabs((double)normed[j]-(double)first8_ref[tok][j])
                   <=2e-4*(1.+fabs((double)first8_ref[tok][j])));
        for(size_t j=0;j<2048;++j)
            final_sq+=(double)normed[j]*(double)normed[j];
        assert(fabs(sqrt(final_sq)-final_l2_ref[tok])
            <=2e-4*(1.+final_l2_ref[tok]));
        float score0,score1,eos;
        assert(rudy_native_compute_logit(&model->base,normed,0,&score0));
        assert(rudy_native_compute_logit(&model->base,normed,1,&score1));
        assert(rudy_native_compute_logit(&model->base,normed,124900,&eos));
        assert(fabs((double)score0-logit0_ref[tok])<=2e-4*(1.+fabs(logit0_ref[tok])));
        assert(fabs((double)score1-logit1_ref[tok])<=2e-4*(1.+fabs(logit1_ref[tok])));
        assert(fabs((double)eos-eos_ref[tok])<=2e-4*(1.+fabs(eos_ref[tok])));
        assert(session->next_token==tok+1);
        assert(session->conv_state->layers[0].valid_count==tok+1);
        assert(session->attention_states[2].cached_tokens==tok+1);
        assert(session->attention_states[4].cached_tokens==tok+1);
        printf("[PASS] GGUF NumPy causal token=%llu, final L2 %.9g, logits %.9g %.9g %.9g, max layer L2 diff %.3g\n",
               (unsigned long long)tok,sqrt(final_sq),
               (double)score0,(double)score1,(double)eos,max_delta);
    }
    rudy_lfm3_forward_session_free(session);
    rudy_lfm3_descriptor_free(model);
    free(session);free(model);
}


/* F1-lite: real GGUF prefill may discard intermediate final normalization
 * only when 13 ShortConv histories + 11 attention caches are exactly equal. */
static void test_lfm3_prefill_state_and_rollback(void) {
    printf("[RUN ] F1 lightweight prefill causal/cache/rollback parity\n");
    const char* file = real_lfm3_model_path();
    if (access(file, 0) != 0) {
        assert(!getenv("LFM3_REAL_GGUF_REQUIRED"));
        printf("[SKIP] model missing\n");
        return;
    }
    RudyLFM3ModelDescriptor* model = calloc(1, sizeof(*model));
    RudyLFM3ForwardSession* old = calloc(1, sizeof(*old));
    RudyLFM3ForwardSession* lite = calloc(1, sizeof(*lite));
    assert(model && old && lite);
    rudy_lfm3_descriptor_init(model);
    assert(rudy_lfm3_descriptor_load(file, model));
    assert(rudy_lfm3_forward_session_init(old, model, 4u, 8u*1024u*1024u));
    assert(rudy_lfm3_forward_session_init(lite, model, 4u, 8u*1024u*1024u));

    /* First token is truly causal, so the next token must see same
     * weight-dependent conv state and every KV slot. */
    float old_last[2048], old_final[2048], new_last[2048], new_final[2048];
    assert(!rudy_lfm3_forward_token_prefill(lite, 128000u));
    assert(lite->next_token == 0);
    assert(rudy_lfm3_forward_token(old, 0u, old_last, old_final, NULL));
    assert(rudy_lfm3_forward_token_prefill(lite, 0u));
    assert(lite->next_token == old->next_token);
    assert(memcmp(old->conv_state, lite->conv_state, sizeof(*old->conv_state)) == 0);
    for (uint32_t layer=0; layer<RUDY_LFM3_LAYER_COUNT; ++layer) {
        if (!rudy_lfm3_is_attn_layer(layer)) continue;
        const RudyLFM3AttentionState* a = &old->attention_states[layer];
        const RudyLFM3AttentionState* b = &lite->attention_states[layer];
        assert(a->cached_tokens == b->cached_tokens);
        assert(a->next_position == b->next_position);
        assert(memcmp(a->key_cache, b->key_cache, 512u*sizeof(float)) == 0);
        assert(memcmp(a->value_cache, b->value_cache, 512u*sizeof(float)) == 0);
    }

    /* Malformed last-layer view must reject and roll back all earlier
     * ShortConv/GQA/SWA updates, preserving previous committed token. */
    RudyLFM3ShortConvState* save = malloc(sizeof(*save));
    assert(save);
    memcpy(save, lite->conv_state, sizeof(*save));
    const bool valid = model->layers[23].conv.ffn_down.is_valid;
    assert(valid);
    model->layers[23].conv.ffn_down.is_valid = false;
    assert(!rudy_lfm3_forward_token_prefill(lite, 1u));
    model->layers[23].conv.ffn_down.is_valid = valid;
    assert(lite->next_token == 1u);
    assert(memcmp(lite->conv_state, save, sizeof(*save)) == 0);
    for (uint32_t layer=0; layer<RUDY_LFM3_LAYER_COUNT; ++layer) {
        if (rudy_lfm3_is_attn_layer(layer))
            assert(lite->attention_states[layer].next_position == 1u);
    }
    free(save);
    assert(rudy_lfm3_forward_token(old, 1u, old_last, old_final, NULL));
    assert(rudy_lfm3_forward_token(lite, 1u, new_last, new_final, NULL));
    assert(memcmp(old_last, new_last, sizeof(old_last)) == 0);
    assert(memcmp(old_final, new_final, sizeof(old_final)) == 0);
    assert(memcmp(old->conv_state, lite->conv_state, sizeof(*old->conv_state)) == 0);

    float old_logit = 0.0f, new_logit = 0.0f;
    assert(rudy_native_compute_logit(&model->base, old_final, 0u, &old_logit));
    assert(rudy_native_compute_logit(&model->base, new_final, 0u, &new_logit));
    assert(old_logit == new_logit);
    rudy_lfm3_forward_session_free(old);
    rudy_lfm3_forward_session_free(lite);
    rudy_lfm3_descriptor_free(model);
    free(old); free(lite); free(model);
    printf("[PASS] lightweight prompt prefill exact 13 conv/11 KV state and logits\n");
}


static void test_lfm3_high_context_cache_admission(void) {
    printf("[RUN ] LFM3 256K context cache memory budget estimator\n");
    size_t low=0, medium=0, high=0, sentinel=9876u;
    assert(!rudy_lfm3_forward_required_cache_bytes(0u,&sentinel));
    assert(sentinel==9876u);
    assert(!rudy_lfm3_forward_required_cache_bytes(
        RUDY_LFM3_CONTEXT_LENGTH+1u,&sentinel));
    assert(sentinel==9876u);
    assert(!rudy_lfm3_forward_required_cache_bytes(64u,NULL));
    assert(rudy_lfm3_forward_required_cache_bytes(64u,&low));
    assert(rudy_lfm3_forward_required_cache_bytes(32768u,&medium));
    assert(rudy_lfm3_forward_required_cache_bytes(
        RUDY_LFM3_CONTEXT_LENGTH,&high));
    assert(low<medium && medium<high);
    assert(high > (size_t)6u*1024u*1024u*1024u);
    printf("[PASS] KV admission 64=%zu bytes, 32K=%zu bytes, 256K=%zu bytes (about %.3f GiB)\n",
            low,medium,high,(double)high/(1024.0*1024.0*1024.0));
}

/* Experimental R8-E15B full-model 24-layer paged FP16 KV opt-in.
 * Compare the same real GGUF sequence with current F32, then independently
 * induce a late-layer failure to certify cross-layer KV/ShortConv rollback. */
static void test_lfm3_paged_fp16_full_model(void) {
    printf("[RUN ] R8-E15B real 24-layer paged FP16 KV forward parity and rollback\n");
    const char* path=real_lfm3_model_path();
    if(access(path,0)!=0) {
        assert(!getenv("LFM3_REAL_GGUF_REQUIRED"));
        printf("[SKIP] GGUF absent\n");
        return;
    }
    RudyLFM3ModelDescriptor* model=calloc(1,sizeof(*model));
    RudyLFM3ForwardSession* f32=calloc(1,sizeof(*f32));
    RudyLFM3ForwardSession* fp16=calloc(1,sizeof(*fp16));
    RudyLFM3ForwardSession* long_context=calloc(1,sizeof(*long_context));
    assert(model && f32 && fp16 && long_context);
    rudy_lfm3_descriptor_init(model);
    assert(rudy_lfm3_descriptor_load(path,model));
    /* Long-causal inference is opt-in so the regular full suite retains its
     * short, deterministic baseline. The 32-token gate must pass on demand. */
    const char* const long_mode=getenv("RUDY_LFM3_FP16_32_REQUIRED");
    const bool require_32=long_mode && strcmp(long_mode,"1")==0;
    const uint32_t token_capacity=require_32?32u:8u;
    assert(rudy_lfm3_forward_session_init(
        f32,model,token_capacity,8u*1024u*1024u));
    assert(rudy_lfm3_forward_session_init_paged_fp16(
        fp16,model,token_capacity,16u*1024u*1024u));
    /* R8-E18: explicit experiment flag, with the existing FP32
     * two-pass session as a numerical reference. */
    const char* streaming=getenv("RUDY_LFM3_STREAMING_REQUIRED");
    const bool streaming_requested=streaming && strcmp(streaming,"1")==0;
    if(streaming_requested) {
        assert(rudy_lfm3_forward_session_set_streaming(fp16,true));
        for(uint32_t layer=0;layer<RUDY_LFM3_LAYER_COUNT;++layer)
            if(rudy_lfm3_is_attn_layer(layer))
                assert(fp16->attention_states[layer].experimental_streaming);
        assert(!f32->attention_states[2u].experimental_streaming);
    }
    assert(rudy_lfm3_forward_session_init_paged_fp16(
        long_context,model,RUDY_LFM3_CONTEXT_LENGTH,16u*1024u*1024u));
    if(streaming_requested)
        assert(rudy_lfm3_forward_session_set_streaming(long_context,true));
    const size_t initially=rudy_lfm3_forward_paged_fp16_charged_bytes(
        long_context);
    assert(initially>0u && initially<2u*1024u*1024u);
    float long_hidden[2048],long_final[2048];
    assert(rudy_lfm3_forward_token(
        long_context,0u,long_hidden,long_final,NULL));
    assert(long_context->next_token==1u);
    assert(rudy_lfm3_forward_paged_fp16_charged_bytes(long_context)
           <16u*1024u*1024u);
    printf("[PASS] 256K logical context commits first full 24-layer token "
           "with page-on-demand KV under 16MiB session budget\n");
    rudy_lfm3_forward_session_free(long_context);

    /* A constrained allocation can admit page tables but deny the FIRST
     * actual page. The failed token must roll back ShortConv state and all
     * previously admitted layers. No late page debt may remain. */
    const size_t short_budget=sizeof(RudyLFM3ShortConvState)+11u*9000u;
    assert(rudy_lfm3_forward_session_init_paged_fp16(
        long_context,model,RUDY_LFM3_CONTEXT_LENGTH,short_budget));
    if(streaming_requested)
        assert(rudy_lfm3_forward_session_set_streaming(long_context,true));
    const size_t admitted=rudy_lfm3_forward_paged_fp16_charged_bytes(long_context);
    assert(admitted>0u && admitted<short_budget);
    float denied_hidden[2048],denied_final[2048];
    for(size_t i=0;i<2048u;++i)
        denied_hidden[i]=5.0f,denied_final[i]=-5.0f;
    assert(!rudy_lfm3_forward_token(
        long_context,0u,denied_hidden,denied_final,NULL));
    assert(long_context->next_token==0u);
    assert(rudy_lfm3_forward_paged_fp16_charged_bytes(long_context)==admitted);
    for(size_t i=0;i<2048u;++i)
        assert(denied_hidden[i]==5.0f && denied_final[i]==-5.0f);
    rudy_lfm3_forward_session_free(long_context);

    /* A budget below per-layer table cost fails before allocating KV pages. */
    assert(!rudy_lfm3_forward_session_init_paged_fp16(
        long_context,model,RUDY_LFM3_CONTEXT_LENGTH,1024u));
    assert(long_context->magic==0u);
    const size_t base=rudy_lfm3_forward_paged_fp16_charged_bytes(fp16);
    assert(base && base<2u*1024u*1024u);
    /* Token zero rollback must release ALL newly allocated first pages,
     * not only restore a preexisting SWA slot. */
    {
        const bool prior=model->layers[23].conv.ffn_down.is_valid;
        assert(prior);
        model->layers[23].conv.ffn_down.is_valid=false;
        float output1[2048]={0},output2[2048]={0};
        assert(!rudy_lfm3_forward_token(fp16,0u,output1,output2,NULL));
        model->layers[23].conv.ffn_down.is_valid=prior;
        assert(fp16->next_token==0u);
        assert(rudy_lfm3_forward_paged_fp16_charged_bytes(fp16)==base);
        for(uint32_t layer=0;layer<RUDY_LFM3_LAYER_COUNT;++layer)
            if(rudy_lfm3_is_attn_layer(layer)) {
                const RudyLFM3AttentionState* a=&fp16->attention_states[layer];
                assert(a->next_position==0u && a->cached_tokens==0u);
            }
        printf("[PASS] failed first token released all 11 newly created FP16 KV pages\n");
    }
    float hidden32[2048],norm32[2048],hidden16[2048],norm16[2048];
    double worst=0.0;
    for(uint64_t token=0;token<3u;++token) {
        if(token==1u) {
            const size_t before=rudy_lfm3_forward_paged_fp16_charged_bytes(fp16);
            const bool prior=model->layers[23].conv.ffn_down.is_valid;
            assert(prior);
            model->layers[23].conv.ffn_down.is_valid=false;
            float sentinel32[2048],sentinel16[2048];
            for(size_t j=0;j<2048u;++j) {
                sentinel32[j]=3.25f;
                sentinel16[j]=-7.5f;
            }
            assert(!rudy_lfm3_forward_token(
                fp16,token,sentinel32,sentinel16,NULL));
            model->layers[23].conv.ffn_down.is_valid=prior;
            assert(fp16->next_token==1u);
            assert(rudy_lfm3_forward_paged_fp16_charged_bytes(fp16)==before);
            for(uint32_t layer=0;layer<RUDY_LFM3_LAYER_COUNT;++layer)
                if(rudy_lfm3_is_attn_layer(layer)) {
                    const RudyLFM3AttentionState* a=&fp16->attention_states[layer];
                    assert(a->next_position==1u && a->cached_tokens==1u);
                }
            for(size_t j=0;j<2048u;++j)
                assert(sentinel32[j]==3.25f && sentinel16[j]==-7.5f);
            printf("[PASS] failed token preserved all 11 FP16 KV caches, budget and outputs\n");
        }
        assert(rudy_lfm3_forward_token(f32,token,hidden32,norm32,NULL));
        assert(rudy_lfm3_forward_token(fp16,token,hidden16,norm16,NULL));
        double delta=0.0;
        for(size_t j=0;j<2048u;++j) {
            assert(isfinite(hidden16[j]) && isfinite(norm16[j]));
            double d=fabs((double)norm32[j]-(double)norm16[j]);
            if(d>delta) delta=d;
        }
        if(delta>worst) worst=delta;
        float score32=0.f,score16=0.f;
        assert(rudy_native_compute_logit(&model->base,norm32,0u,&score32));
        assert(rudy_native_compute_logit(&model->base,norm16,0u,&score16));
        printf("[LFM3_FP16] token=%llu max_final_abs_delta=%.9g logit0_delta=%.9g charged=%zu\n",
               (unsigned long long)token,delta,
               fabs((double)score32-(double)score16),
               rudy_lfm3_forward_paged_fp16_charged_bytes(fp16));
        assert(delta<=0.25);
        assert(fabs((double)score32-(double)score16)<=0.25);
        uint64_t token32=UINT64_MAX,token16=UINT64_MAX;
        float top32=0.f,top16=0.f;
        assert(rudy_lfm3_greedy_top1_workers(
            model,norm32,&token32,&top32,2u));
        assert(rudy_lfm3_greedy_top1_workers(
            model,norm16,&token16,&top16,2u));
        printf("[LFM3_FP16] selected_token=%llu vs_f32=%llu top_logit_delta=%.9g\n",
            (unsigned long long)token16,(unsigned long long)token32,
            fabs((double)top32-(double)top16));
        assert(token32==token16);
    }
    /* Extend GGUF quality evidence to 8 sequential causal tokens.
     * This is still a local sample, not independent 8/32-token PyTorch parity. */
    unsigned top1_disagreements=0u;
    for(uint64_t t=3u;t<token_capacity;++t) {
        assert(rudy_lfm3_forward_token(f32,t,hidden32,norm32,NULL));
        assert(rudy_lfm3_forward_token(fp16,t,hidden16,norm16,NULL));
        double delta=0.0;
        for(size_t j=0;j<2048u;++j) {
            assert(isfinite(norm16[j]));
            const double d=fabs((double)norm32[j]-(double)norm16[j]);
            if(d>delta) delta=d;
        }
        if(delta>worst) worst=delta;
        /* Full-vocabulary top-1 on all eight baseline tokens, then
         * checkpoints 15/23/31 during the extended 32-token oracle. */
        if(t<8u || t==15u || t==23u || t==31u) {
            uint64_t id32=UINT64_MAX,id16=UINT64_MAX;
            float score32=0.f,score16=0.f;
            assert(rudy_lfm3_greedy_top1_workers(
                model,norm32,&id32,&score32,2u));
            assert(rudy_lfm3_greedy_top1_workers(
                model,norm16,&id16,&score16,2u));
            if(id32!=id16) ++top1_disagreements;
            printf("[LFM3_FP16_%u] t=%llu max_abs_delta=%.9g "
                   "top1_f32=%llu top1_fp16=%llu top1_delta=%.9g\n",
                token_capacity,(unsigned long long)t,delta,
                (unsigned long long)id32,(unsigned long long)id16,
                fabs((double)score32-(double)score16));
        } else if(t%4u==0u) {
            printf("[LFM3_FP16_%u] t=%llu max_abs_delta=%.9g\n",
                   token_capacity,(unsigned long long)t,delta);
        }
        assert(delta<0.25);
    }
    assert(top1_disagreements==0u);
    assert(fp16->next_token==f32->next_token);
    assert(fp16->next_token==token_capacity);
    if(streaming_requested) {
        /* Changing algorithm halfway through an active conversation must
         * fail without toggling any of the 11 attention layer policies. */
        assert(!rudy_lfm3_forward_session_set_streaming(fp16,false));
        for(uint32_t layer=0;layer<RUDY_LFM3_LAYER_COUNT;++layer)
            if(rudy_lfm3_is_attn_layer(layer))
                assert(fp16->attention_states[layer].experimental_streaming);
    }
    assert(rudy_lfm3_forward_paged_fp16_charged_bytes(fp16)
           <16u*1024u*1024u);
    assert(rudy_lfm3_forward_session_reset(fp16));
    assert(fp16->next_token==0u);
    const size_t after_reset=rudy_lfm3_forward_paged_fp16_charged_bytes(fp16);
    assert(after_reset==base);
    assert(rudy_lfm3_forward_token(fp16,0u,hidden16,norm16,NULL));
    assert(rudy_lfm3_forward_session_reset(f32));
    assert(rudy_lfm3_forward_token(f32,0u,hidden32,norm32,NULL));
    assert(memcmp(norm16,norm32,sizeof(norm16))==0);
    rudy_lfm3_forward_session_free(f32);
    rudy_lfm3_forward_session_free(fp16);
    rudy_lfm3_forward_session_free(long_context);
    rudy_lfm3_descriptor_free(model);
    free(f32);free(fp16);free(long_context);free(model);
    printf("[PASS] R8-E18 real GGUF full-model %u-token paged FP16 "
           "streaming=%d, worst_final_abs_delta=%.9g\n",
           token_capacity,(int)streaming_requested,worst);
}

/* R8-E20 diagnostic: real LiquidAI chat-tokenized bilingual prompts instead
 * of the synthetic 0..31 token-ID sequence. This is independent of a model
 * "quality" claim: record drift and greedy differences without hiding any
 * divergence. Runs only if RUDY_LFM3_E20_REAL_PROMPTS=1.
 */
static void test_lfm3_e20_real_prompt_quality(void) {
    const char* enable=getenv("RUDY_LFM3_E20_REAL_PROMPTS");
    if(!enable || strcmp(enable,"1")!=0) return;
    const char* path=real_lfm3_model_path();
    assert(access(path,0)==0 && "E20 requires authentic GGUF");
    RudyLFM3ModelDescriptor* model=calloc(1,sizeof(*model));
    RudyNativeTokenizer* tok=calloc(1,sizeof(*tok));
    RudyLFM3ForwardSession* f32=calloc(1,sizeof(*f32));
    RudyLFM3ForwardSession* f16=calloc(1,sizeof(*f16));
    assert(model && tok && f32 && f16);
    rudy_lfm3_descriptor_init(model);
    assert(rudy_lfm3_descriptor_load(path,model));
    assert(rudy_lfm3_tokenizer_load_descriptor(model,tok));
    const char* prompts[]={"Hi","Berapa hasil 12 dikali 7?",
                            "What is the capital of Indonesia?"};
    const char* labels[]={"en_hi","id_math","en_capital"};
    unsigned mismatch_count=0u;
    double worst=0.0;
    for(size_t case_id=0;case_id<3u;++case_id) {
        uint64_t tokens[128]={0};
        size_t n=0;
        assert(rudy_lfm3_chat_encode_user_prompt(
            tok,NULL,prompts[case_id],false,tokens,128,&n));
        assert(n>0u && n<128u);
        assert(rudy_lfm3_forward_session_init(
            f32,model,128u,32u*1024u*1024u));
        assert(rudy_lfm3_forward_session_init_paged_fp16(
            f16,model,128u,16u*1024u*1024u));
        assert(rudy_lfm3_forward_session_set_streaming(f16,true));
        float hidden32[2048],hidden16[2048],norm32[2048],norm16[2048];
        const clock_t t0=clock();
        for(size_t j=0;j<n;++j) {
            const bool is_last=j+1u==n;
            if(is_last) {
                assert(rudy_lfm3_forward_token(
                    f32,tokens[j],hidden32,norm32,NULL));
                assert(rudy_lfm3_forward_token(
                    f16,tokens[j],hidden16,norm16,NULL));
            } else {
                assert(rudy_lfm3_forward_token_prefill(f32,tokens[j]));
                assert(rudy_lfm3_forward_token_prefill(f16,tokens[j]));
            }
        }
        const double cpu_sec=(double)(clock()-t0)/CLOCKS_PER_SEC;
        double max_delta=0.0;
        for(size_t j=0;j<2048u;++j) {
            assert(isfinite(norm32[j]) && isfinite(norm16[j]));
            const double delta=fabs((double)norm32[j]-(double)norm16[j]);
            if(delta>max_delta) max_delta=delta;
        }
        if(max_delta>worst) worst=max_delta;
        uint64_t id32=UINT64_MAX,id16=UINT64_MAX;
        float score32=0.0f,score16=0.0f;
        assert(rudy_lfm3_greedy_top1_workers(
            model,norm32,&id32,&score32,2u));
        assert(rudy_lfm3_greedy_top1_workers(
            model,norm16,&id16,&score16,2u));
        if(id32!=id16) ++mismatch_count;
        printf("[E20_NATURAL] prompt=%s tokens=%zu cpu_seconds=%.3f "
               "max_abs_final=%.9g top1_f32=%llu top1_fp16=%llu "
               "top_logit_delta=%.9g cache_bytes=%zu\n",
            labels[case_id],n,cpu_sec,max_delta,
            (unsigned long long)id32,(unsigned long long)id16,
            fabs((double)score32-(double)score16),
            rudy_lfm3_forward_paged_fp16_charged_bytes(f16));
        assert(f32->next_token==n && f16->next_token==n);
        assert(max_delta<2.0 && "Unexpectedly large FP16 error");
        rudy_lfm3_forward_session_free(f32);
        rudy_lfm3_forward_session_free(f16);
    }
    printf("[E20_NATURAL_SUMMARY] prompts=3 top1_disagreements=%u "
           "worst_abs_final=%.9g\n",mismatch_count,worst);
    rudy_native_tokenizer_free(tok);
    rudy_lfm3_descriptor_free(model);
    free(f32);free(f16);free(tok);free(model);
}

void testNativeLFM3ForwardSuite(void) {
    printf("\n=== Native LFM3 R8-D3 24-Layer Forward Suite ===\n");
    test_lfm3_high_context_cache_admission();
    test_lfm3_real_24_layer_one_token();
    test_lfm3_two_token_independent_full_model_oracle();
    test_lfm3_three_token_gguf_numpy_oracle();
    test_lfm3_prefill_state_and_rollback();
    test_lfm3_paged_fp16_full_model();
    test_lfm3_e20_real_prompt_quality();
    printf("=== Native LFM3 R8-D3 Forward Suite: PASS ===\n\n");
}
