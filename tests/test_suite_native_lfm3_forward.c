#include "rudy/ai/native/lfm3_forward.h"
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
    return (s && s[0]) ? s :
        "G:\\project\\cika\\build\\lfm3_rudy\\LFM3-1.7B-Q4_K_M.gguf";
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

void testNativeLFM3ForwardSuite(void) {
    printf("\n=== Native LFM3 R8-D3 24-Layer Forward Suite ===\n");
    test_lfm3_real_24_layer_one_token();
    test_lfm3_two_token_independent_full_model_oracle();
    test_lfm3_three_token_gguf_numpy_oracle();
    printf("=== Native LFM3 R8-D3 Forward Suite: PASS ===\n\n");
}
