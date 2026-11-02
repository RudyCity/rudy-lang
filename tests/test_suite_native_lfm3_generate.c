#include "rudy/ai/native/lfm3_generate.h"
#include "test_suites.h"
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <io.h>
#define access _access
#else
#include <unistd.h>
#endif

static const char* get_real_path(void) {
    const char* s=getenv("RUDY_LFM3_GGUF_PATH");
    if(!s || !s[0]) s=getenv("LFM3_GGUF_PATH");
    return (s && s[0]) ? s:
        "G:\\project\\cika\\build\\lfm3_rudy\\LFM3-1.7B-Q4_K_M.gguf";
}

typedef struct RudyLFM3CancellationProbe {
    unsigned callback_calls;
    unsigned cancel_on_call;
} RudyLFM3CancellationProbe;

static bool lfm3_cancel_after_callback(void* user_data) {
    RudyLFM3CancellationProbe* probe = (RudyLFM3CancellationProbe*)user_data;
    probe->callback_calls++;
    return probe->callback_calls == probe->cancel_on_call;
}

static void test_lfm3_first_party_token_id_generation(void) {
    printf("[RUN ] native LFM3 greedy token ID generation (real 24-layer model)\n");
    const char* path=get_real_path();
    if(access(path,0)!=0) {
        assert(!getenv("LFM3_REAL_GGUF_REQUIRED") &&
               "Required real LFM3 GGUF missing");
        printf("[SKIP] model GGUF not present\n");
        return;
    }
    RudyLFM3ModelDescriptor* model=calloc(1,sizeof(*model));
    RudyLFM3ForwardSession* session=calloc(1,sizeof(*session));
    assert(model && session);
    rudy_lfm3_descriptor_init(model);
    assert(rudy_lfm3_descriptor_load(path,model));
    assert(rudy_lfm3_forward_session_init(session,model,8u,8u*1024u*1024u));

    const uint64_t prompt[1]={0};
    uint64_t ids[4]={UINT64_MAX,UINT64_MAX,UINT64_MAX,UINT64_MAX};
    float scores[4]={12345.f,12345.f,12345.f,12345.f};
    size_t count=999;
    assert(!rudy_lfm3_generate_greedy_ids(
                session,prompt,1,RUDY_LFM3_GREEDY_GENERATION_MAX_TOKENS+1u,false,ids,scores,4,&count));
    assert(!rudy_lfm3_generate_greedy_ids(
                session,prompt,1,1,false,ids,scores,0,&count));
    assert(count==999 && ids[0]==UINT64_MAX &&
           session->next_token==0);

    /* Reject cancellation before any work without changing caller buffers. */
    RudyLFM3CancellationProbe probe={0,1};
    assert(!rudy_lfm3_generate_greedy_ids_cancellable(
        session,prompt,1,1,false,ids,scores,4,&count,
        lfm3_cancel_after_callback,&probe));
    assert(probe.callback_calls==1 && session->next_token==0);
    assert(ids[0]==UINT64_MAX && scores[0]==12345.f && count==999);

    /* Abort after the prompt's real 24-layer forward and reset all caches. */
    probe=(RudyLFM3CancellationProbe){0,3};
    assert(!rudy_lfm3_generate_greedy_ids_cancellable(
        session,prompt,1,1,false,ids,scores,4,&count,
        lfm3_cancel_after_callback,&probe));
    assert(probe.callback_calls==3 && session->next_token==0);
    assert(session->attention_states[2].cached_tokens==0);
    assert(session->conv_state->layers[0].valid_count==0);
    assert(ids[0]==UINT64_MAX && scores[0]==12345.f && count==999);

    /* Abort after one sampled token's forward, before result publication. */
    probe=(RudyLFM3CancellationProbe){0,4};
    assert(!rudy_lfm3_generate_greedy_ids_cancellable(
        session,prompt,1,1,false,ids,scores,4,&count,
        lfm3_cancel_after_callback,&probe));
    assert(probe.callback_calls==4 && session->next_token==0);
    assert(session->attention_states[2].cached_tokens==0);
    assert(session->conv_state->layers[0].valid_count==0);
    assert(ids[0]==UINT64_MAX && scores[0]==12345.f && count==999);
    printf("[PASS] cancellation prefill/decode/commit and reusable KV cache\n");

    /* Check one sampled token against independent 128000-row NumPy oracle. */
    assert(rudy_lfm3_generate_greedy_ids(
                session,prompt,1,1,false,ids,scores,4,&count));
    assert(count==1 && ids[0]==0);
    assert(fabs((double)scores[0]-14.623275756835938) < 1e-3);
    assert(session->next_token==2);
    assert(session->attention_states[2].cached_tokens==2);
    assert(session->conv_state->layers[0].valid_count==2);
    printf("[PASS] independent greedy oracle: one generated token=%llu score=%.8g\n",
          (unsigned long long)ids[0],(double)scores[0]);

    /* Additional cached multi-token smoke test: all 24 layers/step and
     * all 128k vocabulary rows scanned on every decoding step. Token 2/3
     * values are NOT yet independently certified against LiquidAI PyTorch. */
    assert(rudy_lfm3_forward_session_reset(session));
    count=999;
    assert(rudy_lfm3_generate_greedy_ids(
                session,prompt,1,3,false,ids,scores,4,&count));
    assert(count==3 && ids[0]==0 && session->next_token==4);
    assert(session->attention_states[2].cached_tokens==4);
    assert(session->attention_states[4].cached_tokens==4);
    assert(session->conv_state->layers[0].valid_count==4);
    for(size_t i=0;i<count;++i) {
        assert(ids[i]<RUDY_LFM3_VOCAB_SIZE && isfinite(scores[i]));
        printf("  generated[%zu]=%llu logit=%.8g\n",i,
               (unsigned long long)ids[i],(double)scores[i]);
    }
    /* Re-entry into an already decoded session must fail without
     * altering output or cached positions. */
    uint64_t oldnext=session->next_token;
    uint64_t oldid=ids[0];
    count=888;
    assert(!rudy_lfm3_generate_greedy_ids(
                session,prompt,1,1,true,ids,scores,4,&count));
    assert(session->next_token==oldnext && count==888 && ids[0]==oldid);

    rudy_lfm3_forward_session_free(session);
    rudy_lfm3_descriptor_free(model);
    free(session);free(model);
    printf("[PASS] LFM3 three-step native token ID decode + cache lifecycle\n");
}

void testNativeLFM3GenerateSuite(void) {
    printf("\n=== LFM3 R8-E2 Native Token-ID Generation Suite ===\n");
    test_lfm3_first_party_token_id_generation();
    printf("=== LFM3 R8-E2 Native Token-ID Generation Suite: PASS ===\n\n");
}
