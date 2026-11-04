#include "rudy/ai/native/lfm3_generate.h"
#include "rudy/ai/native/lfm3.h"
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
    if (s && s[0]) return s;
#ifdef _WIN32
    return "G:\\project\\cika\\build\\lfm3_rudy\\LFM3-1.7B-Q4_K_M.gguf";
#else
    return "/mnt/g/project/cika/build/lfm3_rudy/LFM3-1.7B-Q4_K_M.gguf";
#endif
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

typedef struct RudyLFM3StreamProbe {
    RudyLFM3StreamEvent events[8];
    uint64_t ids[8];
    float scores[8];
    size_t indices[8];
    size_t n;
    int reject_token_index;
} RudyLFM3StreamProbe;

static bool record_lfm3_stream_event(RudyLFM3StreamEvent event,
                                      uint64_t token_id,float logit,
                                      size_t token_index,void* user_data) {
    RudyLFM3StreamProbe* p=(RudyLFM3StreamProbe*)user_data;
    assert(p && p->n<8);
    size_t n=p->n++;
    p->events[n]=event;p->ids[n]=token_id;
    p->scores[n]=logit;p->indices[n]=token_index;
    return !(event==RUDY_LFM3_STREAM_TOKEN &&
             p->reject_token_index>=0 &&
             token_index==(size_t)p->reject_token_index);
}

typedef struct RudyLFM3TextProbe {
    char text[512];
    size_t length;
    unsigned token_chunks;
    unsigned commits;
    unsigned aborts;
    bool reject_first_chunk;
} RudyLFM3TextProbe;

static bool collect_lfm3_text(RudyLFM3StreamEvent event, const char* utf8,
                              size_t bytes, size_t token_index,
                              void* user_data) {
    RudyLFM3TextProbe* p = (RudyLFM3TextProbe*)user_data;
    (void)token_index;
    assert(p && bytes < sizeof(p->text) - p->length);
    if (bytes) {
        assert(utf8);
        memcpy(p->text + p->length, utf8, bytes);
        p->length += bytes;
        p->text[p->length] = '\0';
    }
    if (event == RUDY_LFM3_STREAM_TOKEN) {
        p->token_chunks++;
        return !(p->reject_first_chunk && p->token_chunks == 1);
    }
    if (event == RUDY_LFM3_STREAM_COMMIT) p->commits++;
    if (event == RUDY_LFM3_STREAM_ABORT) p->aborts++;
    return true;
}

static void test_lfm3_text_adapter_unicode(void) {
    const char* path = get_real_path();
    if (access(path, 0) != 0) {
        assert(!getenv("LFM3_REAL_GGUF_REQUIRED"));
        printf("[SKIP] LFM3 text adapter real tokenizer fixture missing\n");
        return;
    }
    RudyNativeTokenizer tokenizer;
    memset(&tokenizer, 0, sizeof(tokenizer));
    assert(rudy_lfm3_tokenizer_load(path, &tokenizer));
    const uint64_t emoji_ids[] = {
        71778, 231, 89611, 231, 88456, 262, 23304,
        238, 115, 115684, 111, 90160, 107
    };
    RudyLFM3TextProbe p = {0};
    RudyLFM3TextStreamAdapter adapter;
    assert(!rudy_lfm3_text_stream_adapter_init(
        NULL, &tokenizer, true, collect_lfm3_text, &p));
    assert(rudy_lfm3_text_stream_adapter_init(
        &adapter, &tokenizer, true, collect_lfm3_text, &p));
    for (size_t i = 0; i < sizeof(emoji_ids)/sizeof(emoji_ids[0]); ++i)
        assert(rudy_lfm3_text_stream_adapter_event(
            RUDY_LFM3_STREAM_TOKEN, emoji_ids[i], 0.f, i, &adapter));
    assert(rudy_lfm3_text_stream_adapter_event(
        RUDY_LFM3_STREAM_COMMIT, 0, 0.f,
        sizeof(emoji_ids)/sizeof(emoji_ids[0]), &adapter));
    assert(p.commits == 1 && p.aborts == 0);
    assert(strcmp(p.text, "😀 🚀 🌟 🇮🇩 🔥") == 0);
    assert(!rudy_lfm3_text_stream_adapter_event(
        RUDY_LFM3_STREAM_TOKEN, 0, 0.f, 13, &adapter));

    p = (RudyLFM3TextProbe){0};
    p.reject_first_chunk = true;
    assert(rudy_lfm3_text_stream_adapter_init(
        &adapter, &tokenizer, true, collect_lfm3_text, &p));
    assert(!rudy_lfm3_text_stream_adapter_event(
        RUDY_LFM3_STREAM_TOKEN, 35808, 0.f, 0, &adapter));
    assert(rudy_lfm3_text_stream_adapter_event(
        RUDY_LFM3_STREAM_ABORT, 0, 0.f, 1, &adapter));
    assert(p.token_chunks == 1 && p.aborts == 1 && p.commits == 0);
    assert(adapter.terminal);

    p = (RudyLFM3TextProbe){0};
    assert(rudy_lfm3_text_stream_adapter_init(
        &adapter, &tokenizer, true, collect_lfm3_text, &p));
    assert(!rudy_lfm3_text_stream_adapter_event(
        RUDY_LFM3_STREAM_TOKEN, UINT64_MAX, 0.f, 0, &adapter));
    assert(rudy_lfm3_text_stream_adapter_event(
        RUDY_LFM3_STREAM_ABORT, 0, 0.f, 0, &adapter));
    assert(p.aborts == 1 && p.token_chunks == 0);
    rudy_native_tokenizer_free(&tokenizer);
    printf("[PASS] LFM3 text adapter: emoji UTF-8, abort, invalid ID\n");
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

    /* Streaming abort after the first fully evaluated provisional token:
     * the callback sees TOKEN then ABORT; callers see zero partial outputs. */
    RudyLFM3StreamProbe stream={0};
    stream.reject_token_index=0;
    assert(!rudy_lfm3_generate_greedy_ids_stream(
        session,prompt,1,1,false,ids,scores,4,&count,
        NULL,NULL,record_lfm3_stream_event,&stream));
    assert(stream.n==2 && stream.events[0]==RUDY_LFM3_STREAM_TOKEN);
    assert(stream.events[1]==RUDY_LFM3_STREAM_ABORT);
    assert(stream.ids[0]==0 && stream.indices[0]==0);
    assert(stream.indices[1]==1);
    assert(session->next_token==0 && session->attention_states[2].cached_tokens==0);
    assert(session->conv_state->layers[0].valid_count==0);
    assert(ids[0]==UINT64_MAX && scores[0]==12345.f && count==999);

    /* Cancellation after a provisional TOKEN must also publish ABORT. */
    stream=(RudyLFM3StreamProbe){0};stream.reject_token_index=-1;
    probe=(RudyLFM3CancellationProbe){0,4};
    assert(!rudy_lfm3_generate_greedy_ids_stream(
        session,prompt,1,2,false,ids,scores,4,&count,
        lfm3_cancel_after_callback,&probe,record_lfm3_stream_event,&stream));
    assert(probe.callback_calls==4 && stream.n==2);
    assert(stream.events[0]==RUDY_LFM3_STREAM_TOKEN &&
           stream.events[1]==RUDY_LFM3_STREAM_ABORT);
    assert(session->next_token==0 && count==999 && ids[0]==UINT64_MAX);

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
    /* Successful streaming must deliver three provisional TOKEN events,
     * followed by one terminal COMMIT after public result publication. */
    assert(rudy_lfm3_forward_session_reset(session));
    stream=(RudyLFM3StreamProbe){0};stream.reject_token_index=-1;
    count=999;
    assert(rudy_lfm3_generate_greedy_ids_stream(
        session,prompt,1,3,false,ids,scores,4,&count,
        NULL,NULL,record_lfm3_stream_event,&stream));
    assert(stream.n==4 && count==3 && session->next_token==4);
    for(size_t i=0;i<3;i++) {
        assert(stream.events[i]==RUDY_LFM3_STREAM_TOKEN);
        assert(stream.ids[i]==ids[i] && stream.indices[i]==i);
        assert(stream.scores[i]==scores[i]);
    }
    assert(stream.events[3]==RUDY_LFM3_STREAM_COMMIT);
    assert(stream.indices[3]==3);
    printf("[PASS] native LFM3 streaming token/abort/commit with transactional rollback\n");

    /* Same native 24-layer GGUF generation through UTF-8 stream adapter. */
    RudyNativeTokenizer tokenizer;
    memset(&tokenizer, 0, sizeof(tokenizer));
    assert(rudy_lfm3_tokenizer_load_descriptor(model, &tokenizer));
    RudyLFM3TextStreamAdapter text_adapter;
    RudyLFM3TextProbe text_probe = {0};
    assert(rudy_lfm3_text_stream_adapter_init(
        &text_adapter, &tokenizer, true, collect_lfm3_text, &text_probe));
    assert(rudy_lfm3_forward_session_reset(session));
    count = 999;
    assert(rudy_lfm3_generate_greedy_ids_stream(
        session, prompt, 1, 3, false, ids, scores, 4, &count,
        NULL, NULL, rudy_lfm3_text_stream_adapter_event, &text_adapter));
    assert(count == 3 && text_probe.commits == 1 &&
           text_probe.aborts == 0 && text_adapter.terminal);
    rudy_native_tokenizer_free(&tokenizer);
    printf("[PASS] LFM3 GGUF generation with UTF-8 event adapter\n");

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
    test_lfm3_text_adapter_unicode();
    test_lfm3_first_party_token_id_generation();
    printf("=== LFM3 R8-E2 Native Token-ID Generation Suite: PASS ===\n\n");
}
