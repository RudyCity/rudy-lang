#ifdef NDEBUG
#error "Experimental streaming attention safety test requires assertions"
#endif
#include "rudy/ai/native/lfm3_attention.h"
#include "rudy/ai/native/lfm3_kv_fp16.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

/* Four independent attention states: checked original/online F32 and
 * checked original/online FP16. Compare every head dimension at EVERY
 * step, including the new page at token 256 and the SWA wrap boundary.
 * The state is never shared across calls or threads. */
static void inputs(uint32_t t,float* q,float* k,float* v,float* gate) {
    for(unsigned i=0;i<32u;++i)
        q[i]=((int)((i*19u+t*13u)%103u)-51)/79.0f;
    for(unsigned i=0;i<16u;++i) {
        k[i]=((int)((i*17u+t*11u)%97u)-48)/113.0f;
        v[i]=((int)((i*13u+t*23u)%101u)-50)/67.0f;
    }
    for(unsigned i=0;i<4u;++i)
        gate[i]=((int)((i*7u+t)%19u)-9)/7.0f;
}
static void test_mode(RudyLFM3AttentionKind kind,
                      uint32_t cap,uint32_t steps) {
    const RudyLFM3AttentionConfig cfg={
        4u,2u,8u,cap,kind==RUDY_LFM3_ATTENTION_SWA?cap:0u,
        kind,kind==RUDY_LFM3_ATTENTION_SWA?10000.f:1000000.f
    };
    RudyLFM3AttentionState base32={0},online32={0};
    RudyLFM3AttentionState base16={0},online16={0};
    assert(rudy_lfm3_attention_state_init(&base32,&cfg,4u*1024u*1024u));
    assert(rudy_lfm3_attention_state_init(&online32,&cfg,4u*1024u*1024u));
    assert(rudy_lfm3_attention_state_init_paged_fp16(
        &base16,&cfg,4u*1024u*1024u));
    assert(rudy_lfm3_attention_state_init_paged_fp16(
        &online16,&cfg,4u*1024u*1024u));
    assert(rudy_lfm3_attention_set_streaming(&online32,true));
    assert(rudy_lfm3_attention_set_streaming(&online16,true));
    assert(!base32.experimental_streaming);
    assert(!base16.experimental_streaming);
    double max_f32=0.0,max_f16=0.0,max_storage=0.0;
    float q[32],k[16],v[16],g[4],a[32],b[32],c[32],d[32];
    for(uint32_t t=0;t<steps;++t) {
        inputs(t,q,k,v,g);
        /* Replay exact pre-commit state for the last token and the first
         * page boundary token. The next attempted token is valid only if
         * all snapshot state was restored exactly. */
        if(t==0u || t==256u || t+1u==steps) {
            RudyLFM3AttentionCheckpoint snapshot32={0},snapshot16={0};
            assert(rudy_lfm3_attention_checkpoint(&online32,&snapshot32));
            assert(rudy_lfm3_attention_checkpoint(&online16,&snapshot16));
            assert(rudy_lfm3_attention_step(
                &online32,q,k,v,g,t,b,32u));
            assert(rudy_lfm3_attention_step(
                &online16,q,k,v,g,t,d,32u));
            assert(rudy_lfm3_attention_rollback(&online32,&snapshot32));
            assert(rudy_lfm3_attention_rollback(&online16,&snapshot16));
            assert(online32.next_position==t && online16.next_position==t);
        }
        assert(rudy_lfm3_attention_step(&base32,q,k,v,g,t,a,32u));
        assert(rudy_lfm3_attention_step(&online32,q,k,v,g,t,b,32u));
        assert(rudy_lfm3_attention_step(&base16,q,k,v,g,t,c,32u));
        assert(rudy_lfm3_attention_step(&online16,q,k,v,g,t,d,32u));
        for(size_t j=0;j<32u;++j) {
            const double f32=fabs((double)a[j]-(double)b[j]);
            const double f16=fabs((double)c[j]-(double)d[j]);
            const double store=fabs((double)a[j]-(double)c[j]);
            if(f32>max_f32) max_f32=f32;
            if(f16>max_f16) max_f16=f16;
            if(store>max_storage) max_storage=store;
            if(f32>1e-5 || f16>1e-5 || store>0.003) {
                fprintf(stderr,
                    "bad mode=%d pos=%u component=%zu f32=%g f16=%g store=%g\n",
                    (int)kind,t,j,f32,f16,store);
                assert(0);
            }
        }
        /* Mode switching must fail once a token is present. */
        if(t==0u) {
            assert(!rudy_lfm3_attention_set_streaming(&online32,false));
            assert(online32.experimental_streaming);
            assert(!rudy_lfm3_attention_set_streaming(&online16,false));
            assert(online16.experimental_streaming);
        }
    }
    assert(rudy_lfm3_attention_state_reset(&base32));
    assert(rudy_lfm3_attention_state_reset(&online32));
    assert(rudy_lfm3_attention_state_reset(&base16));
    assert(rudy_lfm3_attention_state_reset(&online16));
    assert(online32.experimental_streaming && online16.experimental_streaming);
    inputs(0,q,k,v,g);
    assert(rudy_lfm3_attention_step(&base32,q,k,v,g,0,a,32u));
    assert(rudy_lfm3_attention_step(&online32,q,k,v,g,0,b,32u));
    assert(rudy_lfm3_attention_step(&base16,q,k,v,g,0,c,32u));
    assert(rudy_lfm3_attention_step(&online16,q,k,v,g,0,d,32u));
    for(size_t j=0;j<32u;++j) {
        assert(fabs((double)a[j]-(double)b[j])<1e-5);
        assert(fabs((double)c[j]-(double)d[j])<1e-5);
    }
    rudy_lfm3_attention_state_free(&base32);
    rudy_lfm3_attention_state_free(&online32);
    rudy_lfm3_attention_state_free(&base16);
    rudy_lfm3_attention_state_free(&online16);
    printf("[PASS] R8-E18 %s %u steps online F32_delta=%.9g "
           "FP16_delta=%.9g storage_delta=%.9g\n",
           kind==RUDY_LFM3_ATTENTION_GLOBAL?"GLOBAL":"SWA",
           steps,max_f32,max_f16,max_storage);
}
int main(void) {
    test_mode(RUDY_LFM3_ATTENTION_GLOBAL,48u,48u);
    test_mode(RUDY_LFM3_ATTENTION_GLOBAL,320u,300u);
    test_mode(RUDY_LFM3_ATTENTION_GLOBAL,1024u,1024u);
    test_mode(RUDY_LFM3_ATTENTION_SWA,4u,270u);
    return 0;
}
