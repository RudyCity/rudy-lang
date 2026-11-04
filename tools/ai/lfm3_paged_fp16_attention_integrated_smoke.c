#ifdef NDEBUG
#error "LFM3 FP16 integrated safety test must enable assert"
#endif
#include "rudy/ai/native/lfm3_attention.h"
#include "rudy/ai/native/lfm3_kv_fp16.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

static void vectors(unsigned t,float* q,float* k,float* v,float* gates) {
    for(unsigned i=0;i<32u;++i)
        q[i]=((int)((i*7u+t*3u)%37u)-18)/64.f;
    for(unsigned i=0;i<16u;++i) {
        k[i]=((int)((i*5u+t*2u)%29u)-14)/64.f;
        v[i]=((int)((i*3u+t*7u)%31u)-15)/64.f;
    }
    for(unsigned i=0;i<4u;++i)
        gates[i]=((int)(i+t%4u)-3)/8.f;
}
static void one_mode(RudyLFM3AttentionKind mode,
                     uint32_t cap,uint32_t n) {
    const RudyLFM3AttentionConfig cfg={
        4u,2u,8u,cap,
        mode==RUDY_LFM3_ATTENTION_SWA?cap:0u,
        mode,mode==RUDY_LFM3_ATTENTION_SWA?10000.f:1000000.f
    };
    RudyLFM3AttentionState full={0},half={0};
    assert(rudy_lfm3_attention_state_init(&full,&cfg,65536u));
    assert(rudy_lfm3_attention_state_init_paged_fp16(&half,&cfg,65536u));
    assert(half.paged_fp16 && !half.key_cache && !half.positions);
    float q[32],k[16],v[16],gate[4],a[32],b[32];
    double largest=0.0;
    for(uint32_t t=0;t<n;++t) {
        vectors(t,q,k,v,gate);
        if(t==0u || t==n-1u) {
            RudyLFM3AttentionCheckpoint snap={0};
            assert(rudy_lfm3_attention_checkpoint(&half,&snap));
            assert(rudy_lfm3_attention_step(
                &half,q,k,v,gate,t,b,32u));
            assert(rudy_lfm3_attention_rollback(&half,&snap));
            assert(half.next_position==t);
            assert(half.cached_tokens==(t<cap?t:cap));
        }
        assert(rudy_lfm3_attention_step(&full,q,k,v,gate,t,a,32u));
        assert(rudy_lfm3_attention_step(&half,q,k,v,gate,t,b,32u));
        for(unsigned j=0;j<32u;++j) {
            const double delta=fabs((double)a[j]-(double)b[j]);
            if(delta>largest) largest=delta;
        }
        assert(largest<0.002);
    }
    assert(rudy_lfm3_attention_state_reset(&full));
    assert(rudy_lfm3_attention_state_reset(&half));
    vectors(0u,q,k,v,gate);
    assert(rudy_lfm3_attention_step(&full,q,k,v,gate,0u,a,32u));
    assert(rudy_lfm3_attention_step(&half,q,k,v,gate,0u,b,32u));
    assert(memcmp(a,b,sizeof(a))==0);
    rudy_lfm3_attention_state_free(&half);
    rudy_lfm3_attention_state_free(&full);
    printf("[PASS] paged FP16 integrated %s %u tokens, rollback/reset "
           "max_abs_output_delta=%.9g\n",
           mode==RUDY_LFM3_ATTENTION_SWA?"SWA":"GLOBAL",n,largest);
}
int main(void) {
    one_mode(RUDY_LFM3_ATTENTION_GLOBAL,48u,48u);
    /* Cross the lazy-page boundary at absolute token 256, using the real
     * integrated attention read-head path (not the storage unit test). */
    one_mode(RUDY_LFM3_ATTENTION_GLOBAL,300u,260u);
    one_mode(RUDY_LFM3_ATTENTION_SWA,4u,258u);
    return 0;
}
