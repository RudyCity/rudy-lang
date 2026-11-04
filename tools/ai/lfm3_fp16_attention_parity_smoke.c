#ifdef NDEBUG
#error "FP16 attention simulation requires active assertions"
#endif
/* Numerical quality gate: run the original F32 attention twice; after each
 * successful candidate step, round the *past KV* in one session through the
 * experimental FP16 cache and read it back to the attention F32 slots.
 * This is an FP16 storage simulation, NOT reduced-RAM native model serving.
 */
#include "rudy/ai/native/lfm3_attention.h"
#include "rudy/ai/native/lfm3_kv_fp16.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void vectors(unsigned t,float* q,float* k,float* v,float* gate) {
    for(unsigned j=0;j<32u;++j)
        q[j]=((int)((j*7u+t*5u)%53u)-26)/128.f;
    for(unsigned j=0;j<16u;++j) {
        k[j]=((int)((j*3u+t*11u)%47u)-23)/128.f;
        v[j]=((int)((j*13u+t*17u)%67u)-33)/128.f;
    }
    for(unsigned j=0;j<4u;++j)
        gate[j]=((int)((j*3u+t)%9u)-4)/8.f;
}
static void test(RudyLFM3AttentionKind mode) {
    const uint32_t capacity=mode==RUDY_LFM3_ATTENTION_SWA?4u:48u;
    const uint32_t steps=mode==RUDY_LFM3_ATTENTION_SWA?260u:48u;
    const RudyLFM3AttentionConfig cfg={
        4u,2u,8u,capacity,
        mode==RUDY_LFM3_ATTENTION_SWA?capacity:0u,
        mode,mode==RUDY_LFM3_ATTENTION_SWA?10000.f:1000000.f
    };
    RudyLFM3AttentionState exact={0},simulated={0};
    RudyLFM3Fp16KVCache half={0};
    size_t mem=0;
    assert(rudy_lfm3_fp16_kv_required_bytes(&cfg,&mem));
    assert(rudy_lfm3_attention_state_init(&exact,&cfg,10000u));
    assert(rudy_lfm3_attention_state_init(&simulated,&cfg,10000u));
    assert(rudy_lfm3_fp16_kv_init(&half,&cfg,mem));
    double max_delta=0.0;
    float q[32],k[16],v[16],gate[4],x[32],y[32];
    float restored_k[16],restored_v[16];
    for(unsigned t=0;t<steps;++t) {
        vectors(t,q,k,v,gate);
        assert(rudy_lfm3_attention_step(&exact,q,k,v,gate,t,x,32u));
        assert(rudy_lfm3_attention_step(&simulated,q,k,v,gate,t,y,32u));
        const size_t slot=(size_t)(t%capacity);
        assert(rudy_lfm3_fp16_kv_append(
            &half,t,simulated.key_cache+slot*16u,
            simulated.value_cache+slot*16u));
        assert(rudy_lfm3_fp16_kv_read(&half,t,restored_k,restored_v,16u));
        memcpy(simulated.key_cache+slot*16u,restored_k,sizeof(restored_k));
        memcpy(simulated.value_cache+slot*16u,restored_v,sizeof(restored_v));
        for(unsigned j=0;j<32u;++j) {
            const double diff=fabs((double)x[j]-(double)y[j]);
            if(diff>max_delta) max_delta=diff;
        }
    }
    if(max_delta>0.002) {
        fprintf(stderr,"FP16 past KV quality delta too high %.9g\n",max_delta);
        abort();
    }
    assert(rudy_lfm3_fp16_kv_reset(&half));
    assert(rudy_lfm3_attention_state_reset(&simulated));
    assert(rudy_lfm3_attention_state_reset(&exact));
    vectors(0,q,k,v,gate);
    assert(rudy_lfm3_attention_step(&exact,q,k,v,gate,0,x,32u));
    assert(rudy_lfm3_attention_step(&simulated,q,k,v,gate,0,y,32u));
    assert(memcmp(x,y,sizeof(x))==0);
    rudy_lfm3_fp16_kv_free(&half);
    rudy_lfm3_attention_state_free(&simulated);
    rudy_lfm3_attention_state_free(&exact);
    printf("[PASS] mode=%s %u steps past-KV FP16 simulator max_abs_delta=%.9g\n",
           mode==RUDY_LFM3_ATTENTION_SWA?"SWA":"GLOBAL",
           steps,max_delta);
}
int main(void) {
    test(RUDY_LFM3_ATTENTION_GLOBAL);
    test(RUDY_LFM3_ATTENTION_SWA);
    return 0;
}
