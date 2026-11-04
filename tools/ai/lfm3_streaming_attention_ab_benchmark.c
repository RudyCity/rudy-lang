#ifdef NDEBUG
#error "Streaming A/B experiment needs assertions"
#endif
#include "rudy/ai/native/lfm3_attention.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <time.h>

/* Unlike the exact causal-parity test this measures the entire 16-head
 * single-attention-layer sequence. Not a full GGUF model / Instabox benchmark.
 * Two builds per mode use the SAME deterministic operands and cache layout. */
static void tensors(unsigned t,float* q,float* k,float* v,float* g) {
    for(unsigned i=0;i<2048u;++i)
        q[i]=((int)((i*7u+t*13u)%97u)-48)/93.f;
    for(unsigned i=0;i<512u;++i) {
        k[i]=((int)((i*11u+t*17u)%89u)-44)/61.f;
        v[i]=((int)((i*5u+t*19u)%83u)-41)/67.f;
    }
    for(unsigned i=0;i<16u;++i)
        g[i]=((int)((i*3u+t)%13u)-6)/7.f;
}
static double sequence(bool streaming,unsigned count,double* checksum) {
    const RudyLFM3AttentionConfig cfg={
        16u,4u,128u,512u,0u,RUDY_LFM3_ATTENTION_GLOBAL,1000000.f
    };
    RudyLFM3AttentionState s={0};
    assert(rudy_lfm3_attention_state_init_paged_fp16(
        &s,&cfg,8u*1024u*1024u));
    assert(rudy_lfm3_attention_set_streaming(&s,streaming));
    float q[2048],k[512],v[512],g[16],out[2048];
    *checksum=0.0;
    const clock_t start=clock();
    for(unsigned t=0;t<count;++t) {
        tensors(t,q,k,v,g);
        assert(rudy_lfm3_attention_step(&s,q,k,v,g,t,out,2048u));
        for(unsigned j=0;j<2048u;++j)
            *checksum+=(double)out[j]*
                ((j%7u)==0u?1.0:0.125);
    }
    const double seconds=(double)(clock()-start)/CLOCKS_PER_SEC;
    rudy_lfm3_attention_state_free(&s);
    return seconds;
}
int main(void) {
    for(unsigned repeat=0;repeat<3u;++repeat) {
        double baseline_checksum=0.0,streaming_checksum=0.0;
        const double old=sequence(false,384u,&baseline_checksum);
        const double now=sequence(true,384u,&streaming_checksum);
        const double delta=fabs(baseline_checksum-streaming_checksum);
        if(delta>0.001) {
            fprintf(stderr,"attention checksum changed: delta=%.9g\n",delta);
            return 1;
        }
        printf("run=%u context=384 original_cpu_ms=%.3f "
               "streaming_cpu_ms=%.3f ratio=%.3f "
               "checksum_delta=%.9g\n",
               repeat,old*1000.0,now*1000.0,
               now>0.0?old/now:0.0,delta);
    }
    puts("[PASS] streaming softmax real-geometry native attention A/B");
    return 0;
}
