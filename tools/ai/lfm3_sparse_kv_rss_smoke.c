/* Sparse F32 KV cache lifecycle RSS regression. Linux-only, read-only kernel
 * accounting; no model weights, no synthetic speedup claims.
 * The legacy reset/free blindly faulted every page of a large calloc KV,
 * turning a short context into hundreds of MiB RSS for a single layer. */
#include "rudy/ai/native/lfm3_attention.h"
#include <assert.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <sys/resource.h>

static long peak_kib(void) {
    struct rusage r;
    assert(getrusage(RUSAGE_SELF,&r)==0);
    return r.ru_maxrss; /* Linux: KiB */
}
int main(void) {
    RudyLFM3AttentionConfig cfg={
        16u,4u,128u,32768u,0u,RUDY_LFM3_ATTENTION_GLOBAL,1000000.0f
    };
    RudyLFM3AttentionState s={0};
    const size_t bytes=(size_t)cfg.capacity * cfg.kv_heads *
                       cfg.head_dim * (2u*sizeof(float)) +
                       (size_t)cfg.capacity * sizeof(uint64_t);
    const long before=peak_kib();
    assert(rudy_lfm3_attention_state_init(&s,&cfg,bytes));
    float q[16u*128u]={0};
    float k[4u*128u]={0};
    float v[4u*128u]={0};
    float gates[16u]={0};
    float out[16u*128u]={0};
    q[0]=0.5f; k[0]=0.75f; v[0]=1.0f;
    for (unsigned t=0;t<3u;++t) {
        assert(rudy_lfm3_attention_step(&s,q,k,v,gates,t,out,2048u));
        assert(s.next_position==(uint64_t)t+1u);
    }
    assert(s.cached_tokens==3u);
    assert(rudy_lfm3_attention_state_reset(&s));
    assert(s.next_position==0u && s.cached_tokens==0u);
    assert(s.key_cache[0]==0.0f && s.value_cache[0]==0.0f);
    assert(rudy_lfm3_attention_step(&s,q,k,v,gates,0u,out,2048u));
    rudy_lfm3_attention_state_free(&s);
    assert(s.key_cache==NULL && s.magic==0u);
    const long after=peak_kib();
    const long added=after-before;
    printf("kv_virtual_capacity_bytes=%zu peak_rss_delta_kib=%ld\n",
           bytes,added);
    /* An untouched 128-MiB virtual KV cache must not become resident simply
     * because only 1-3 tokens were used before reset/free. */
    if (added<0 || added>16L*1024L) {
        fprintf(stderr,"FAIL: sparse KV lifecycle unexpectedly committed RAM\n");
        return 1;
    }
    printf("[PASS] sparse 32K global KV capacity, scrub/reuse/free RSS bound\n");
    return 0;
}
