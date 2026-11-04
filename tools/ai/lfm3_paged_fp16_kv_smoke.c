#ifdef NDEBUG
#error "Paged FP16 KV tests require assertions"
#endif
#include "rudy/ai/native/lfm3_kv_fp16.h"
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
static void run_global(void) {
    const RudyLFM3AttentionConfig cfg={
        16u,4u,128u,262144u,0u,RUDY_LFM3_ATTENTION_GLOBAL,1000000.f
    };
    RudyLFM3PagedFp16KVCache limited={0};
    /* 1024 pointer slots, plus one half-KV page; 2nd page must fail. */
    const size_t table=(262144u/256u)*sizeof(void*);
    const size_t page=sizeof(void*)*6u+256u*(512u*4u+8u);
    assert(rudy_lfm3_paged_fp16_kv_init(&limited,&cfg,table+page+128u));
    assert(rudy_lfm3_paged_fp16_kv_allocated_bytes(&limited)==table);
    float k[512],v[512],read_k[512],read_v[512];
    for(unsigned j=0;j<512u;++j) {
        k[j]=((int)(j%17u)-8)/16.0f;
        v[j]=((int)(j%13u)-6)/16.0f;
    }
    for(uint64_t t=0;t<256u;++t)
        assert(rudy_lfm3_paged_fp16_kv_append(&limited,t,k,v));
    assert(limited.cached_tokens==256u);
    const size_t first=rudy_lfm3_paged_fp16_kv_allocated_bytes(&limited);
    assert(first>table && first<table+1u*1024u*1024u);
    assert(!rudy_lfm3_paged_fp16_kv_append(&limited,256u,k,v));
    assert(limited.next_position==256u && limited.cached_tokens==256u);
    assert(rudy_lfm3_paged_fp16_kv_allocated_bytes(&limited)==first);
    assert(rudy_lfm3_paged_fp16_kv_read(&limited,255u,read_k,read_v,512u));
    assert(memcmp(read_k,k,sizeof(k))==0);
    assert(memcmp(read_v,v,sizeof(v))==0);
    assert(rudy_lfm3_paged_fp16_kv_reset(&limited));
    assert(rudy_lfm3_paged_fp16_kv_allocated_bytes(&limited)==table);
    assert(!rudy_lfm3_paged_fp16_kv_read(&limited,0u,read_k,read_v,512u));
    assert(rudy_lfm3_paged_fp16_kv_append(&limited,0u,k,v));
    rudy_lfm3_paged_fp16_kv_free(&limited);

    RudyLFM3PagedFp16KVCache generous={0};
    assert(rudy_lfm3_paged_fp16_kv_init(&generous,&cfg,8u*1024u*1024u));
    for(uint64_t t=0;t<514u;++t)
        assert(rudy_lfm3_paged_fp16_kv_append(&generous,t,k,v));
    assert(generous.cached_tokens==514u);
    assert(rudy_lfm3_paged_fp16_kv_read(&generous,513u,read_k,read_v,512u));
    assert(memcmp(read_v,v,sizeof(v))==0);
    const size_t pages=rudy_lfm3_paged_fp16_kv_allocated_bytes(&generous);
    assert(pages>table && pages<2u*1024u*1024u);
    rudy_lfm3_paged_fp16_kv_free(&generous);
    printf("[PASS] 256K global FP16 paged cache: 1/2/3 page, budget, rollback and lazy RSS admission\n");
}
static void run_swa(void) {
    const RudyLFM3AttentionConfig cfg={
        4u,2u,8u,4u,4u,RUDY_LFM3_ATTENTION_SWA,10000.f
    };
    RudyLFM3PagedFp16KVCache s={0};
    assert(rudy_lfm3_paged_fp16_kv_init(&s,&cfg,4096u));
    float k[16]={0},v[16]={0},rk[16]={0},rv[16]={0};
    for(unsigned t=0;t<260u;++t) {
        for(unsigned j=0;j<16u;++j) {
            k[j]=((int)(j+t%7u)-10)/16.f;
            v[j]=((int)(j+t%5u)-8)/16.f;
        }
        assert(rudy_lfm3_paged_fp16_kv_append(&s,t,k,v));
        assert(rudy_lfm3_paged_fp16_kv_read(&s,t,rk,rv,16u));
        assert(memcmp(rk,k,sizeof(k))==0);
        assert(memcmp(rv,v,sizeof(v))==0);
    }
    assert(s.cached_tokens==4u && s.next_position==260u);
    assert(!rudy_lfm3_paged_fp16_kv_read(&s,255u,rk,rv,16u));
    assert(rudy_lfm3_paged_fp16_kv_read(&s,256u,rk,rv,16u));
    assert(rudy_lfm3_paged_fp16_kv_reset(&s));
    assert(s.cached_tokens==0 && s.next_position==0);
    assert(rudy_lfm3_paged_fp16_kv_allocated_bytes(&s)==sizeof(void*));
    rudy_lfm3_paged_fp16_kv_free(&s);
    puts("[PASS] FP16 paged sliding-window wrap 260 tokens, reset and eviction");
}
int main(void) {
    run_global();
    run_swa();
    puts("Rudy LFM3 experimental paged FP16 KV: PASS");
    return 0;
}
