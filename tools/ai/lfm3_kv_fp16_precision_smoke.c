#ifdef NDEBUG
#error "FP16 KV safety tests require assertions enabled"
#endif
#include "rudy/ai/native/lfm3_kv_fp16.h"
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static void precision(void) {
    struct Check { float f; uint16_t h; } cases[]={
        {0.f,0x0000u},{-0.f,0x8000u},{1.f,0x3c00u},
        {-2.f,0xc000u},{65504.f,0x7bffu},
        {0x1p-14f,0x0400u},{0x1p-24f,0x0001u},
        {0x1p-25f,0x0000u},{0x1.8p-24f,0x0002u},
        {1.f+0x1p-11f,0x3c00u},
        {1.f+3.f*0x1p-11f,0x3c02u}
    };
    for(size_t i=0;i<sizeof(cases)/sizeof(cases[0]);++i) {
        uint16_t out=999u;
        assert(rudy_lfm3_fp16_from_f32(cases[i].f,&out));
        if(out!=cases[i].h) {
            fprintf(stderr,"case=%zu: expected=%04x got=%04x\n",
                    i,(unsigned)cases[i].h,(unsigned)out);
            assert(0);
        }
        const float restored=rudy_lfm3_fp16_to_f32(out);
        assert(isfinite(restored));
        if(cases[i].h==0x8000u) assert(signbit(restored));
    }
    uint16_t sentry=0xdead;
    assert(!rudy_lfm3_fp16_from_f32(NAN,&sentry) && sentry==0xdead);
    assert(!rudy_lfm3_fp16_from_f32(INFINITY,&sentry) && sentry==0xdead);
    assert(!rudy_lfm3_fp16_from_f32(65520.f,&sentry) && sentry==0xdead);
    assert(!rudy_lfm3_fp16_from_f32(-INFINITY,&sentry) && sentry==0xdead);
    /* Decode every positive finite binary16 bit pattern, then re-encode
     * to prove bit-exact identity including all subnormals. */
    for(uint32_t h=0;h<0x7c00u;++h) {
        const float f=rudy_lfm3_fp16_to_f32((uint16_t)h);
        uint16_t roundtrip=0xffff;
        assert(rudy_lfm3_fp16_from_f32(f,&roundtrip));
        assert(roundtrip==(uint16_t)h);
        assert(rudy_lfm3_fp16_from_f32(-f,&roundtrip));
        assert(roundtrip==(uint16_t)(h|0x8000u));
    }
    puts("[PASS] binary16 RNE thresholds, 63488 finite +/- bit patterns");
}
static void store_and_reset(RudyLFM3AttentionKind kind) {
    const uint32_t cap=kind==RUDY_LFM3_ATTENTION_SWA?4u:12u;
    const RudyLFM3AttentionConfig cfg={
        4u,2u,8u,cap,kind==RUDY_LFM3_ATTENTION_SWA?4u:0u,
        kind,kind==RUDY_LFM3_ATTENTION_SWA?10000.f:1000000.f
    };
    size_t bytes=0;
    assert(rudy_lfm3_fp16_kv_required_bytes(&cfg,&bytes));
    assert(bytes==(size_t)cap*(16u*2u*sizeof(uint16_t)+sizeof(uint64_t)));
    RudyLFM3Fp16KVCache cache={0};
    assert(!rudy_lfm3_fp16_kv_init(&cache,&cfg,bytes-1u));
    assert(!cache.magic && !cache.keys);
    assert(rudy_lfm3_fp16_kv_init(&cache,&cfg,bytes));
    assert(!rudy_lfm3_fp16_kv_init(&cache,&cfg,bytes));
    float k[16],v[16],ak[16],av[16];
    uint16_t raw_k[16];
    for(unsigned t=0;t<(kind==RUDY_LFM3_ATTENTION_SWA?9u:7u);++t) {
        for(unsigned j=0;j<16;++j) {
            k[j]=((int)(j+t%7)-10)/32.0f;
            v[j]=((int)(j*2+t%5)-15)/32.0f;
            assert(rudy_lfm3_fp16_from_f32(k[j],&raw_k[j]));
        }
        const size_t count=cache.cached_tokens;
        k[1]=INFINITY;
        assert(!rudy_lfm3_fp16_kv_append(&cache,t,k,v));
        assert(cache.cached_tokens==count && cache.next_position==t);
        k[1]=((int)(1+t%7)-10)/32.0f;
        assert(rudy_lfm3_fp16_kv_append(&cache,t,k,v));
        assert(rudy_lfm3_fp16_kv_read(&cache,t,ak,av,16u));
        for(unsigned j=0;j<16;++j) {
            assert(ak[j]==k[j] && av[j]==v[j]); /* exact halves */
        }
        assert(!rudy_lfm3_fp16_kv_read(&cache,t,ak,av,15u));
        if (t>0) {
            assert(!rudy_lfm3_fp16_kv_append(&cache,t,k,v));
            assert(cache.next_position==t+1u);
        }
    }
    if(kind==RUDY_LFM3_ATTENTION_SWA) {
        assert(cache.cached_tokens==4u && cache.next_position==9u);
        assert(!rudy_lfm3_fp16_kv_read(&cache,4u,ak,av,16u));
        assert(rudy_lfm3_fp16_kv_read(&cache,5u,ak,av,16u));
    }
    cache.positions[(cache.next_position-1u)%cap]=UINT64_MAX;
    const uint64_t previous=cache.next_position;
    assert(!rudy_lfm3_fp16_kv_reset(&cache));
    assert(cache.next_position==previous);
    cache.positions[(cache.next_position-1u)%cap]=previous-1u;
    assert(rudy_lfm3_fp16_kv_reset(&cache));
    assert(cache.cached_tokens==0 && cache.next_position==0);
    for(size_t j=0;j<(size_t)cap*16u;++j) {
        assert(cache.keys[j]==0u && cache.values[j]==0u);
    }
    for(size_t j=0;j<cap;++j) assert(cache.positions[j]==0u);
    for(unsigned j=0;j<16;++j) k[j]=v[j]=(float)j/64.f;
    assert(rudy_lfm3_fp16_kv_append(&cache,0,k,v));
    assert(rudy_lfm3_fp16_kv_read(&cache,0,ak,av,16u));
    for(unsigned j=0;j<16;++j) assert(ak[j]==k[j] && av[j]==v[j]);
    rudy_lfm3_fp16_kv_free(&cache);
    assert(!cache.keys && !cache.values && !cache.positions && !cache.magic);
    printf("[PASS] FP16 %s cache transactional append/read/reset/replay\n",
           kind==RUDY_LFM3_ATTENTION_SWA?"SWA wrap":"global");
}
static void full_size(void) {
    const RudyLFM3AttentionConfig global={
        16u,4u,128u,262144u,0u,
        RUDY_LFM3_ATTENTION_GLOBAL,1000000.f
    };
    const RudyLFM3AttentionConfig swa={
        16u,4u,128u,256u,256u,
        RUDY_LFM3_ATTENTION_SWA,10000.f
    };
    size_t large=0,window=0;
    assert(rudy_lfm3_fp16_kv_required_bytes(&global,&large));
    assert(rudy_lfm3_fp16_kv_required_bytes(&swa,&window));
    assert(large==UINT64_C(538968064));
    assert(window==UINT64_C(526336));
    printf("256K FP16 six-global five-SWA payload=%llu bytes (before conv)\n",
           (unsigned long long)(6ull*large+5ull*window));
    RudyLFM3Fp16KVCache denied={0};
    assert(!rudy_lfm3_fp16_kv_init(&denied,&global,large-1u));
    assert(denied.magic==0u);
}
int main(void) {
    precision();
    store_and_reset(RUDY_LFM3_ATTENTION_GLOBAL);
    store_and_reset(RUDY_LFM3_ATTENTION_SWA);
    full_size();
    puts("Rudy LFM3 standalone experimental FP16 KV: PASS");
    return 0;
}
