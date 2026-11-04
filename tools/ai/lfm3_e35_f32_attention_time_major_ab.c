/* E35 deterministic full-dimension native Rudy LFM3 F32 GQA long-history
 * benchmark and exact (bitwise) per-step output oracle. Artificial K/V is
 * populated deterministically. This is NOT an end-to-end GGUF speed claim.
 * gcc -std=c11 -O2 -Wall -Wextra -Werror -Iinclude
 *   tools/ai/lfm3_e35_f32_attention_time_major_ab.c
 *   src/ai/native/lfm3_attention.c src/ai/native/lfm3_kv_fp16.c
 *   -lm -o /tmp/rudy-e35-attn-ab
 */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#ifdef NDEBUG
#error "E35 test requires assertions even in optimized builds"
#endif
#include "rudy/ai/native/lfm3_attention.h"
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#if defined(__linux__)
#include <unistd.h>
#endif

static double now_ms(void) {
    struct timespec t;
    assert(clock_gettime(CLOCK_MONOTONIC,&t)==0);
    return (double)t.tv_sec*1000.0+(double)t.tv_nsec*1e-6;
}
static long current_rss_kib(void) {
#if defined(__linux__)
    FILE* f=fopen("/proc/self/statm","r");
    if(!f)return -1;
    unsigned long long pages=0,rss=0;
    const int ok=fscanf(f,"%llu %llu",&pages,&rss);
    fclose(f);
    const long page_bytes=sysconf(_SC_PAGESIZE);
    if(ok!=2 || page_bytes<=0)return -1;
    return (long)(rss*(unsigned long long)page_bytes/1024u);
#else
    return -1;
#endif
}
static void run_case(unsigned past,bool swa) {
    const uint32_t cap=swa?256u:past+1u;
    const RudyLFM3AttentionConfig c={
        16u,4u,128u,cap,swa?256u:0u,
        swa?RUDY_LFM3_ATTENTION_SWA:RUDY_LFM3_ATTENTION_GLOBAL,
        swa?10000.f:1000000.f
    };
    const uint64_t current=swa?(uint64_t)past+4u:(uint64_t)past;
    RudyLFM3AttentionState s={0};
    const size_t capacity_bytes=(size_t)cap*512u*2u*4u+
                                (size_t)cap*sizeof(uint64_t);
    assert(rudy_lfm3_attention_state_init(&s,&c,capacity_bytes));
    const uint64_t first=current-past;
    for(unsigned t=0;t<past;++t) {
        const uint64_t pos=first+t;
        const size_t slot=(size_t)(pos%cap);
        s.positions[slot]=pos;
        for(unsigned i=0;i<512u;++i) {
            s.key_cache[slot*512u+i]=
                (float)((int)(((uint64_t)i*17u+(uint64_t)t*3u)%41u)-20)/512.0f;
            s.value_cache[slot*512u+i]=
                (float)((int)(((uint64_t)i*7u+(uint64_t)t*11u)%47u)-23)/256.0f;
        }
    }
    s.next_position=current;
    s.cached_tokens=past;
    float q[2048],k[512],v[512],g[16],expected[2048],result[2048];
    for(unsigned i=0;i<2048;++i)
        q[i]=(float)((int)(i%31u)-15)/512.f;
    for(unsigned i=0;i<512;++i) {
        k[i]=(float)((int)(i%29u)-14)/512.f;
        v[i]=(float)((int)(i%13u)-6)/128.f;
    }
    for(unsigned i=0;i<16;++i)
        g[i]=(float)((int)i-8)/16.f;
    float saved_key[512],saved_value[512];
    const size_t current_slot=(size_t)(current%cap);
    const uint64_t saved_position=s.positions[current_slot];
    memcpy(saved_key,s.key_cache+current_slot*512u,sizeof(saved_key));
    memcpy(saved_value,s.value_cache+current_slot*512u,sizeof(saved_value));
    const long rss_before=current_rss_kib();
    double ms[2]={0};
    for(unsigned trial=0;trial<8u;++trial) {
        /* ABBA BAAB: equal trial counts and alternating within warm host. */
        static const unsigned order[]={0,1,1,0,1,0,0,1};
        const unsigned mode=order[trial];
        assert(setenv("RUDY_LFM3_EXPERIMENTAL_F32_TIME_MAJOR",
                      mode?"1":"0",1)==0);
        s.next_position=current;
        s.cached_tokens=past;
        s.positions[current_slot]=saved_position;
        memcpy(s.key_cache+current_slot*512u,saved_key,sizeof(saved_key));
        memcpy(s.value_cache+current_slot*512u,saved_value,sizeof(saved_value));
        for(unsigned i=0;i<2048u;++i)result[i]=77777.f;
        const double start=now_ms();
        assert(rudy_lfm3_attention_step(
            &s,q,k,v,g,current,result,2048u));
        const double elapsed=now_ms()-start;
        if(trial==0) memcpy(expected,result,sizeof(result));
        else {
            if(memcmp(expected,result,sizeof(result))!=0) {
                fprintf(stderr,"E35 FAIL parity past=%u mode=%u trial=%u\n",
                        past,mode,trial);
                abort();
            }
        }
        ms[mode]+=elapsed;
        assert(s.next_position==current+1u);
        assert(s.cached_tokens==past+(swa?0u:1u));
    }
    /* Late corrupted cache position: neither branch may publish a partial
     * attention output nor advance causal state on failure. */
    s.next_position=current;
    s.cached_tokens=past;
    s.positions[current_slot]=saved_position;
    memcpy(s.key_cache+current_slot*512u,saved_key,sizeof(saved_key));
    memcpy(s.value_cache+current_slot*512u,saved_value,sizeof(saved_value));
    const size_t last_slot=(size_t)((current-1u)%cap);
    const uint64_t old_position=s.positions[last_slot];
    s.positions[last_slot]=current+100u;
    assert(setenv("RUDY_LFM3_EXPERIMENTAL_F32_TIME_MAJOR","1",1)==0);
    for(unsigned i=0;i<2048u;++i)result[i]=77777.f;
    assert(!rudy_lfm3_attention_step(
        &s,q,k,v,g,current,result,2048u));
    for(unsigned i=0;i<2048u;++i)assert(result[i]==77777.f);
    assert(s.next_position==current && s.cached_tokens==past);
    s.positions[last_slot]=old_position;
    assert(unsetenv("RUDY_LFM3_EXPERIMENTAL_F32_TIME_MAJOR")==0);
    const long rss_after=current_rss_kib();
    printf("[E35_F32_ATTENTION] kind=%s past=%u capacity=%u "
           "cache_virtual_bytes=%zu rss_before_kib=%ld rss_after_kib=%ld "
           "old_mean_ms=%.5f time_major_mean_ms=%.5f ratio=%.3f "
           "eight_runs_exact=YES\n",
           swa?"SWA":"GLOBAL",past,cap,capacity_bytes,
           rss_before,rss_after,ms[0]/4.0,ms[1]/4.0,
           ms[1]>0.0?ms[0]/ms[1]:0.0);
    rudy_lfm3_attention_state_free(&s);
}
int main(void) {
    for(unsigned p=128u;p<=8192u;p*=4u)
        run_case(p,false);
    run_case(256u,true);
    puts("PASS E35 native GQA time-major exact parity across long GLOBAL and wrapped SWA");
    return 0;
}
