/* Rudy LFM3 E35: Linux-only 256K logical KV F32 virtual vs paged FP16
 * physical RSS, admission + reset/free safety. NOT 256K actual inference
 * quality or 8GB production certification; one attention layer only.
 */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#ifdef NDEBUG
#error "E35 RSS probe requires assertions"
#endif
#include "rudy/ai/native/lfm3_attention.h"
#include "rudy/ai/native/lfm3_kv_fp16.h"
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static long mem_kib(const char* label) {
    FILE* f=fopen("/proc/self/status","r");
    assert(f);
    char line[256];
    long value=-1;
    while(fgets(line,sizeof(line),f)) {
        char key[64];
        long next;
        if(sscanf(line,"%63[^:]: %ld kB",key,&next)==2 &&
           strcmp(key,label)==0) {
            value=next;
            break;
        }
    }
    fclose(f);
    assert(value>=0);
    return value;
}
int main(void) {
    const RudyLFM3AttentionConfig cfg={
        16u,4u,128u,262144u,0u,RUDY_LFM3_ATTENTION_GLOBAL,1000000.f
    };
    const size_t f32_charge=
        (size_t)cfg.capacity*cfg.kv_heads*cfg.head_dim*
        2u*sizeof(float)+(size_t)cfg.capacity*sizeof(uint64_t);
    assert(f32_charge>1024u*1024u*1024u);
    RudyLFM3AttentionState f32={0},fp16={0};
    const long baseline_rss=mem_kib("VmRSS");
    assert(rudy_lfm3_attention_state_init(&f32,&cfg,f32_charge));
    const long after_f32_init=mem_kib("VmRSS");
    const long after_f32_virtual=mem_kib("VmSize");
    /* Sparse calloc reserve must not fault 1GiB into resident RAM. */
    assert(after_f32_init-baseline_rss<32L*1024L);
    const size_t paged_budget=2u*1024u*1024u;
    assert(rudy_lfm3_attention_state_init_paged_fp16(
        &fp16,&cfg,paged_budget));
    const size_t fp16_init_charge=
        rudy_lfm3_paged_fp16_kv_allocated_bytes(fp16.paged_fp16);
    assert(fp16_init_charge<32768u);
    const long after_paged_init=mem_kib("VmRSS");
    float q[2048]={0},k[512]={0},v[512]={0},gate[16]={0};
    float output_f32[2048],output_paged[2048];
    for(unsigned i=0;i<2048u;++i)
        q[i]=(float)((int)(i%37u)-18)/512.f;
    for(unsigned i=0;i<512u;++i) {
        k[i]=(float)((int)(i%13u)-6)/512.f;
        v[i]=(float)((int)(i%23u)-11)/256.f;
    }
    assert(rudy_lfm3_attention_step(&f32,q,k,v,gate,0u,output_f32,2048u));
    assert(rudy_lfm3_attention_step(&fp16,q,k,v,gate,0u,output_paged,2048u));
    assert(memcmp(output_f32,output_paged,sizeof(output_f32))==0);
    const size_t fp16_live_charge=
        rudy_lfm3_paged_fp16_kv_allocated_bytes(fp16.paged_fp16);
    assert(fp16_live_charge>fp16_init_charge);
    assert(fp16_live_charge<paged_budget);
    const long after_first_token=mem_kib("VmRSS");
    assert(rudy_lfm3_attention_state_reset(&f32));
    assert(rudy_lfm3_attention_state_reset(&fp16));
    assert(rudy_lfm3_paged_fp16_kv_allocated_bytes(fp16.paged_fp16)==
           fp16_init_charge);
    rudy_lfm3_attention_state_free(&f32);
    rudy_lfm3_attention_state_free(&fp16);
    const long after_free=mem_kib("VmRSS");
    printf("[E35_KV_256K] one_layer=YES context_capacity=262144 "
           "f32_virtual_charge_bytes=%zu f32_init_rss_delta_kib=%ld "
           "vm_size_after_f32_init_kib=%ld "
           "fp16_initial_charged_bytes=%zu fp16_one_page_charged_bytes=%zu "
           "rss_after_paged_init_kib=%ld rss_after_token_kib=%ld "
           "rss_after_free_kib=%ld zero_token_exact=YES reset=PASS\n",
           f32_charge,after_f32_init-baseline_rss,after_f32_virtual,
           fp16_init_charge,fp16_live_charge,after_paged_init,
           after_first_token,after_free);
    puts("PASS E35 256K logical KV sparse resident memory + paged FP16 charge");
    return 0;
}
