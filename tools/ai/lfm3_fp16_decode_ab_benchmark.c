#ifdef NDEBUG
#error "FP16 read-head correctness requires assertions enabled"
#endif
#include "rudy/ai/native/lfm3_kv_fp16.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#define TOKENS 128u
#define HEADS 16u
#define HEAD_DIM 128u
#define KV_HEADS 4u
#define REPEATS 3u
#define SAMPLE_COUNT (HEADS*HEAD_DIM)
static void measure(const RudyLFM3PagedFp16KVCache* cache,int use_head,
                    double result[SAMPLE_COUNT],double* out_seconds) {
    float k[KV_HEADS*HEAD_DIM],v[KV_HEADS*HEAD_DIM];
    float partial_k[HEAD_DIM],partial_v[HEAD_DIM];
    double accum[SAMPLE_COUNT]={0};
    double scores[TOKENS];
    const double start=clock()/(double)CLOCKS_PER_SEC;
    for(unsigned h=0;h<HEADS;++h) {
        const uint32_t kh=h/(HEADS/KV_HEADS);
        for(unsigned t=0;t<TOKENS;++t) {
            if(use_head) {
                assert(rudy_lfm3_paged_fp16_kv_read_head(cache,t,kh,
                    partial_k,NULL,HEAD_DIM));
            } else {
                assert(rudy_lfm3_paged_fp16_kv_read(cache,t,k,v,
                                                  KV_HEADS*HEAD_DIM));
                memcpy(partial_k,k+kh*HEAD_DIM,sizeof(partial_k));
            }
            double score=0.0;
            for(unsigned j=0;j<HEAD_DIM;++j)
                score+=(double)partial_k[j]*((double)(j%9u)+1.0)*0.001;
            scores[t]=1.0+score*0.1;
        }
        if(use_head) {
            for(unsigned t=0;t<TOKENS;++t) {
                assert(rudy_lfm3_paged_fp16_kv_read_head(
                    cache,t,kh,NULL,partial_v,HEAD_DIM));
                for(unsigned j=0;j<HEAD_DIM;++j)
                    accum[h*HEAD_DIM+j]+=scores[t]*(double)partial_v[j];
            }
        } else {
            for(unsigned j=0;j<HEAD_DIM;++j) {
                for(unsigned t=0;t<TOKENS;++t) {
                    assert(rudy_lfm3_paged_fp16_kv_read(
                        cache,t,k,v,KV_HEADS*HEAD_DIM));
                    accum[h*HEAD_DIM+j]+=
                        scores[t]*(double)v[kh*HEAD_DIM+j];
                }
            }
        }
    }
    const double end=clock()/(double)CLOCKS_PER_SEC;
    memcpy(result,accum,sizeof(accum));
    *out_seconds=end-start;
}
int main(void) {
    const RudyLFM3AttentionConfig cfg={
        HEADS,KV_HEADS,HEAD_DIM,TOKENS,0u,
        RUDY_LFM3_ATTENTION_GLOBAL,1000000.f};
    RudyLFM3PagedFp16KVCache cache={0};
    assert(rudy_lfm3_paged_fp16_kv_init(&cache,&cfg,2u*1024u*1024u));
    float k[KV_HEADS*HEAD_DIM],v[KV_HEADS*HEAD_DIM];
    for(unsigned t=0;t<TOKENS;++t) {
        for(unsigned j=0;j<KV_HEADS*HEAD_DIM;++j) {
            k[j]=((int)((j*11u+t*3u)%67u)-33)/128.f;
            v[j]=((int)((j*17u+t*13u)%71u)-35)/128.f;
        }
        assert(rudy_lfm3_paged_fp16_kv_append(&cache,t,k,v));
    }
    /* Validate invalid head / no requested channels are atomic. */
    float check_k[HEAD_DIM],check_v[HEAD_DIM],full_k[KV_HEADS*HEAD_DIM],
          full_v[KV_HEADS*HEAD_DIM];
    assert(rudy_lfm3_paged_fp16_kv_read(&cache,127u,full_k,full_v,512u));
    for(unsigned head=0;head<KV_HEADS;++head){
        assert(rudy_lfm3_paged_fp16_kv_read_head(
            &cache,127u,head,check_k,check_v,HEAD_DIM));
        assert(memcmp(check_k,full_k+head*HEAD_DIM,sizeof(check_k))==0);
        assert(memcmp(check_v,full_v+head*HEAD_DIM,sizeof(check_v))==0);
    }
    for(unsigned j=0;j<HEAD_DIM;++j)check_k[j]=17.f,check_v[j]=-19.f;
    assert(!rudy_lfm3_paged_fp16_kv_read_head(&cache,127u,4u,
                    check_k,check_v,HEAD_DIM));
    assert(!rudy_lfm3_paged_fp16_kv_read_head(&cache,127u,0u,
                    check_k,check_v,HEAD_DIM-1u));
    assert(!rudy_lfm3_paged_fp16_kv_read_head(&cache,127u,0u,
                    NULL,NULL,HEAD_DIM));
    assert(!rudy_lfm3_paged_fp16_kv_read_head(&cache,128u,0u,
                    check_k,check_v,HEAD_DIM));
    for(unsigned j=0;j<HEAD_DIM;++j)
        assert(check_k[j]==17.f && check_v[j]==-19.f);
    double old[SAMPLE_COUNT],next[SAMPLE_COUNT],seconds=0.0;
    for(unsigned sample=0;sample<REPEATS;++sample) {
        measure(&cache,0,old,&seconds);
        const double legacy=seconds;
        measure(&cache,1,next,&seconds);
        const double optimized=seconds;
        double err=0.0;
        for(unsigned j=0;j<SAMPLE_COUNT;++j) {
            const double delta=fabs(old[j]-next[j]);
            if(delta>err)err=delta;
        }
        if(err>1e-10) {
            fprintf(stderr,"Numerical regression %g\n",err);
            return 1;
        }
        printf("sample=%u legacy_cpu_ms=%.3f optimized_cpu_ms=%.3f "
               "ratio=%.2fx max_delta=%.3g\n",
               sample,legacy*1000.,optimized*1000.,
               optimized>0.0?legacy/optimized:0.0,err);
    }
    rudy_lfm3_paged_fp16_kv_free(&cache);
    puts("[PASS] head-only, single-pass FP16 V decoding: repeatable isolated A/B");
    return 0;
}
