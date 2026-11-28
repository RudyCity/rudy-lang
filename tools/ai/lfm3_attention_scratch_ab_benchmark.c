#ifdef NDEBUG
#error "Attention scratch A/B must have active asserts"
#endif
/* Build two identical binaries (one with
 * -DRUDY_LFM3_ATTN_FORCE_HEAP_SCORES).  No fabricated speedups; times are
 * wall clock on the development Linux/WSL host, not container certification.
 */
#include "rudy/ai/native/lfm3_attention.h"
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <time.h>
#include <stdlib.h>

/* GCC/ELF-only linker malloc wrapper: link with
 * -Wl,--wrap=malloc -Wl,--wrap=free. The counters exclude setup and
 * explicit teardown and therefore directly verify per-step allocation. */
#ifdef __linux__
static size_t g_malloc_calls=0, g_free_calls=0;
void* __real_malloc(size_t n);
void __real_free(void* p);
void* __wrap_malloc(size_t n) {
    ++g_malloc_calls;
    return __real_malloc(n);
}
void __wrap_free(void* p) {
    ++g_free_calls;
    __real_free(p);
}
#endif

static double ticks(void) { return (double)clock()/(double)CLOCKS_PER_SEC; }
static void trial(const RudyLFM3AttentionConfig* cfg,
                  unsigned iterations,const char* name) {
    RudyLFM3AttentionState state={0};
    assert(rudy_lfm3_attention_state_init(&state,cfg,16u*1024u*1024u));
    float q[32],k[16],v[16],gate[4],out[32];
    for(size_t i=0;i<32u;++i) q[i]=(float)((int)(i%17u)-8)/16.0f;
    for(size_t i=0;i<16u;++i) {
        k[i]=(float)((int)(i%13u)-6)/16.0f;
        v[i]=(float)((int)(i%11u)-5)/16.0f;
    }
    for(size_t i=0;i<4u;++i) gate[i]=(float)((int)i-2)/4.0f;
    for(unsigned j=0;j<128u;++j) {
        assert(rudy_lfm3_attention_step(&state,q,k,v,gate,0,out,32u));
        assert(rudy_lfm3_attention_state_reset(&state));
    }
#ifdef __linux__
    const size_t allocations_before=g_malloc_calls;
    const size_t frees_before=g_free_calls;
#endif
    const double start=ticks();
    double checksum=0.0;
    for(unsigned i=0;i<iterations;++i) {
        assert(rudy_lfm3_attention_step(&state,q,k,v,gate,0,out,32u));
        checksum+=(double)out[0];
        assert(rudy_lfm3_attention_state_reset(&state));
    }
    const double elapsed=ticks()-start;
    printf("%s iterations=%u cpu_ms=%.3f cpu_us_per_step=%.4f checksum=%.9g",
        name,iterations,elapsed*1000.0,
        elapsed*1000000.0/iterations,checksum);
#ifdef __linux__
    printf(" malloc_calls=%zu free_calls=%zu",
           g_malloc_calls-allocations_before,
           g_free_calls-frees_before);
#endif
    printf("\n");
    rudy_lfm3_attention_state_free(&state);
}
int main(void){
    const RudyLFM3AttentionConfig global={
        4u,2u,8u,64u,0u,RUDY_LFM3_ATTENTION_GLOBAL,1000000.f
    };
    const RudyLFM3AttentionConfig swa={
        4u,2u,8u,256u,256u,RUDY_LFM3_ATTENTION_SWA,10000.f
    };
    trial(&global,25000u,"global-short");
    trial(&swa,25000u,"swa-short");
    return 0;
}
