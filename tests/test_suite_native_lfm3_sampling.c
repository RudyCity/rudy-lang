#include "rudy/ai/native/lfm3_sampling.h"
#include "rudy/ai/native/lfm3.h"
#include "test_suites.h"

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

static double wall_clock_ms(void) {
#ifdef _WIN32
    LARGE_INTEGER frequency, counter;
    QueryPerformanceFrequency(&frequency);
    QueryPerformanceCounter(&counter);
    return 1000.0 * (double)counter.QuadPart / (double)frequency.QuadPart;
#else
    return 1000.0 * (double)clock() / (double)CLOCKS_PER_SEC;
#endif
}

#ifdef _WIN32
#include <io.h>
#define access _access
#else
#include <unistd.h>
#endif

#include "fixtures/lfm3_full24_top1_reference.inc"

static const char* get_model_path(void) {
    const char* s = getenv("RUDY_LFM3_GGUF_PATH");
    if (!s || !s[0]) s=getenv("LFM3_GGUF_PATH");
    if (s && *s) return s;
#ifdef _WIN32
    return "G:\project\cika\build\lfm3_rudy\LFM3-1.7B-Q4_K_M.gguf";
#else
    return "/mnt/g/project/cika/build/lfm3_rudy/LFM3-1.7B-Q4_K_M.gguf";
#endif
}

static void test_128k_tied_head_greedy(void) {
    printf("[RUN ] LFM3 128000-row real GGUF top1 scoring vs independent NumPy\n");
    const char* path = get_model_path();
    if (access(path, 0) != 0) {
        const char* req=getenv("LFM3_REAL_GGUF_REQUIRED");
        assert((!req || strcmp(req,"1")!=0) && "Required GGUF missing");
        printf("[SKIP] Real GGUF unavailable\n");
        return;
    }
    RudyLFM3ModelDescriptor* desc =
        (RudyLFM3ModelDescriptor*)calloc(1,sizeof(*desc));
    assert(desc);
    rudy_lfm3_descriptor_init(desc);
    assert(rudy_lfm3_descriptor_load(path,desc));
    float norm[2048];
    for (size_t i=0;i<2048;++i) {
        uint32_t bits=k_lfm3_ref_final_norm_bits[i];
        memcpy(&norm[i],&bits,sizeof(norm[i]));
        assert(isfinite(norm[i]));
    }
    uint64_t tok=UINT64_C(0xFFFFFFFFFFFFFFFF);
    float score=12345.f;
    assert(!rudy_lfm3_greedy_top1(NULL,norm,&tok,&score));
    assert(!rudy_lfm3_greedy_top1(desc,NULL,&tok,&score));
    float original=norm[0];
    norm[0]=NAN;
    assert(!rudy_lfm3_greedy_top1(desc,norm,&tok,&score));
    norm[0]=original;
    assert(tok==UINT64_MAX && score==12345.f);

    /* Compare serial reference against 2/4/8 disjoint-range workers. All
     * paths must evaluate the same full 128k entries and pick identical top1. */
    uint64_t serial_id = UINT64_MAX;
    float serial_score = -1.f;
    assert(rudy_lfm3_greedy_top1_workers(desc,norm,&serial_id,&serial_score,1));
    assert(serial_id==k_lfm3_top1_token_id);
    uint64_t parallel_id=UINT64_MAX;
    float parallel_score=-1.f;
    for(uint32_t workers=1;workers<=8;workers*=2) {
        const double t0 = wall_clock_ms();
        for (uint32_t repeat=0;repeat<3;repeat++) {
            assert(rudy_lfm3_greedy_top1_workers(desc,norm,
                                                 &parallel_id,&parallel_score,workers));
            assert(parallel_id==serial_id && parallel_score==serial_score);
        }
        const double elapsed_ms=(wall_clock_ms()-t0)/3.0;
        printf("       greedy CPU workers=%u, avg_warm_wall_ms=%.3f (3 runs)\n",
               workers,elapsed_ms);
    }
    uint64_t old_id=tok;
    float old_score=score;
    assert(!rudy_lfm3_greedy_top1_workers(desc,norm,&tok,&score,0));
    assert(!rudy_lfm3_greedy_top1_workers(desc,norm,&tok,&score,9));
    assert(tok==old_id && score==old_score);
    assert(rudy_lfm3_greedy_top1(desc,norm,&tok,&score));
    assert(tok==serial_id && score==serial_score);
    assert(tok==k_lfm3_top1_token_id);
    assert(fabs((double)score-k_lfm3_top1_logit) <=
           2e-4*(1.0+fabs(k_lfm3_top1_logit)));
    printf("[PASS] Q6_K 128k/128k candidates: top1 token=%llu logit=%.8g (serial=2=4=8 workers exact, independent NumPy parity)\n",
           (unsigned long long)tok, (double)score);
    rudy_lfm3_descriptor_free(desc);
    free(desc);
}

void testNativeLFM3SamplingSuite(void) {
    printf("\n=== Native LFM3 R8-E1 Greedy Full Vocab Suite ===\n");
    test_128k_tied_head_greedy();
    printf("=== Native LFM3 R8-E1 Sampling Suite: ALL TESTS PASSED ===\n\n");
}
