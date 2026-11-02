#include "rudy/ai/native/lfm3_sampling.h"
#include "rudy/ai/native/lfm3.h"
#include "test_suites.h"

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    return (s && *s) ? s :
        "G:\\project\\cika\\build\\lfm3_rudy\\LFM3-1.7B-Q4_K_M.gguf";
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

    assert(rudy_lfm3_greedy_top1(desc,norm,&tok,&score));
    assert(tok==k_lfm3_top1_token_id);
    assert(fabs((double)score-k_lfm3_top1_logit) <=
           2e-4*(1.0+fabs(k_lfm3_top1_logit)));
    printf("[PASS] Q6_K 128k/128k candidates: top1 token=%llu logit=%.8g (independent NumPy parity)\n",
           (unsigned long long)tok, (double)score);
    rudy_lfm3_descriptor_free(desc);
    free(desc);
}

void testNativeLFM3SamplingSuite(void) {
    printf("\n=== Native LFM3 R8-E1 Greedy Full Vocab Suite ===\n");
    test_128k_tied_head_greedy();
    printf("=== Native LFM3 R8-E1 Sampling Suite: ALL TESTS PASSED ===\n\n");
}
