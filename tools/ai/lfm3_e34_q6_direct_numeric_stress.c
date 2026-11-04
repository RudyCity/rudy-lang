/* E34 first-party Rudy LFM3 packed Q6_K AVX2 numeric stress test.
 * Tests a randomized deterministic corpus and negative cases against the
 * independent scalar dequant F32 + F64 dot oracle (not the SIMD function).
 * Build: gcc -O2 -std=c11 -Wall -Wextra -Werror -Iinclude
 *   tools/ai/lfm3_e34_q6_direct_numeric_stress.c
 *   src/ai/native/cpu/lfm3_qk.c src/ai/native/cpu/lfm3_qk_avx2.c
 *   -lm -o /tmp/rudy-lfm3-e34-q6-stress
 */
#include "rudy/ai/native/cpu/lfm3_qk.h"
#include "rudy/ai/native/cpu/lfm3_qk_avx2.h"
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef NDEBUG
#error "E34 numeric oracle assertions must not be disabled"
#endif

static uint32_t random_state=UINT32_C(0xB34A2026);
static uint32_t next_u32(void) {
    uint32_t x=random_state;
    x^=x<<13;
    x^=x>>17;
    x^=x<<5;
    random_state=x;
    return x;
}
static void generate(uint8_t packed[210],float x[256]) {
    for(size_t i=0;i<210;++i)packed[i]=(uint8_t)next_u32();
    for(size_t i=192;i<208;++i) {
        packed[i]=(uint8_t)((int)(next_u32()%63u)-31);
    }
    /* Safe, finite, varied FP16 block multiplier + and - zero. */
    static const uint16_t fp16[]={
        0x3c00u,0x3800u,0x4000u,0x3a00u,0xbc00u,0xc000u,
        0x0000u,0x8000u,0x1400u,0x3400u
    };
    const uint16_t h=fp16[next_u32()% (sizeof(fp16)/sizeof(fp16[0]))];
    packed[208]=(uint8_t)h;
    packed[209]=(uint8_t)(h>>8);
    for(size_t i=0;i<256;++i)
        x[i]=(float)((int)(next_u32()%8193u)-4096)/512.0f;
}
int main(void) {
    if(!rudy_lfm3_qk_avx2_available()) {
        puts("E34 SKIP: AVX2 not available; scalar parity covered separately");
        return 0;
    }
    uint8_t packed[210];
    float activation[256],reference_weights[256];
    double max_abs=0.0,max_rel=0.0;
    const unsigned iterations=10000u;
    for(unsigned i=0;i<iterations;++i) {
        generate(packed,activation);
        assert(rudy_lfm3_qk_dequantize_checked(
            RUDY_LFM3_Q6_K_TYPE,packed,sizeof(packed),
            reference_weights,256u,256u));
        double oracle=0.0;
        for(size_t j=0;j<256;++j)
            oracle+=(double)reference_weights[j]*(double)activation[j];
        double got=NAN;
        assert(rudy_lfm3_q6_k_avx2_dot256_packed(packed,activation,&got));
        const double err=fabs(got-oracle);
        const double rel=err/(1.0+fabs(oracle));
        if(err>max_abs)max_abs=err;
        if(rel>max_rel)max_rel=rel;
        /* Different double accumulation associations are allowed;
         * dequantized F32 weights must match the independent oracle. */
        assert(rel<=0.000002);
    }

    generate(packed,activation);
    double sentinel=123456.0;
    activation[255]=NAN;
    assert(!rudy_lfm3_q6_k_avx2_dot256_packed(packed,activation,&sentinel));
    assert(sentinel==123456.0);
    activation[255]=INFINITY;
    assert(!rudy_lfm3_q6_k_avx2_dot256_packed(packed,activation,&sentinel));
    assert(sentinel==123456.0);
    activation[255]=1.0f;
    packed[208]=0; packed[209]=0x7cu; /* FP16 infinity */
    assert(!rudy_lfm3_q6_k_avx2_dot256_packed(packed,activation,&sentinel));
    assert(sentinel==123456.0);
    packed[209]=0x7eu; /* FP16 NaN */
    assert(!rudy_lfm3_q6_k_avx2_dot256_packed(packed,activation,&sentinel));
    assert(sentinel==123456.0);

    printf("[PASS] E34 Q6_K AVX2 packed direct vs scalar numerical oracle: "
           "%u deterministic randomized blocks, maximum abs err=%.9g "
           "relative err=%.9g; NaN/Inf fail atomic\n",
           iterations,max_abs,max_rel);
    return 0;
}
