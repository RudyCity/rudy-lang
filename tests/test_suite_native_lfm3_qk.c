#ifdef NDEBUG
#error "Numerical oracle assertions must remain enabled in Release"
#endif
#include "rudy/ai/native/cpu/lfm3_qk.h"
#include "rudy/ai/native/cpu/lfm3_qk_avx2.h"
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef struct QKFixture {
    const char *name;
    uint32_t quant_type;
    const uint8_t *packed;
    size_t packed_len;
    const uint32_t *reference_f32_bits;
    double reference_dot_f64;
} QKFixture;
#include "fixtures/lfm3_qk_real_vectors.inc"

static float from_bits(uint32_t u) {
    float x;
    memcpy(&x, &u, sizeof(x));
    return x;
}
static void test_fixtures(void) {
    for (size_t n = 0; n < K_REAL_FIXTURE_COUNT; ++n) {
        const QKFixture *t = &k_real_fixtures[n];
        float got[512] = {0}, activation[256] = {0};
        float dot = 0.0f;
        assert(rudy_lfm3_qk_dequantize_checked(t->quant_type, t->packed,
                    t->packed_len, got, 256, 256));
        float max_delta = 0.0f;
        for (size_t i = 0; i < 256; ++i) {
            float expected = from_bits(t->reference_f32_bits[i]);
            float delta = fabsf(got[i] - expected);
            if (delta > max_delta) max_delta = delta;
            if (!(delta <= 1e-5f * (1.0f + fabsf(expected)))) {
                fprintf(stderr, "PARITY FAIL %s token %zu: got %g expected %g\n",
                        t->name, i, (double)got[i], (double)expected);
                assert(0);
            }
            activation[i] = (float)(((int)((i * 17u) % 23u) - 11) / 10.0);
        }
        assert(rudy_lfm3_qk_row_dot_checked(t->quant_type, t->packed,
                    t->packed_len, activation, 256, 256, &dot));
        double dot_delta = fabs((double)dot - t->reference_dot_f64);
        assert(dot_delta <= 1e-4 * (1.0 + fabs(t->reference_dot_f64)));
        if (t->quant_type == RUDY_LFM3_Q6_K_TYPE &&
            rudy_lfm3_qk_avx2_available()) {
            double direct = 98765.0;
            assert(t->packed_len == RUDY_LFM3_Q6_K_BLOCK_BYTES);
            assert(rudy_lfm3_q6_k_avx2_dot256_packed(
                t->packed, activation, &direct));
            /* The experiment must retain the shipping F32 publication result
             * before it is allowed into a full-model A/B benchmark. */
            assert((float)direct == dot);
            const float saved = activation[29];
            activation[29] = NAN;
            direct = 98765.0;
            assert(!rudy_lfm3_q6_k_avx2_dot256_packed(
                t->packed, activation, &direct));
            assert(direct == 98765.0);
            activation[29] = saved;
        }
        /* Both AVX2 and scalar paths must fail closed on malformed activations,
         * never publishing a partial dot result to the caller. */
        float original = activation[17];
        dot = 12345.0f;
        activation[17] = NAN;
        assert(!rudy_lfm3_qk_row_dot_checked(t->quant_type, t->packed,
                    t->packed_len, activation, 256, 256, &dot));
        assert(dot == 12345.0f);
        activation[17] = INFINITY;
        assert(!rudy_lfm3_qk_row_dot_checked(t->quant_type, t->packed,
                    t->packed_len, activation, 256, 256, &dot));
        assert(dot == 12345.0f);
        activation[17] = original;
        assert(!rudy_lfm3_qk_dequantize_checked(t->quant_type, t->packed,
                    t->packed_len - 1, got, 256, 256));
        assert(!rudy_lfm3_qk_dequantize_checked(t->quant_type, t->packed,
                    t->packed_len, got, 255, 256));
        assert(!rudy_lfm3_qk_dequantize_checked(t->quant_type, t->packed,
                    t->packed_len, got, 256, 255));
        assert(!rudy_lfm3_qk_dequantize_checked(t->quant_type, t->packed,
                    t->packed_len, got, 256, UINT64_MAX));
        assert(!rudy_lfm3_qk_dequantize_checked(99, t->packed,
                    t->packed_len, got, 256, 256));
        uint8_t invalid[210] = {0};
        memcpy(invalid, t->packed, t->packed_len);
        size_t off = t->quant_type == RUDY_LFM3_Q4_K_TYPE ? 0 : 208;
        invalid[off] = 0; invalid[off + 1] = 0x7c; /* fp16 Inf */
        assert(!rudy_lfm3_qk_dequantize_checked(t->quant_type,
                    invalid, t->packed_len, got, 256, 256));
        uint8_t paired[420] = {0};
        memcpy(paired, t->packed, t->packed_len);
        memcpy(paired + t->packed_len, t->packed, t->packed_len);
        assert(rudy_lfm3_qk_dequantize_checked(t->quant_type,
                    paired, 2 * t->packed_len, got, 512, 512));
        for (size_t i = 0; i < 256; ++i) assert(got[i] == got[i + 256]);
        /* E33: a corrupt scale in the LAST block must not publish a dot
         * from the first valid block. This exercises the new Q6_K fused
         * decode/validation path and the unchanged Q4_K path alike. */
        float two_activation[512];
        for (size_t i=0;i<512;i++)
            two_activation[i]=(float)(((int)((i*17u)%23u)-11)/10.0);
        float two_dot=12345.0f;
        assert(rudy_lfm3_qk_row_dot_checked(t->quant_type,paired,
                 2*t->packed_len,two_activation,512,512,&two_dot));
        const size_t bad_offset=t->packed_len+
            (t->quant_type==RUDY_LFM3_Q4_K_TYPE ? 0u : 208u);
        paired[bad_offset]=0u;
        paired[bad_offset+1u]=0x7cu; /* Binary16 infinity, second block */
        two_dot=12345.0f;
        assert(!rudy_lfm3_qk_row_dot_checked(t->quant_type,paired,
                  2*t->packed_len,two_activation,512,512,&two_dot));
        assert(two_dot==12345.0f);
        paired[bad_offset+1u]=0x7eu; /* Binary16 NaN, second block */
        assert(!rudy_lfm3_qk_row_dot_checked(t->quant_type,paired,
                  2*t->packed_len,two_activation,512,512,&two_dot));
        assert(two_dot==12345.0f);
        printf("[PASS] E33 late-block FP16 inf/NaN failure atomic: %s\n",
               t->name);
        printf("[PASS] %s, max-error %.8g, dot-error %.8g\n",
               t->name, (double)max_delta, dot_delta);
    }
}

static uint32_t to_bits(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    return u;
}

/* Reference is the previous (slow) libm-based fp16 reader. Compare every
 * binary16 bit pattern through a true packed Q6_K block, exercising the
 * optimized private converter rather than copying its new implementation. */
static float reference_fp16(const uint16_t h) {
    const float sign = (h & UINT16_C(0x8000)) ? -1.0f : 1.0f;
    const unsigned e = (h >> 10) & 31u;
    const unsigned mant = h & 1023u;
    if (e == 0) return sign * ldexpf((float)mant, -24);
    if (e == 31) {
        uint32_t bits = (h & UINT16_C(0x8000)) ?
            UINT32_C(0xFF800000) : UINT32_C(0x7F800000);
        if (mant) bits |= UINT32_C(0x00400000) | ((uint32_t)mant << 13);
        return from_bits(bits);
    }
    return sign * ldexpf((float)(1024u+mant), (int)e-25);
}

static void test_exhaustive_binary16_q6_conversion(void) {
    uint8_t block[210] = {0};
    float decoded[256];
    /* 0 quantized Q6_K -> (0 - 32) with all scales 1, so the first
     * dequantized float is (fp16_value * 1.f) * -32.f. */
    memset(block + 192, 1, 16);
    unsigned finite_count = 0, nonfinite_count = 0;
    for (unsigned u = 0; u < 65536u; ++u) {
        block[208] = (uint8_t)u;
        block[209] = (uint8_t)(u >> 8);
        const float ref = reference_fp16((uint16_t)u);
        const bool ok = rudy_lfm3_qk_dequantize_checked(
            RUDY_LFM3_Q6_K_TYPE, block, sizeof(block),
            decoded, 256, 256);
        if (!isfinite(ref)) {
            ++nonfinite_count;
            assert(!ok);
            continue;
        }
        ++finite_count;
        assert(ok);
        const float expected = (ref * 1.0f) * -32.0f;
        if (to_bits(decoded[0]) != to_bits(expected)) {
            fprintf(stderr, "fp16 mismatch 0x%04x actual=0x%08x expected=0x%08x\n",
                    u, to_bits(decoded[0]), to_bits(expected));
            assert(0);
        }
    }
    assert(finite_count == 63488u && nonfinite_count == 2048u);
    printf("[PASS] all 65536 binary16 patterns through real Q6_K decoder, "
           "%u finite exact, %u NaN/Inf rejected\n",
           finite_count, nonfinite_count);
}

int main(void) {
    test_fixtures();
    test_exhaustive_binary16_q6_conversion();
    puts("R8-D0 Q4_K/Q6_K five real-model fixtures PASS");
    return 0;
}
