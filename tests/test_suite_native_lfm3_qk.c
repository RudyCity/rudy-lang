#ifdef NDEBUG
#error "Numerical oracle assertions must remain enabled in Release"
#endif
#include "rudy/ai/native/cpu/lfm3_qk.h"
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
        printf("[PASS] %s, max-error %.8g, dot-error %.8g\n",
               t->name, (double)max_delta, dot_delta);
    }
}
int main(void) {
    test_fixtures();
    puts("R8-D0 Q4_K/Q6_K five real-model fixtures PASS");
    return 0;
}
