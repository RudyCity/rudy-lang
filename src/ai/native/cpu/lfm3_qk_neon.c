#include "rudy/ai/native/cpu/lfm3_qk_neon.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(__linux__) && defined(__aarch64__) && \
    (defined(__GNUC__) || defined(__clang__))
#include <arm_neon.h>

bool rudy_lfm3_qk_neon_available(void) {
    static int cached = -1;
    int value = __atomic_load_n(&cached, __ATOMIC_ACQUIRE);
    if (value == -1) {
        const char* off = getenv("RUDY_LFM3_DISABLE_NEON");
        const int enabled = !off || strcmp(off, "1") != 0;
        int expected = -1;
        if (!__atomic_compare_exchange_n(&cached, &expected, enabled ? 1 : 0,
                false, __ATOMIC_RELEASE, __ATOMIC_ACQUIRE)) {
            value = expected;
        } else {
            value = enabled ? 1 : 0;
        }
    }
    return value == 1;
}

bool rudy_lfm3_qk_neon_dot256(const float* weight,
                              const float* activation,
                              double* out_dot) {
    if (!weight || !activation || !out_dot) return false;

    /* Validate before publishing anything; malformed activations/weights must
     * retain the same failure-atomic contract as scalar and AVX2 paths. */
    for (unsigned i = 0; i < 256u; ++i) {
        if (!isfinite(weight[i]) || !isfinite(activation[i])) return false;
    }

    float64x2_t sum0 = vdupq_n_f64(0.0);
    float64x2_t sum1 = vdupq_n_f64(0.0);
    for (unsigned i = 0; i < 256u; i += 4u) {
        const float32x4_t wf = vld1q_f32(weight + i);
        const float32x4_t af = vld1q_f32(activation + i);
        const float64x2_t w0 = vcvt_f64_f32(vget_low_f32(wf));
        const float64x2_t a0 = vcvt_f64_f32(vget_low_f32(af));
        const float64x2_t w1 = vcvt_f64_f32(vget_high_f32(wf));
        const float64x2_t a1 = vcvt_f64_f32(vget_high_f32(af));
        sum0 = vaddq_f64(sum0, vmulq_f64(w0, a0));
        sum1 = vaddq_f64(sum1, vmulq_f64(w1, a1));
    }

    double lanes0[2], lanes1[2];
    vst1q_f64(lanes0, sum0);
    vst1q_f64(lanes1, sum1);
    const double sum = lanes0[0] + lanes0[1] + lanes1[0] + lanes1[1];
    if (!isfinite(sum)) return false;
    *out_dot = sum;
    return true;
}
#else
bool rudy_lfm3_qk_neon_available(void) { return false; }
bool rudy_lfm3_qk_neon_dot256(const float* weight,
                              const float* activation,
                              double* out_dot) {
    (void)weight;
    (void)activation;
    (void)out_dot;
    return false;
}
#endif
