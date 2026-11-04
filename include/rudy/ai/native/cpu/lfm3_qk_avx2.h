#ifndef RUDY_AI_NATIVE_CPU_LFM3_QK_AVX2_H
#define RUDY_AI_NATIVE_CPU_LFM3_QK_AVX2_H
#include <stdbool.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Only called after runtime OS+CPU AVX2 feature probing. */
bool rudy_lfm3_qk_avx2_available(void);
bool rudy_lfm3_qk_avx2_dot256(const float* weight,
                              const float* activation,
                              double* out_dot);

/* E31 experimental Q6_K packed-block path. The feature gate is process-wide
 * and read once; the primitive itself remains separately callable by numeric
 * tests after AVX2 availability has been verified. */
bool rudy_lfm3_q6_k_direct_avx2_enabled(void);
bool rudy_lfm3_q6_k_avx2_dot256_packed(const void* packed_block,
                                      const float* activation,
                                      double* out_dot);
#ifdef __cplusplus
}
#endif
#endif
