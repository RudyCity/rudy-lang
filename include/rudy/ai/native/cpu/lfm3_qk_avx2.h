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
#ifdef __cplusplus
}
#endif
#endif
