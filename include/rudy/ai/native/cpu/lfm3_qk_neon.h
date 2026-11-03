#ifndef RUDY_AI_NATIVE_CPU_LFM3_QK_NEON_H
#define RUDY_AI_NATIVE_CPU_LFM3_QK_NEON_H
#include <stdbool.h>
#ifdef __cplusplus
extern "C" {
#endif

/* AArch64 Advanced SIMD path. RUDY_LFM3_DISABLE_NEON=1 forces scalar fallback. */
bool rudy_lfm3_qk_neon_available(void);
bool rudy_lfm3_qk_neon_dot256(const float* weight,
                              const float* activation,
                              double* out_dot);

#ifdef __cplusplus
}
#endif
#endif
