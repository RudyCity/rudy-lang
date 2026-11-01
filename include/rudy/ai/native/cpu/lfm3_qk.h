#ifndef RUDY_AI_NATIVE_CPU_LFM3_QK_H
#define RUDY_AI_NATIVE_CPU_LFM3_QK_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    RUDY_LFM3_QK_ELEMENTS_PER_BLOCK = 256,
    RUDY_LFM3_Q4_K_BLOCK_BYTES = 144,
    RUDY_LFM3_Q6_K_BLOCK_BYTES = 210,
    RUDY_LFM3_Q4_K_TYPE = 12,
    RUDY_LFM3_Q6_K_TYPE = 14
};

/* Experimental R8-D0 first-party CPU scalar implementation.
 * Bounds are explicit. src and dst must not overlap.
 * On invalid arguments / corrupted non-finite scales returns false.
 * No dependencies on llama.dll or llama.cpp.
 */
bool rudy_lfm3_qk_dequantize_checked(uint32_t quant_type,
                                     const void *src,
                                     size_t src_bytes,
                                     float *dst,
                                     size_t dst_capacity,
                                     uint64_t elements);

bool rudy_lfm3_qk_row_dot_checked(uint32_t quant_type,
                                  const void *src,
                                  size_t src_bytes,
                                  const float *activation,
                                  size_t activation_capacity,
                                  uint64_t elements,
                                  float *out_dot);

#ifdef __cplusplus
}
#endif

#endif
