#ifndef RUDY_AI_NATIVE_CPU_LFM3_MATVEC_H
#define RUDY_AI_NATIVE_CPU_LFM3_MATVEC_H

#include "rudy/ai/native/tensor.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Parallel first-party quantized GGUF matrix-vector projection.
 * Model mapped tensor and input are immutable; output only copied once
 * every worker has completed successfully. workers=1..8; Windows uses native threads and POSIX uses pthreads.
 * No llama.cpp dependency.
 */
bool rudy_lfm3_matvec_f32_checked(const RudyNativeTensorView* weight,
                                  const float* input,
                                  size_t columns,
                                  float* output,
                                  size_t rows,
                                  uint32_t workers);

/* Default CPU policy is bounded to <=4 logical workers on Windows/POSIX; caller can
 * request 1,2,4,8 via RUDY_LFM3_MATVEC_WORKERS or use checked API.
 * Caller should provide tenant-wide scheduling around model sessions.
 */
bool rudy_lfm3_matvec_f32_default(const RudyNativeTensorView* weight,
                                  const float* input,
                                  size_t columns,
                                  float* output,
                                  size_t rows);

#ifdef __cplusplus
}
#endif
#endif
