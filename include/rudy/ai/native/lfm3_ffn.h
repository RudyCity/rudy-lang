#ifndef RUDY_AI_NATIVE_LFM3_FFN_H
#define RUDY_AI_NATIVE_LFM3_FFN_H
#include "rudy/ai/native/lfm3.h"
#ifdef __cplusplus
extern "C" {
#endif

/* R8-D3: FFN sublayer for any validated LFM3 block, after conv/attention
 * residual. Performs RMSNorm -> SiLU(gate)*up -> down -> post RMSNorm
 * -> residual. No cache state; output is committed only on success.
 * Caller provides 2048 floats for input/output. */
bool rudy_lfm3_ffn_block_step(const RudyLFM3LayerDescriptor* layer,
                              float rms_eps,
                              const float* hidden_in,
                              float* hidden_out);
#ifdef __cplusplus
}
#endif
#endif
