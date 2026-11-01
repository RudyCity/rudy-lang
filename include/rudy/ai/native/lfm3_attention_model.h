#ifndef RUDY_AI_NATIVE_LFM3_ATTENTION_MODEL_H
#define RUDY_AI_NATIVE_LFM3_ATTENTION_MODEL_H

#include "rudy/ai/native/lfm3.h"
#include "rudy/ai/native/lfm3_attention.h"

#ifdef __cplusplus
extern "C" {
#endif

/* R8-D2B: single LFM3 attention block step:
 *    pre-attention RMSNorm -> Q/K/V and gate projections (real quantized GGUF)
 *    -> per-head QK RMSNorm -> RoPE + causal GQA -> sigmoid head gating
 *    -> output projection -> post-attention RMSNorm -> residual.
 *
 * The call does NOT run the FFN, so it is not a complete model-layer forward.
 * State is transactional even if output projection or post norm fails.
 * Output is committed only after all checks succeed.
 *
 * Assumes:
 *    - verified native descriptor with 16 query heads, 4 KV, 128 per head,
 *    - matching attention state previously init with GLOBAL/SWA mode,
 *    - no live concurrent threads sharing the state.
 */
bool rudy_lfm3_attention_block_step(const RudyLFM3AttnLayerWeights* weights,
                                    RudyLFM3AttentionState* state,
                                    uint32_t layer_idx,
                                    float rms_eps,
                                    const float* hidden_in,
                                    float* hidden_out);

#ifdef __cplusplus
}
#endif
#endif
