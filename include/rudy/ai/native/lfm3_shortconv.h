#ifndef RUDY_AI_NATIVE_LFM3_SHORTCONV_H
#define RUDY_AI_NATIVE_LFM3_SHORTCONV_H

#include "rudy/ai/native/lfm3.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Canonical LFM3 ShortConv Architecture Constants */
#define RUDY_LFM3_SHORTCONV_KERNEL_WIDTH    7
#define RUDY_LFM3_SHORTCONV_SLOTS_PER_LAYER (RUDY_LFM3_SHORTCONV_KERNEL_WIDTH * RUDY_LFM3_SHORTCONV_CHANNELS)
#define RUDY_LFM3_SHORTCONV_STATE_MAGIC     0x53434E56u /* 'SCNV' */

/* Lifecycle state for sequence-scoped ShortConv state */
typedef enum RudyLFM3ShortConvLifecycle {
    RUDY_LFM3_SHORTCONV_UNINITIALIZED = 0,
    RUDY_LFM3_SHORTCONV_ACTIVE        = 0x53434E56, /* 'SCNV' */
    RUDY_LFM3_SHORTCONV_FREED         = 0x53434652  /* 'SCFR' */
} RudyLFM3ShortConvLifecycle;

/* State for one of the 13 ShortConv layers (7 taps x 2048 channels = 14336 floats) */
typedef struct RudyLFM3ShortConvLayerState {
    float slots[RUDY_LFM3_SHORTCONV_SLOTS_PER_LAYER];
    uint32_t valid_count; /* tokens observed in sliding window, 0..7 */
} RudyLFM3ShortConvLayerState;

/* Sequence-scoped, bounded state for all 13 convolution layers */
typedef struct RudyLFM3ShortConvState {
    RudyLFM3ShortConvLayerState layers[RUDY_LFM3_CONV_LAYER_COUNT];
    RudyLFM3ShortConvLifecycle lifecycle;
    uint32_t magic;
} RudyLFM3ShortConvState;

/* Layer index mapping helpers:
 * LFM3 has 24 total layers. The 13 conv layers are at:
 * 0, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23.
 */
int rudy_lfm3_conv_layer_to_slot(uint32_t global_layer_idx);
uint32_t rudy_lfm3_conv_slot_to_layer(uint32_t slot_idx);

/* State Lifecycle Management:
 * - init: initializes state to clean zero state, sets ACTIVE lifecycle.
 * - reset: resets all 13 layer buffers to zero while remaining ACTIVE.
 * - reset_layer: resets a single layer buffer to zero.
 * - free: zeroes buffer and transitions to FREED.
 * - checkpoint / restore: bounded transactional snapshot for rollback.
 */
void rudy_lfm3_shortconv_state_init(RudyLFM3ShortConvState* state);
bool rudy_lfm3_shortconv_state_reset(RudyLFM3ShortConvState* state);
bool rudy_lfm3_shortconv_state_reset_layer(RudyLFM3ShortConvState* state, uint32_t global_layer_idx);
void rudy_lfm3_shortconv_state_free(RudyLFM3ShortConvState* state);
bool rudy_lfm3_shortconv_state_checkpoint(const RudyLFM3ShortConvState* src, RudyLFM3ShortConvState* backup);
bool rudy_lfm3_shortconv_state_restore(RudyLFM3ShortConvState* dst, const RudyLFM3ShortConvState* backup);

/* Low-level causal depthwise convolution kernel (width 7):
 * - state_slots: 7 * 2048 floats in [channel * 7 + tap] layout.
 * - conv_weight: 7 * 2048 floats in [channel * 7 + tap] layout.
 */
bool rudy_lfm3_causal_conv1d_step(const float* u_in,
                                  const float* conv_weight,
                                  float* state_slots,
                                  uint32_t* inout_valid_count,
                                  float* v_out);

bool rudy_lfm3_causal_conv1d_sequence(const float* u_in,
                                      size_t seq_len,
                                      const float* conv_weight,
                                      float* state_slots,
                                      uint32_t* inout_valid_count,
                                      float* v_out);

/* Pure synthetic F32 operators (for exact external oracle parity without quantization):
 * - in_proj_w: [6144 * 2048] row-major F32
 * - conv_w:    [2048 * 7] F32
 * - out_proj_w:[2048 * 2048] row-major F32
 */
bool rudy_lfm3_shortconv_f32_step(const float* in_proj_w,
                                  const float* conv_w,
                                  const float* out_proj_w,
                                  float* state_slots,
                                  uint32_t* inout_valid_count,
                                  const float* x_in,
                                  float* x_out);

bool rudy_lfm3_shortconv_f32_sequence(const float* in_proj_w,
                                      const float* conv_w,
                                      const float* out_proj_w,
                                      float* state_slots,
                                      uint32_t* inout_valid_count,
                                      const float* seq_in,
                                      size_t seq_len,
                                      float* seq_out);

/* Model-integrated ShortConv forward operators (reads checked RudyNativeTensorView weights):
 * - weights: points to RudyLFM3ConvLayerWeights from loaded model descriptor.
 * - state: pointer to sequence state (NULL for stateless single-pass).
 * - global_layer_idx: 0..23 (must be a conv layer).
 * - Provides transactional state rollback on any failure.
 */
bool rudy_lfm3_shortconv_forward_step(const RudyLFM3ConvLayerWeights* weights,
                                      RudyLFM3ShortConvState* state,
                                      uint32_t global_layer_idx,
                                      const float* x_in,
                                      float* x_out);

bool rudy_lfm3_shortconv_forward_sequence(const RudyLFM3ConvLayerWeights* weights,
                                          RudyLFM3ShortConvState* state,
                                          uint32_t global_layer_idx,
                                          const float* seq_in,
                                          size_t seq_len,
                                          float* seq_out);

/* Complete ShortConv block step including RMSNorm sandwich & residual:
 * - Computes:
 *     norm_in  = RMSNorm(hidden_in, weights->attn_norm, rms_eps)
 *     sc_out   = ShortConv(norm_in, state)
 *     norm_out = RMSNorm(sc_out, weights->post_attention_norm, rms_eps)
 *     hidden_out = hidden_in + norm_out
 * Note: FFN is part of R8-D3 and is not evaluated here.
 */
bool rudy_lfm3_shortconv_block_step(const RudyLFM3ConvLayerWeights* weights,
                                    RudyLFM3ShortConvState* state,
                                    uint32_t global_layer_idx,
                                    float rms_eps,
                                    const float* hidden_in,
                                    float* hidden_out);

bool rudy_lfm3_shortconv_block_sequence(const RudyLFM3ConvLayerWeights* weights,
                                        RudyLFM3ShortConvState* state,
                                        uint32_t global_layer_idx,
                                        float rms_eps,
                                        const float* hidden_in,
                                        size_t seq_len,
                                        float* hidden_out);

#ifdef __cplusplus
}
#endif

#endif /* RUDY_AI_NATIVE_LFM3_SHORTCONV_H */
