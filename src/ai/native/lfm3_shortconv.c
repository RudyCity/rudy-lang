#include "rudy/ai/native/lfm3_shortconv.h"
#include "rudy/ai/native/cpu/scalar.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static bool floats_are_finite(const float* vec, size_t n) {
    if (!vec || n == 0) return false;
    for (size_t i = 0; i < n; ++i) {
        if (!isfinite(vec[i])) return false;
    }
    return true;
}

static float f32_dot(const float* a, const float* b, size_t n) {
    float sum = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

int rudy_lfm3_conv_layer_to_slot(uint32_t global_layer_idx) {
    if (global_layer_idx >= RUDY_LFM3_LAYER_COUNT) return -1;
    if (global_layer_idx == 0) return 0;
    if (global_layer_idx % 2 == 1) {
        return (int)(1 + (global_layer_idx - 1) / 2);
    }
    return -1;
}

uint32_t rudy_lfm3_conv_slot_to_layer(uint32_t slot_idx) {
    if (slot_idx == 0) return 0;
    if (slot_idx < RUDY_LFM3_CONV_LAYER_COUNT) {
        return 1 + (slot_idx - 1) * 2;
    }
    return UINT32_MAX;
}

void rudy_lfm3_shortconv_state_init(RudyLFM3ShortConvState* state) {
    if (!state) return;
    memset(state, 0, sizeof(*state));
    state->lifecycle = RUDY_LFM3_SHORTCONV_ACTIVE;
    state->magic = RUDY_LFM3_SHORTCONV_STATE_MAGIC;
}

bool rudy_lfm3_shortconv_state_reset(RudyLFM3ShortConvState* state) {
    if (!state || state->lifecycle != RUDY_LFM3_SHORTCONV_ACTIVE ||
        state->magic != RUDY_LFM3_SHORTCONV_STATE_MAGIC) {
        return false;
    }
    memset(state->layers, 0, sizeof(state->layers));
    return true;
}

bool rudy_lfm3_shortconv_state_reset_layer(RudyLFM3ShortConvState* state, uint32_t global_layer_idx) {
    if (!state || state->lifecycle != RUDY_LFM3_SHORTCONV_ACTIVE ||
        state->magic != RUDY_LFM3_SHORTCONV_STATE_MAGIC) {
        return false;
    }
    int slot = rudy_lfm3_conv_layer_to_slot(global_layer_idx);
    if (slot < 0 || slot >= RUDY_LFM3_CONV_LAYER_COUNT) return false;
    memset(&state->layers[slot], 0, sizeof(state->layers[slot]));
    return true;
}

void rudy_lfm3_shortconv_state_free(RudyLFM3ShortConvState* state) {
    if (!state) return;
    memset(state->layers, 0, sizeof(state->layers));
    state->lifecycle = RUDY_LFM3_SHORTCONV_FREED;
    state->magic = 0;
}

bool rudy_lfm3_shortconv_state_checkpoint(const RudyLFM3ShortConvState* src, RudyLFM3ShortConvState* backup) {
    if (!src || !backup) return false;
    if (src->lifecycle != RUDY_LFM3_SHORTCONV_ACTIVE || src->magic != RUDY_LFM3_SHORTCONV_STATE_MAGIC) {
        return false;
    }
    memcpy(backup, src, sizeof(RudyLFM3ShortConvState));
    return true;
}

bool rudy_lfm3_shortconv_state_restore(RudyLFM3ShortConvState* dst, const RudyLFM3ShortConvState* backup) {
    if (!dst || !backup) return false;
    if (backup->lifecycle != RUDY_LFM3_SHORTCONV_ACTIVE || backup->magic != RUDY_LFM3_SHORTCONV_STATE_MAGIC) {
        return false;
    }
    memcpy(dst, backup, sizeof(RudyLFM3ShortConvState));
    return true;
}

bool rudy_lfm3_causal_conv1d_step(const float* u_in,
                                  const float* conv_weight,
                                  float* state_slots,
                                  uint32_t* inout_valid_count,
                                  float* v_out) {
    if (!u_in || !conv_weight || !state_slots || !v_out) return false;
    if (!floats_are_finite(u_in, RUDY_LFM3_SHORTCONV_CHANNELS)) return false;

    /* Depthwise 1D causal convolution with width 7 */
    for (uint32_t c = 0; c < RUDY_LFM3_SHORTCONV_CHANNELS; ++c) {
        float* channel_slots = state_slots + (size_t)c * RUDY_LFM3_SHORTCONV_KERNEL_WIDTH;
        const float* channel_weights = conv_weight + (size_t)c * RUDY_LFM3_SHORTCONV_KERNEL_WIDTH;

        /* Shift previous 6 values left */
        channel_slots[0] = channel_slots[1];
        channel_slots[1] = channel_slots[2];
        channel_slots[2] = channel_slots[3];
        channel_slots[3] = channel_slots[4];
        channel_slots[4] = channel_slots[5];
        channel_slots[5] = channel_slots[6];
        channel_slots[6] = u_in[c];

        /* Dot with width-7 weight */
        float acc = 0.0f;
        for (int k = 0; k < RUDY_LFM3_SHORTCONV_KERNEL_WIDTH; ++k) {
            acc += channel_slots[k] * channel_weights[k];
        }
        v_out[c] = acc;
    }

    if (inout_valid_count) {
        if (*inout_valid_count < RUDY_LFM3_SHORTCONV_KERNEL_WIDTH) {
            (*inout_valid_count)++;
        }
    }

    return floats_are_finite(v_out, RUDY_LFM3_SHORTCONV_CHANNELS);
}

bool rudy_lfm3_causal_conv1d_sequence(const float* u_in,
                                      size_t seq_len,
                                      const float* conv_weight,
                                      float* state_slots,
                                      uint32_t* inout_valid_count,
                                      float* v_out) {
    if (!u_in || !conv_weight || !v_out || seq_len == 0) return false;
    if (seq_len > RUDY_LFM3_CONTEXT_LENGTH) return false;

    /* Temporary buffer to hold state if caller did not supply one */
    float local_slots[RUDY_LFM3_SHORTCONV_SLOTS_PER_LAYER];
    uint32_t local_valid = 0;
    float* slots_ptr = state_slots ? state_slots : local_slots;
    uint32_t* valid_ptr = inout_valid_count ? inout_valid_count : &local_valid;

    if (!state_slots) {
        memset(local_slots, 0, sizeof(local_slots));
    }

    /* Save snapshot for rollback on failure */
    float backup_slots[RUDY_LFM3_SHORTCONV_SLOTS_PER_LAYER];
    uint32_t backup_valid = *valid_ptr;
    memcpy(backup_slots, slots_ptr, sizeof(backup_slots));

    for (size_t t = 0; t < seq_len; ++t) {
        const float* ut_in = u_in + t * RUDY_LFM3_SHORTCONV_CHANNELS;
        float* vt_out = v_out + t * RUDY_LFM3_SHORTCONV_CHANNELS;
        if (!rudy_lfm3_causal_conv1d_step(ut_in, conv_weight, slots_ptr, valid_ptr, vt_out)) {
            memcpy(slots_ptr, backup_slots, sizeof(backup_slots));
            *valid_ptr = backup_valid;
            return false;
        }
    }

    return true;
}

bool rudy_lfm3_shortconv_f32_step(const float* in_proj_w,
                                  const float* conv_w,
                                  const float* out_proj_w,
                                  float* state_slots,
                                  uint32_t* inout_valid_count,
                                  const float* x_in,
                                  float* x_out) {
    if (!in_proj_w || !conv_w || !out_proj_w || !x_in || !x_out) return false;
    if (!floats_are_finite(x_in, RUDY_LFM3_SHORTCONV_CHANNELS)) return false;

    float local_slots[RUDY_LFM3_SHORTCONV_SLOTS_PER_LAYER];
    uint32_t local_valid = 0;
    float* slots_ptr = state_slots ? state_slots : local_slots;
    uint32_t* valid_ptr = inout_valid_count ? inout_valid_count : &local_valid;
    if (!state_slots) {
        memset(local_slots, 0, sizeof(local_slots));
    }

    float backup_slots[RUDY_LFM3_SHORTCONV_SLOTS_PER_LAYER];
    uint32_t backup_valid = *valid_ptr;
    memcpy(backup_slots, slots_ptr, sizeof(backup_slots));

    float bcx[RUDY_LFM3_SHORTCONV_IN_PROJ_DIM];
    for (uint32_t r = 0; r < RUDY_LFM3_SHORTCONV_IN_PROJ_DIM; ++r) {
        bcx[r] = f32_dot(in_proj_w + (size_t)r * RUDY_LFM3_SHORTCONV_CHANNELS,
                         x_in,
                         RUDY_LFM3_SHORTCONV_CHANNELS);
    }

    const float* B = bcx;
    const float* C = bcx + RUDY_LFM3_SHORTCONV_CHANNELS;
    const float* x_proj = bcx + 2 * RUDY_LFM3_SHORTCONV_CHANNELS;

    float u_gated[RUDY_LFM3_SHORTCONV_CHANNELS];
    for (uint32_t c = 0; c < RUDY_LFM3_SHORTCONV_CHANNELS; ++c) {
        u_gated[c] = B[c] * x_proj[c];
    }

    float v_conv[RUDY_LFM3_SHORTCONV_CHANNELS];
    if (!rudy_lfm3_causal_conv1d_step(u_gated, conv_w, slots_ptr, valid_ptr, v_conv)) {
        memcpy(slots_ptr, backup_slots, sizeof(backup_slots));
        *valid_ptr = backup_valid;
        return false;
    }

    float y_gated[RUDY_LFM3_SHORTCONV_CHANNELS];
    for (uint32_t c = 0; c < RUDY_LFM3_SHORTCONV_CHANNELS; ++c) {
        y_gated[c] = C[c] * v_conv[c];
    }

    for (uint32_t r = 0; r < RUDY_LFM3_SHORTCONV_OUT_PROJ_DIM; ++r) {
        x_out[r] = f32_dot(out_proj_w + (size_t)r * RUDY_LFM3_SHORTCONV_CHANNELS,
                           y_gated,
                           RUDY_LFM3_SHORTCONV_CHANNELS);
    }

    if (!floats_are_finite(x_out, RUDY_LFM3_SHORTCONV_OUT_PROJ_DIM)) {
        memcpy(slots_ptr, backup_slots, sizeof(backup_slots));
        *valid_ptr = backup_valid;
        return false;
    }

    return true;
}

bool rudy_lfm3_shortconv_f32_sequence(const float* in_proj_w,
                                      const float* conv_w,
                                      const float* out_proj_w,
                                      float* state_slots,
                                      uint32_t* inout_valid_count,
                                      const float* seq_in,
                                      size_t seq_len,
                                      float* seq_out) {
    if (!in_proj_w || !conv_w || !out_proj_w || !seq_in || !seq_out || seq_len == 0) return false;
    if (seq_len > RUDY_LFM3_CONTEXT_LENGTH) return false;

    float local_slots[RUDY_LFM3_SHORTCONV_SLOTS_PER_LAYER];
    uint32_t local_valid = 0;
    float* slots_ptr = state_slots ? state_slots : local_slots;
    uint32_t* valid_ptr = inout_valid_count ? inout_valid_count : &local_valid;
    if (!state_slots) {
        memset(local_slots, 0, sizeof(local_slots));
    }

    float backup_slots[RUDY_LFM3_SHORTCONV_SLOTS_PER_LAYER];
    uint32_t backup_valid = *valid_ptr;
    memcpy(backup_slots, slots_ptr, sizeof(backup_slots));

    for (size_t t = 0; t < seq_len; ++t) {
        const float* xt_in = seq_in + t * RUDY_LFM3_SHORTCONV_CHANNELS;
        float* xt_out = seq_out + t * RUDY_LFM3_SHORTCONV_CHANNELS;
        if (!rudy_lfm3_shortconv_f32_step(in_proj_w, conv_w, out_proj_w, slots_ptr, valid_ptr, xt_in, xt_out)) {
            memcpy(slots_ptr, backup_slots, sizeof(backup_slots));
            *valid_ptr = backup_valid;
            return false;
        }
    }

    return true;
}

bool rudy_lfm3_shortconv_forward_step(const RudyLFM3ConvLayerWeights* weights,
                                      RudyLFM3ShortConvState* state,
                                      uint32_t global_layer_idx,
                                      const float* x_in,
                                      float* x_out) {
    if (!weights || !weights->is_valid || !x_in || !x_out) return false;
    int slot = rudy_lfm3_conv_layer_to_slot(global_layer_idx);
    if (slot < 0 || slot >= RUDY_LFM3_CONV_LAYER_COUNT) return false;

    /* Validate tensor view dimensions */
    const RudyNativeTensorView* in_proj = &weights->shortconv_in_proj;
    const RudyNativeTensorView* conv = &weights->shortconv_conv;
    const RudyNativeTensorView* out_proj = &weights->shortconv_out_proj;

    if (!in_proj->is_valid || !in_proj->desc || in_proj->desc->n_dims != 2 ||
        in_proj->desc->dims[0] != RUDY_LFM3_SHORTCONV_CHANNELS ||
        in_proj->desc->dims[1] != RUDY_LFM3_SHORTCONV_IN_PROJ_DIM) {
        return false;
    }
    if (!conv->is_valid || !conv->desc || conv->desc->n_dims != 2 ||
        conv->desc->dims[0] != RUDY_LFM3_SHORTCONV_KERNEL_WIDTH ||
        conv->desc->dims[1] != RUDY_LFM3_SHORTCONV_CHANNELS ||
        conv->desc->quant_type != RUDY_NATIVE_QUANT_F32 || !conv->data_ptr) {
        return false;
    }
    if (!out_proj->is_valid || !out_proj->desc || out_proj->desc->n_dims != 2 ||
        out_proj->desc->dims[0] != RUDY_LFM3_SHORTCONV_CHANNELS ||
        out_proj->desc->dims[1] != RUDY_LFM3_SHORTCONV_OUT_PROJ_DIM) {
        return false;
    }

    if (!floats_are_finite(x_in, RUDY_LFM3_SHORTCONV_CHANNELS)) return false;

    /* State snapshot for transactional rollback on failure */
    RudyLFM3ShortConvLayerState backup_layer;
    float local_slots[RUDY_LFM3_SHORTCONV_SLOTS_PER_LAYER];
    float* slots_ptr = local_slots;
    uint32_t* valid_ptr = NULL;

    if (state) {
        if (state->lifecycle != RUDY_LFM3_SHORTCONV_ACTIVE ||
            state->magic != RUDY_LFM3_SHORTCONV_STATE_MAGIC) {
            return false;
        }
        backup_layer = state->layers[slot];
        slots_ptr = state->layers[slot].slots;
        valid_ptr = &state->layers[slot].valid_count;
    } else {
        memset(local_slots, 0, sizeof(local_slots));
    }

    /* 1. in_proj: project 2048 -> 6144 */
    float bcx[RUDY_LFM3_SHORTCONV_IN_PROJ_DIM];
    for (uint64_t r = 0; r < RUDY_LFM3_SHORTCONV_IN_PROJ_DIM; ++r) {
        if (!rudy_native_tensor_view_row_dot_f32(in_proj, r, x_in, RUDY_LFM3_SHORTCONV_CHANNELS, &bcx[r])) {
            if (state) state->layers[slot] = backup_layer;
            return false;
        }
    }

    /* 2. 3-way partition: B=[0..2047], C=[2048..4095], x=[4096..6143] */
    const float* B = bcx;
    const float* C = bcx + RUDY_LFM3_SHORTCONV_CHANNELS;
    const float* x_proj = bcx + 2 * RUDY_LFM3_SHORTCONV_CHANNELS;

    /* 3. Gate 1: u = B * x (no non-linear activation) */
    float u_gated[RUDY_LFM3_SHORTCONV_CHANNELS];
    for (uint32_t c = 0; c < RUDY_LFM3_SHORTCONV_CHANNELS; ++c) {
        u_gated[c] = B[c] * x_proj[c];
    }

    /* 4. Depthwise causal conv width 7 */
    const float* conv_w = (const float*)conv->data_ptr;
    float v_conv[RUDY_LFM3_SHORTCONV_CHANNELS];
    if (!rudy_lfm3_causal_conv1d_step(u_gated, conv_w, slots_ptr, valid_ptr, v_conv)) {
        if (state) state->layers[slot] = backup_layer;
        return false;
    }

    /* 5. Gate 2: y = C * v */
    float y_gated[RUDY_LFM3_SHORTCONV_CHANNELS];
    for (uint32_t c = 0; c < RUDY_LFM3_SHORTCONV_CHANNELS; ++c) {
        y_gated[c] = C[c] * v_conv[c];
    }

    /* 6. out_proj: project 2048 -> 2048 */
    for (uint64_t r = 0; r < RUDY_LFM3_SHORTCONV_OUT_PROJ_DIM; ++r) {
        if (!rudy_native_tensor_view_row_dot_f32(out_proj, r, y_gated, RUDY_LFM3_SHORTCONV_CHANNELS, &x_out[r])) {
            if (state) state->layers[slot] = backup_layer;
            return false;
        }
    }

    if (!floats_are_finite(x_out, RUDY_LFM3_SHORTCONV_OUT_PROJ_DIM)) {
        if (state) state->layers[slot] = backup_layer;
        return false;
    }

    return true;
}

bool rudy_lfm3_shortconv_forward_sequence(const RudyLFM3ConvLayerWeights* weights,
                                          RudyLFM3ShortConvState* state,
                                          uint32_t global_layer_idx,
                                          const float* seq_in,
                                          size_t seq_len,
                                          float* seq_out) {
    if (!weights || !seq_in || !seq_out || seq_len == 0) return false;
    if (seq_len > RUDY_LFM3_CONTEXT_LENGTH) return false;
    int slot = rudy_lfm3_conv_layer_to_slot(global_layer_idx);
    if (slot < 0 || slot >= RUDY_LFM3_CONV_LAYER_COUNT) return false;

    RudyLFM3ShortConvLayerState backup_layer;
    if (state) {
        if (state->lifecycle != RUDY_LFM3_SHORTCONV_ACTIVE ||
            state->magic != RUDY_LFM3_SHORTCONV_STATE_MAGIC) {
            return false;
        }
        backup_layer = state->layers[slot];
    }

    for (size_t t = 0; t < seq_len; ++t) {
        const float* xt_in = seq_in + t * RUDY_LFM3_SHORTCONV_CHANNELS;
        float* xt_out = seq_out + t * RUDY_LFM3_SHORTCONV_CHANNELS;
        if (!rudy_lfm3_shortconv_forward_step(weights, state, global_layer_idx, xt_in, xt_out)) {
            if (state) state->layers[slot] = backup_layer;
            return false;
        }
    }

    return true;
}

bool rudy_lfm3_shortconv_block_step(const RudyLFM3ConvLayerWeights* weights,
                                    RudyLFM3ShortConvState* state,
                                    uint32_t global_layer_idx,
                                    float rms_eps,
                                    const float* hidden_in,
                                    float* hidden_out) {
    if (!weights || !hidden_in || !hidden_out) return false;
    if (!floats_are_finite(hidden_in, RUDY_LFM3_SHORTCONV_CHANNELS)) return false;
    if (!weights->attn_norm.is_valid || !weights->post_attention_norm.is_valid) return false;

    const float* attn_norm_w = (const float*)weights->attn_norm.data_ptr;
    const float* post_norm_w = (const float*)weights->post_attention_norm.data_ptr;
    if (!attn_norm_w || !post_norm_w) return false;

    /* 1. Pre-operator norm */
    float norm_in[RUDY_LFM3_SHORTCONV_CHANNELS];
    if (!rudy_native_scalar_rmsnorm(hidden_in, attn_norm_w, norm_in, RUDY_LFM3_SHORTCONV_CHANNELS, rms_eps)) {
        return false;
    }

    /* 2. ShortConv forward */
    float sc_out[RUDY_LFM3_SHORTCONV_CHANNELS];
    if (!rudy_lfm3_shortconv_forward_step(weights, state, global_layer_idx, norm_in, sc_out)) {
        return false;
    }

    /* 3. Post-operator sandwich norm */
    float post_norm[RUDY_LFM3_SHORTCONV_CHANNELS];
    if (!rudy_native_scalar_rmsnorm(sc_out, post_norm_w, post_norm, RUDY_LFM3_SHORTCONV_CHANNELS, rms_eps)) {
        return false;
    }

    /* 4. Residual addition */
    for (uint32_t i = 0; i < RUDY_LFM3_SHORTCONV_CHANNELS; ++i) {
        hidden_out[i] = hidden_in[i] + post_norm[i];
    }

    return floats_are_finite(hidden_out, RUDY_LFM3_SHORTCONV_CHANNELS);
}

bool rudy_lfm3_shortconv_block_sequence(const RudyLFM3ConvLayerWeights* weights,
                                        RudyLFM3ShortConvState* state,
                                        uint32_t global_layer_idx,
                                        float rms_eps,
                                        const float* hidden_in,
                                        size_t seq_len,
                                        float* hidden_out) {
    if (!weights || !hidden_in || !hidden_out || seq_len == 0) return false;
    if (seq_len > RUDY_LFM3_CONTEXT_LENGTH) return false;
    int slot = rudy_lfm3_conv_layer_to_slot(global_layer_idx);
    if (slot < 0 || slot >= RUDY_LFM3_CONV_LAYER_COUNT) return false;

    RudyLFM3ShortConvLayerState backup_layer;
    if (state) {
        if (state->lifecycle != RUDY_LFM3_SHORTCONV_ACTIVE ||
            state->magic != RUDY_LFM3_SHORTCONV_STATE_MAGIC) {
            return false;
        }
        backup_layer = state->layers[slot];
    }

    for (size_t t = 0; t < seq_len; ++t) {
        const float* ht_in = hidden_in + t * RUDY_LFM3_SHORTCONV_CHANNELS;
        float* ht_out = hidden_out + t * RUDY_LFM3_SHORTCONV_CHANNELS;
        if (!rudy_lfm3_shortconv_block_step(weights, state, global_layer_idx, rms_eps, ht_in, ht_out)) {
            if (state) state->layers[slot] = backup_layer;
            return false;
        }
    }

    return true;
}
