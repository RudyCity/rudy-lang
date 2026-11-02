#include "rudy/ai/native/lfm3_ffn.h"
#include "rudy/ai/native/cpu/scalar.h"
#include <math.h>
#include <stdint.h>
#include <string.h>

static bool norm_view(const RudyNativeTensorView* v, float* out) {
    const size_t d = RUDY_LFM3_EMBEDDING_DIM;
    if (!v || !out || !v->is_valid || !v->desc || !v->data_ptr ||
        v->desc->quant_type != RUDY_NATIVE_QUANT_F32 ||
        v->desc->n_dims != 1 || v->desc->dims[0] != d ||
        v->byte_length < d * sizeof(float)) return false;
    memcpy(out, v->data_ptr, d * sizeof(float));
    for (size_t i = 0; i < d; ++i)
        if (!isfinite(out[i])) return false;
    return true;
}

static bool checked_project(const RudyNativeTensorView* weight,
                            const float* x, size_t cols,
                            float* dst, size_t rows) {
    if (!weight || !x || !dst || !weight->is_valid || !weight->desc ||
        weight->desc->n_dims != 2 || weight->desc->dims[0] != cols ||
        weight->desc->dims[1] != rows) return false;
    for (size_t r = 0; r < rows; ++r) {
        if (!rudy_native_tensor_view_row_dot_f32(weight, r, x, cols, &dst[r]) ||
            !isfinite(dst[r])) return false;
    }
    return true;
}

bool rudy_lfm3_ffn_block_step(const RudyLFM3LayerDescriptor* layer,
                              float rms_eps,
                              const float* hidden_in,
                              float* hidden_out) {
    if (!layer || !layer->is_valid || !hidden_in || !hidden_out ||
        !isfinite(rms_eps) || rms_eps <= 0.f ||
        layer->layer_idx >= RUDY_LFM3_LAYER_COUNT ||
        layer->type != rudy_lfm3_expected_layer_type(layer->layer_idx))
        return false;
    const RudyNativeTensorView *pre, *gate_w, *up_w, *down_w, *post;
    if (layer->type == RUDY_LFM3_LAYER_CONV) {
        if (!layer->conv.is_valid || layer->conv.layer_idx != layer->layer_idx)
            return false;
        pre = &layer->conv.ffn_norm;
        gate_w = &layer->conv.ffn_gate;
        up_w = &layer->conv.ffn_up;
        down_w = &layer->conv.ffn_down;
        post = &layer->conv.post_ffw_norm;
    } else if (layer->type == RUDY_LFM3_LAYER_ATTN_GLOBAL ||
               layer->type == RUDY_LFM3_LAYER_ATTN_SWA) {
        if (!layer->attn.is_valid || layer->attn.layer_idx != layer->layer_idx)
            return false;
        pre = &layer->attn.ffn_norm;
        gate_w = &layer->attn.ffn_gate;
        up_w = &layer->attn.ffn_up;
        down_w = &layer->attn.ffn_down;
        post = &layer->attn.post_ffw_norm;
    } else return false;

    enum { D = RUDY_LFM3_EMBEDDING_DIM, F = RUDY_LFM3_FFN_DIM };
    float input_scale[D], output_scale[D], xnorm[D];
    float gate[F], up[F], fused[F], down[D], postnorm[D];
    if (!norm_view(pre, input_scale) || !norm_view(post, output_scale))
        return false;
    for (size_t i = 0; i < D; ++i)
        if (!isfinite(hidden_in[i])) return false;
    if (!rudy_native_scalar_rmsnorm(hidden_in, input_scale, xnorm, D, rms_eps))
        return false;
    if (!checked_project(gate_w, xnorm, D, gate, F) ||
        !checked_project(up_w, xnorm, D, up, F))
        return false;
    for (size_t i = 0; i < F; ++i) {
        /* Reference architecture uses SwiGLU, not BitNet ReLU-squared. */
        const float silu = gate[i] / (1.0f + expf(-gate[i]));
        fused[i] = silu * up[i];
        if (!isfinite(fused[i])) return false;
    }
    if (!checked_project(down_w, fused, F, down, D) ||
        !rudy_native_scalar_rmsnorm(down, output_scale, postnorm, D, rms_eps))
        return false;
    float result[D];
    for (size_t i = 0; i < D; ++i) {
        result[i] = hidden_in[i] + postnorm[i];
        if (!isfinite(result[i])) return false;
    }
    memcpy(hidden_out, result, sizeof(result));
    return true;
}
