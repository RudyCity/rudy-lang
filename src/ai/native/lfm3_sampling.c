#include "rudy/ai/native/lfm3_sampling.h"
#include <math.h>
#include <stddef.h>
#include <stdint.h>

bool rudy_lfm3_greedy_top1(const RudyLFM3ModelDescriptor* model,
                           const float* final_normed,
                           uint64_t* out_token,
                           float* out_logit) {
    if (!model || !final_normed || !out_token || !out_logit ||
        !model->is_fully_validated ||
        model->lifecycle_state != RUDY_LFM3_STATE_LOADED ||
        !model->base.is_tensor_bound ||
        model->base.embedding_dim != RUDY_LFM3_EMBEDDING_DIM ||
        model->base.vocab_size != RUDY_LFM3_VOCAB_SIZE ||
        !model->base.has_tied_lm_head ||
        !model->base.output_view.is_valid) return false;

    for (size_t j = 0; j < RUDY_LFM3_EMBEDDING_DIM; ++j)
        if (!isfinite(final_normed[j])) return false;
    bool have_best = false;
    float best_score = 0.0f;
    uint64_t best_token = 0;
    for (uint64_t token = 0; token < RUDY_LFM3_VOCAB_SIZE; ++token) {
        float score;
        if (!rudy_native_compute_logit(&model->base,
                                       final_normed, token, &score) ||
            !isfinite(score))
            return false;
        if (!have_best || score > best_score) {
            have_best = true;
            best_score = score;
            best_token = token;
        }
    }
    if (!have_best) return false;
    *out_token = best_token;
    *out_logit = best_score;
    return true;
}
