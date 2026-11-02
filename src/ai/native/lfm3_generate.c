#include "rudy/ai/native/lfm3_generate.h"
#include "rudy/ai/native/lfm3_sampling.h"
#include <math.h>
#include <stddef.h>
#include <string.h>

bool rudy_lfm3_generate_greedy_ids(RudyLFM3ForwardSession* session,
                                   const uint64_t* prompt_tokens,
                                   size_t prompt_count,
                                   uint32_t max_new_tokens,
                                   bool stop_on_eos,
                                   uint64_t* output_token_ids,
                                   float* output_logits,
                                   size_t output_capacity,
                                   size_t* out_generated_count) {
    if (!session || session->magic != RUDY_LFM3_FORWARD_SESSION_MAGIC ||
        !session->model || !session->model->is_fully_validated ||
        session->next_token != 0 || !prompt_tokens ||
        prompt_count == 0 || !output_token_ids || !out_generated_count ||
        max_new_tokens == 0 ||
        max_new_tokens > RUDY_LFM3_GREEDY_GENERATION_MAX_TOKENS ||
        output_capacity < max_new_tokens ||
        prompt_count > session->global_capacity ||
        max_new_tokens > session->global_capacity - prompt_count ||
        max_new_tokens > RUDY_LFM3_CONTEXT_LENGTH - prompt_count)
        return false;

    uint64_t next_ids[RUDY_LFM3_GREEDY_GENERATION_MAX_TOKENS];
    float logits[RUDY_LFM3_GREEDY_GENERATION_MAX_TOKENS];
    float last_hidden[RUDY_LFM3_EMBEDDING_DIM];
    float normed[RUDY_LFM3_EMBEDDING_DIM];
    size_t produced = 0;
    const RudyLFM3ModelDescriptor* model = session->model;

    for (size_t i = 0; i < prompt_count; ++i) {
        if (!rudy_lfm3_forward_token(session, prompt_tokens[i],
                                    last_hidden, normed, NULL))
            goto fail;
    }
    for (uint32_t t = 0; t < max_new_tokens; ++t) {
        uint64_t token_id = 0;
        float score = 0.0f;
        if (!rudy_lfm3_greedy_top1(model, normed, &token_id, &score) ||
            !isfinite(score)) goto fail;
        next_ids[produced] = token_id;
        logits[produced] = score;
        produced++;
        if (!rudy_lfm3_forward_token(session, token_id,
                                    last_hidden, normed, NULL))
            goto fail;
        if (stop_on_eos && (int64_t)token_id == model->eos_token_id) break;
    }
    memcpy(output_token_ids, next_ids, produced * sizeof(uint64_t));
    if (output_logits)
        memcpy(output_logits, logits, produced * sizeof(float));
    *out_generated_count = produced;
    return true;

fail:
    /* Abandon the entire partially decoded sequence, not just the last step.
     * State is reusable from token 0 after an error. */
    (void)rudy_lfm3_forward_session_reset(session);
    return false;
}
