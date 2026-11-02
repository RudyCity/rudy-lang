#ifndef RUDY_AI_NATIVE_LFM3_SAMPLING_H
#define RUDY_AI_NATIVE_LFM3_SAMPLING_H
#include "rudy/ai/native/lfm3.h"
#ifdef __cplusplus
extern "C" {
#endif

/* R8-E1 deterministic greedy argmax over ALL vocabulary rows of the
 * real tied GGUF LM head, using first-party checked Q6_K scalar row-dot.
 * Exact ties pick lowest token ID. No softmax/randomness/shortlisting.
 * Does not mutate model or caller outputs until all 128k scores are valid.
 */
/* Worker count 1..8; Windows uses read-only disjoint-range workers;
 * POSIX platforms use pthread workers (1 worker remains serial).
 * A tenant/resource scheduler may opt into 1 for fair CPU budgeting.
 * On thread creation/failure, no output is committed. */
bool rudy_lfm3_greedy_top1_workers(const RudyLFM3ModelDescriptor* model,
                                   const float* final_normed,
                                   uint64_t* out_token,
                                   float* out_logit,
                                   uint32_t workers);

bool rudy_lfm3_greedy_top1(const RudyLFM3ModelDescriptor* model,
                           const float* final_normed,
                           uint64_t* out_token,
                           float* out_logit);
#ifdef __cplusplus
}
#endif
#endif
