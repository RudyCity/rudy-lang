/* Real immutable GGUF LFM3 POSIX test of the first-party C11 kernels.
 * Usage: ./build/lfm3_linux_real_smoke /mnt/g/project/cika/build/lfm3_rudy/LFM3-1.7B-Q4_K_M.gguf
 * No llama.cpp, ggml, Python or network dependency at runtime.
 */
#include "rudy/ai/native/lfm3_forward.h"
#include "rudy/ai/native/lfm3_sampling.h"
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char** argv) {
    if (argc != 2) {
        fprintf(stderr,"Provide the local GGUF path\n");
        return 2;
    }
    RudyLFM3ModelDescriptor* model=calloc(1,sizeof(*model));
    RudyLFM3ForwardSession* session=calloc(1,sizeof(*session));
    if (!model || !session) return 3;
    rudy_lfm3_descriptor_init(model);
    if (!rudy_lfm3_descriptor_load(argv[1],model)) {
        fprintf(stderr,"Cannot validate real GGUF\n");
        return 4;
    }
    if (!rudy_lfm3_forward_session_init(session,model,4u,8u*1024u*1024u))
        return 5;
    float hidden[RUDY_LFM3_EMBEDDING_DIM];
    float final[RUDY_LFM3_EMBEDDING_DIM];
    if (!rudy_lfm3_forward_token(session,0u,hidden,final,NULL)) return 6;
    uint64_t expected=UINT64_MAX;
    float expected_score=NAN;
    const uint32_t workers[]={1u,2u,4u,8u};
    for (size_t i=0;i<4u;++i) {
        uint64_t winner=UINT64_MAX; float score=NAN;
        if (!rudy_lfm3_greedy_top1_workers(model,final,&winner,&score,workers[i]))
            return 7;
        if (i==0u) { expected=winner; expected_score=score; }
        if (winner != expected || score != expected_score) return 8;
        printf("workers=%u token=%llu logit=%.9g\n",
               workers[i],(unsigned long long)winner,(double)score);
    }
    if (expected != 0u || fabsf(expected_score-14.623276f) > 1e-3f)
        return 9;
    /* Crucial: exercise the *default* quota-aware worker policy on the real
     * tied 128k GGUF head, not only explicit 1/2/4/8 worker APIs. */
    uint64_t chosen=UINT64_MAX;
    float chosen_score=NAN;
    if (!rudy_lfm3_greedy_top1(model,final,&chosen,&chosen_score))
        return 11;
    if (chosen!=expected || chosen_score!=expected_score) return 12;
    printf("default-policy token=%llu logit=%.9g\\n",
           (unsigned long long)chosen,(double)chosen_score);
    if (session->next_token != 1u || session->attention_states[2].cached_tokens != 1u)
        return 10;
    rudy_lfm3_forward_session_free(session);
    rudy_lfm3_descriptor_free(model);
    free(session); free(model);
    printf("[PASS] Linux real LFM3 GGUF 24-layer forward and 128k greedy sampling 1/2/4/8\n");
    return 0;
}
