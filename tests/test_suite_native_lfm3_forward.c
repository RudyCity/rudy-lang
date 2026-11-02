#include "rudy/ai/native/lfm3_forward.h"
#include "rudy/ai/native/model.h"
#include "test_suites.h"
#include "fixtures/lfm3_full24_token0_reference.inc"

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#include <io.h>
#define access _access
#else
#include <unistd.h>
#endif

static const char* real_lfm3_model_path(void) {
    const char* s = getenv("RUDY_LFM3_GGUF_PATH");
    if (!s || !s[0]) s = getenv("LFM3_GGUF_PATH");
    return (s && s[0]) ? s :
        "G:\\project\\cika\\build\\lfm3_rudy\\LFM3-1.7B-Q4_K_M.gguf";
}

static void test_lfm3_real_24_layer_one_token(void) {
    printf("[RUN ] test_lfm3_real_24_layer_one_token (R8-D3 composer)\n");
    const char* file = real_lfm3_model_path();
    if (access(file, 0) != 0) {
        const char* required = getenv("LFM3_REAL_GGUF_REQUIRED");
        assert((!required || strcmp(required, "1") != 0) &&
                "Required LFM3 GGUF is missing");
        printf("[SKIP] Real GGUF unavailable\n");
        return;
    }
    RudyLFM3ModelDescriptor* model =
        (RudyLFM3ModelDescriptor*)calloc(1, sizeof(RudyLFM3ModelDescriptor));
    RudyLFM3ForwardSession* session =
        (RudyLFM3ForwardSession*)calloc(1, sizeof(RudyLFM3ForwardSession));
    assert(model && session);
    rudy_lfm3_descriptor_init(model);
    assert(rudy_lfm3_descriptor_load(file, model));
    assert(model->is_fully_validated);
    /* Budget denial must not leave live state or allocate an unbounded KV cache. */
    assert(!rudy_lfm3_forward_session_init(session, model, 2, 1024));
    assert(session->magic == 0 && session->conv_state == NULL);
    assert(rudy_lfm3_forward_session_init(
        session, model, 2, 8u * 1024u * 1024u));
    assert(session->next_token == 0);
    float last[2048], normed[2048], layer_l2[24];
    for (size_t i = 0; i < 2048; ++i) {
        last[i] = 10.f;
        normed[i] = -10.f;
    }
    assert(!rudy_lfm3_forward_token(session, 0, NULL, normed, layer_l2));
    assert(!rudy_lfm3_forward_token(session, 128000, last, normed, layer_l2));
    assert(session->next_token == 0 && last[0] == 10.f && normed[0] == -10.f);

    const clock_t begin = clock();
    assert(rudy_lfm3_forward_token(session, 0, last, normed, layer_l2));
    double elapsed = (double)(clock() - begin) / CLOCKS_PER_SEC;
    assert(session->next_token == 1);
    assert(session->conv_state->layers[0].valid_count == 1);
    unsigned n_conv = 0, n_swa = 0, n_global = 0;
    for (uint32_t i = 0; i < 24; ++i) {
        assert(layer_l2[i] > 0.f && isfinite(layer_l2[i]));
        if (rudy_lfm3_is_conv_layer(i)) {
            int slot = rudy_lfm3_conv_layer_to_slot(i);
            assert(slot >= 0 && slot < 13);
            assert(session->conv_state->layers[slot].valid_count == 1);
            n_conv++;
        } else {
            assert(session->attention_states[i].next_position == 1);
            assert(session->attention_states[i].cached_tokens == 1);
            if (rudy_lfm3_is_swa_layer(i)) n_swa++;
            else n_global++;
        }
        printf("  L%02u %-11s output_l2=%.8g\n",
               i, rudy_lfm3_layer_type_name(model->layers[i].type),
               (double)layer_l2[i]);
    }
    assert(n_conv == 13 && n_swa == 5 && n_global == 6);
    /* End-to-end per-layer reference comes from a completely separate
     * GGUF+NumPy forward program, not this C implementation. */
    for (uint32_t i = 0; i < 24; ++i) {
        double expected = k_lfm3_full24_layer_l2[i];
        assert(fabs((double)layer_l2[i] - expected) <=
               2e-4 * (1.0 + fabs(expected)));
    }
    for (size_t i = 0; i < 8; ++i) {
        assert(fabs((double)last[i] - k_lfm3_full24_last_first8[i]) <=
               2e-4 * (1.0 + fabs((double)k_lfm3_full24_last_first8[i])));
        assert(fabs((double)normed[i] - k_lfm3_full24_final_first8[i]) <=
               2e-4 * (1.0 + fabs((double)k_lfm3_full24_final_first8[i])));
    }
    double l2 = 0.0, final_l2 = 0.0;
    for (size_t i = 0; i < 2048; ++i) {
        assert(isfinite(last[i]) && isfinite(normed[i]));
        l2 += (double)last[i] * last[i];
        final_l2 += (double)normed[i] * normed[i];
    }
    float logit0 = 0.f, logit_eos = 0.f;
    assert(rudy_native_compute_logit(&model->base, normed, 0, &logit0));
    assert(rudy_native_compute_logit(&model->base, normed, 124900, &logit_eos));
    assert(isfinite(logit0) && isfinite(logit_eos));
    assert(fabs(sqrt(l2) - k_lfm3_full24_last_l2) <=
           2e-4 * (1.0 + k_lfm3_full24_last_l2));
    assert(fabs(sqrt(final_l2) - k_lfm3_full24_final_l2) <=
           2e-4 * (1.0 + k_lfm3_full24_final_l2));
    assert(fabs((double)logit0 - k_lfm3_full24_logit0) <=
           2e-4 * (1.0 + fabs(k_lfm3_full24_logit0)));
    assert(fabs((double)logit_eos - k_lfm3_full24_eos) <=
           2e-4 * (1.0 + fabs(k_lfm3_full24_eos)));
    printf("[PASS] independent NumPy GGUF 24-layer, hidden, final norm, logits parity\n");
    printf("[PASS] 24 real layers: 13 conv, 5 SWA, 6 global, 24 FFN\n");
    printf("       last L2=%.9g final L2=%.9g, logit[0]=%.9g EOS=%.9g elapsed_cpu_s=%.4g\n",
           sqrt(l2), sqrt(final_l2), (double)logit0, (double)logit_eos,
           elapsed);
    assert(rudy_lfm3_forward_session_reset(session));
    assert(session->next_token == 0 && session->attention_states[2].cached_tokens == 0);
    assert(session->conv_state->layers[0].valid_count == 0);
    rudy_lfm3_forward_session_free(session);
    assert(session->model == NULL && session->conv_state == NULL);
    rudy_lfm3_descriptor_free(model);
    free(session);
    free(model);
}

void testNativeLFM3ForwardSuite(void) {
    printf("\n=== Native LFM3 R8-D3 24-Layer Forward Suite ===\n");
    test_lfm3_real_24_layer_one_token();
    printf("=== Native LFM3 R8-D3 Forward Suite: PASS ===\n\n");
}
