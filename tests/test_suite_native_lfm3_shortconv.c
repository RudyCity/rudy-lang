#include "rudy/ai/native/lfm3_shortconv.h"
#include "rudy/ai/native/lfm3.h"
#include "rudy/ai/native/cpu/scalar.h"
#include "test_suites.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <io.h>
#define access _access
#else
#include <unistd.h>
#endif

#include "fixtures/lfm3_shortconv_real_vectors.inc"

static const char* get_real_lfm3_gguf_path(void) {
    const char* env_path = getenv("RUDY_LFM3_GGUF_PATH");
    if (!env_path || !env_path[0]) {
        env_path = getenv("LFM3_GGUF_PATH");
    }
    if (env_path && env_path[0]) {
        return env_path;
    }
#ifdef _WIN32
    return "G:\\project\\cika\\build\\lfm3_rudy\\LFM3-1.7B-Q4_K_M.gguf";
#else
    return "/mnt/g/project/cika/build/lfm3_rudy/LFM3-1.7B-Q4_K_M.gguf";
#endif
}

static bool is_real_lfm3_fixture_required(void) {
    const char* req = getenv("LFM3_REAL_GGUF_REQUIRED");
    if (!req || !req[0]) {
        req = getenv("RUDY_LFM3_REQUIRED");
    }
    return req && (strcmp(req, "1") == 0 || strcmp(req, "true") == 0 || strcmp(req, "TRUE") == 0);
}

/* 1. Topology & Lifecycle Tests */
static void test_lfm3_shortconv_topology_and_lifecycle(void) {
    printf("[RUN ] test_lfm3_shortconv_topology_and_lifecycle\n");

    /* Verify mapping for all 24 layers */
    static const int expected_slots[24] = {
        0,   1,  -1,   2,  -1,   3,  -1,   4,
       -1,   5,  -1,   6,  -1,   7,  -1,   8,
       -1,   9,  -1,  10,  -1,  11,  -1,  12
    };

    for (uint32_t i = 0; i < 24; ++i) {
        int slot = rudy_lfm3_conv_layer_to_slot(i);
        assert(slot == expected_slots[i]);
        if (slot >= 0) {
            assert((uint32_t)slot < RUDY_LFM3_CONV_LAYER_COUNT);
            assert(rudy_lfm3_conv_slot_to_layer((uint32_t)slot) == i);
        }
    }

    assert(rudy_lfm3_conv_layer_to_slot(24) == -1);
    assert(rudy_lfm3_conv_layer_to_slot(999) == -1);
    assert(rudy_lfm3_conv_slot_to_layer(13) == UINT32_MAX);

    /* Allocate state on heap to prevent stack overflow (state is ~745 KB) */
    RudyLFM3ShortConvState* state = (RudyLFM3ShortConvState*)calloc(1, sizeof(RudyLFM3ShortConvState));
    RudyLFM3ShortConvState* checkpoint = (RudyLFM3ShortConvState*)calloc(1, sizeof(RudyLFM3ShortConvState));
    assert(state && checkpoint);

    rudy_lfm3_shortconv_state_init(state);
    assert(state->lifecycle == RUDY_LFM3_SHORTCONV_ACTIVE);
    assert(state->magic == RUDY_LFM3_SHORTCONV_STATE_MAGIC);

    /* Fill layer 0 with test pattern */
    for (size_t i = 0; i < RUDY_LFM3_SHORTCONV_SLOTS_PER_LAYER; ++i) {
        state->layers[0].slots[i] = (float)(i + 1);
    }
    state->layers[0].valid_count = 7;

    /* Checkpoint and restore */
    assert(rudy_lfm3_shortconv_state_checkpoint(state, checkpoint));
    assert(checkpoint->lifecycle == RUDY_LFM3_SHORTCONV_ACTIVE);
    assert(checkpoint->layers[0].valid_count == 7);
    assert(checkpoint->layers[0].slots[0] == 1.0f);

    /* Mutate and verify restore restores original state */
    state->layers[0].slots[0] = 999.0f;
    state->layers[0].valid_count = 1;
    assert(rudy_lfm3_shortconv_state_restore(state, checkpoint));
    assert(state->layers[0].slots[0] == 1.0f);
    assert(state->layers[0].valid_count == 7);

    /* Reset layer 0 */
    assert(rudy_lfm3_shortconv_state_reset_layer(state, 0));
    assert(state->layers[0].slots[0] == 0.0f);
    assert(!rudy_lfm3_shortconv_state_reset_layer(state, 2)); /* layer 2 is attention */

    /* Reset whole state */
    state->layers[1].slots[5] = 42.0f;
    assert(rudy_lfm3_shortconv_state_reset(state));
    assert(state->layers[1].slots[5] == 0.0f);

    /* Free state */
    rudy_lfm3_shortconv_state_free(state);
    assert(state->lifecycle == RUDY_LFM3_SHORTCONV_FREED);
    assert(!rudy_lfm3_shortconv_state_reset(state));
    assert(!rudy_lfm3_shortconv_state_checkpoint(state, checkpoint));

    free(state);
    free(checkpoint);
    printf("[PASS] test_lfm3_shortconv_topology_and_lifecycle\n");
}

/* 2. Causal Depthwise Conv Synthetic Oracle Tests */
static void test_lfm3_shortconv_causal_conv1d_synthetic_oracle(void) {
    printf("[RUN ] test_lfm3_shortconv_causal_conv1d_synthetic_oracle\n");

    /* Define a known 7-tap filter for all 2048 channels:
     * w[0]=0.1, w[1]=0.2, w[2]=0.3, w[3]=0.4, w[4]=0.5, w[5]=0.6, w[6]=0.7
     */
    float* conv_w = (float*)malloc(RUDY_LFM3_SHORTCONV_KERNEL_WIDTH * RUDY_LFM3_SHORTCONV_CHANNELS * sizeof(float));
    float* state_slots = (float*)calloc(RUDY_LFM3_SHORTCONV_SLOTS_PER_LAYER, sizeof(float));
    assert(conv_w && state_slots);

    for (uint32_t c = 0; c < RUDY_LFM3_SHORTCONV_CHANNELS; ++c) {
        for (int k = 0; k < RUDY_LFM3_SHORTCONV_KERNEL_WIDTH; ++k) {
            conv_w[c * 7 + k] = (float)(k + 1) * 0.1f;
        }
    }
    uint32_t valid_count = 0;

    /* Step 0: Input token x0 = 1.0f on all channels */
    float u0[RUDY_LFM3_SHORTCONV_CHANNELS];
    for (uint32_t c = 0; c < RUDY_LFM3_SHORTCONV_CHANNELS; ++c) u0[c] = 1.0f;
    float v0[RUDY_LFM3_SHORTCONV_CHANNELS];
    assert(rudy_lfm3_causal_conv1d_step(u0, conv_w, state_slots, &valid_count, v0));
    assert(valid_count == 1);
    /* For step 0, state was all 0, so output must be x0 * w[6] = 1.0 * 0.7 = 0.7 */
    for (uint32_t c = 0; c < RUDY_LFM3_SHORTCONV_CHANNELS; ++c) {
        assert(fabsf(v0[c] - 0.7f) < 1e-6f);
    }

    /* Step 1: Input token x1 = 2.0f on all channels */
    float u1[RUDY_LFM3_SHORTCONV_CHANNELS];
    for (uint32_t c = 0; c < RUDY_LFM3_SHORTCONV_CHANNELS; ++c) u1[c] = 2.0f;
    float v1[RUDY_LFM3_SHORTCONV_CHANNELS];
    assert(rudy_lfm3_causal_conv1d_step(u1, conv_w, state_slots, &valid_count, v1));
    assert(valid_count == 2);
    /* Step 1 output: x0 * w[5] + x1 * w[6] = 1.0 * 0.6 + 2.0 * 0.7 = 0.6 + 1.4 = 2.0 */
    for (uint32_t c = 0; c < RUDY_LFM3_SHORTCONV_CHANNELS; ++c) {
        assert(fabsf(v1[c] - 2.0f) < 1e-6f);
    }

    /* Step 2..6: Input tokens x2=3.0, x3=4.0, x4=5.0, x5=6.0, x6=7.0 */
    for (int t = 2; t <= 6; ++t) {
        float ut[RUDY_LFM3_SHORTCONV_CHANNELS];
        for (uint32_t c = 0; c < RUDY_LFM3_SHORTCONV_CHANNELS; ++c) ut[c] = (float)(t + 1);
        float vt[RUDY_LFM3_SHORTCONV_CHANNELS];
        assert(rudy_lfm3_causal_conv1d_step(ut, conv_w, state_slots, &valid_count, vt));
    }
    assert(valid_count == 7);

    /* Step 6 output has all 7 taps active */
    float u6[RUDY_LFM3_SHORTCONV_CHANNELS];
    for (uint32_t c = 0; c < RUDY_LFM3_SHORTCONV_CHANNELS; ++c) u6[c] = 8.0f;
    float v7[RUDY_LFM3_SHORTCONV_CHANNELS];
    assert(rudy_lfm3_causal_conv1d_step(u6, conv_w, state_slots, &valid_count, v7));
    assert(valid_count == 7);
    /* For token 8 (t=7), x0=1.0 is discarded, taps are 2..8:
     * sum_{k=0..6} (k+1)*0.1 * (k+2) = 0.1 * 168 = 16.8
     */
    for (uint32_t c = 0; c < RUDY_LFM3_SHORTCONV_CHANNELS; ++c) {
        assert(fabsf(v7[c] - 16.8f) < 1e-5f);
    }

    /* Verify Sequence Convolution vs Step-by-Step equivalence */
    float* seq_u = (float*)malloc(4 * RUDY_LFM3_SHORTCONV_CHANNELS * sizeof(float));
    float* seq_v = (float*)malloc(4 * RUDY_LFM3_SHORTCONV_CHANNELS * sizeof(float));
    float* seq_state = (float*)calloc(RUDY_LFM3_SHORTCONV_SLOTS_PER_LAYER, sizeof(float));
    float* step_state = (float*)calloc(RUDY_LFM3_SHORTCONV_SLOTS_PER_LAYER, sizeof(float));
    assert(seq_u && seq_v && seq_state && step_state);

    for (int t = 0; t < 4; ++t) {
        for (uint32_t c = 0; c < RUDY_LFM3_SHORTCONV_CHANNELS; ++c) {
            seq_u[t * RUDY_LFM3_SHORTCONV_CHANNELS + c] = (float)(t * 10 + (c % 17) - 8);
        }
    }

    uint32_t seq_valid = 0;
    assert(rudy_lfm3_causal_conv1d_sequence(seq_u, 4, conv_w, seq_state, &seq_valid, seq_v));
    assert(seq_valid == 4);

    uint32_t step_valid = 0;
    for (int t = 0; t < 4; ++t) {
        float step_out[RUDY_LFM3_SHORTCONV_CHANNELS];
        assert(rudy_lfm3_causal_conv1d_step(seq_u + t * RUDY_LFM3_SHORTCONV_CHANNELS,
                                           conv_w, step_state, &step_valid, step_out));
        for (uint32_t c = 0; c < RUDY_LFM3_SHORTCONV_CHANNELS; ++c) {
            float diff = fabsf(seq_v[t * RUDY_LFM3_SHORTCONV_CHANNELS + c] - step_out[c]);
            assert(diff < 1e-6f);
        }
    }
    assert(memcmp(seq_state, step_state, RUDY_LFM3_SHORTCONV_SLOTS_PER_LAYER * sizeof(float)) == 0);

    free(conv_w);
    free(state_slots);
    free(seq_u);
    free(seq_v);
    free(seq_state);
    free(step_state);
    printf("[PASS] test_lfm3_shortconv_causal_conv1d_synthetic_oracle\n");
}

/* 3. Pure F32 Synthetic ShortConv Pipeline Oracle Tests */
static void test_lfm3_shortconv_f32_synthetic_oracle(void) {
    printf("[RUN ] test_lfm3_shortconv_f32_synthetic_oracle\n");

    /* Deterministic synthetic weights */
    float* in_proj_w = (float*)malloc(RUDY_LFM3_SHORTCONV_IN_PROJ_DIM * RUDY_LFM3_SHORTCONV_CHANNELS * sizeof(float));
    float* conv_w = (float*)malloc(RUDY_LFM3_SHORTCONV_KERNEL_WIDTH * RUDY_LFM3_SHORTCONV_CHANNELS * sizeof(float));
    float* out_proj_w = (float*)malloc(RUDY_LFM3_SHORTCONV_OUT_PROJ_DIM * RUDY_LFM3_SHORTCONV_CHANNELS * sizeof(float));
    float* state_slots = (float*)calloc(RUDY_LFM3_SHORTCONV_SLOTS_PER_LAYER, sizeof(float));
    assert(in_proj_w && conv_w && out_proj_w && state_slots);

    for (size_t i = 0; i < (size_t)RUDY_LFM3_SHORTCONV_IN_PROJ_DIM * RUDY_LFM3_SHORTCONV_CHANNELS; ++i) {
        in_proj_w[i] = (float)((int)((i * 31u) % 47u) - 23) / 1000.0f;
    }
    for (size_t i = 0; i < (size_t)RUDY_LFM3_SHORTCONV_KERNEL_WIDTH * RUDY_LFM3_SHORTCONV_CHANNELS; ++i) {
        conv_w[i] = (float)((int)((i * 17u) % 19u) - 9) / 500.0f;
    }
    for (size_t i = 0; i < (size_t)RUDY_LFM3_SHORTCONV_OUT_PROJ_DIM * RUDY_LFM3_SHORTCONV_CHANNELS; ++i) {
        out_proj_w[i] = (float)((int)((i * 13u) % 29u) - 14) / 1000.0f;
    }
    uint32_t valid_count = 0;

    /* Step 0 forward */
    float x0[RUDY_LFM3_SHORTCONV_CHANNELS];
    for (uint32_t c = 0; c < RUDY_LFM3_SHORTCONV_CHANNELS; ++c) {
        x0[c] = (float)((int)(c % 23) - 11) / 100.0f;
    }
    float out0[RUDY_LFM3_SHORTCONV_OUT_PROJ_DIM];
    assert(rudy_lfm3_shortconv_f32_step(in_proj_w, conv_w, out_proj_w, state_slots, &valid_count, x0, out0));
    assert(valid_count == 1);

    /* Verify non-zero and finite */
    double norm0 = 0.0;
    for (uint32_t i = 0; i < RUDY_LFM3_SHORTCONV_OUT_PROJ_DIM; ++i) {
        assert(isfinite(out0[i]));
        norm0 += (double)out0[i] * (double)out0[i];
    }
    norm0 = sqrt(norm0);
    printf("       Synthetic F32 step 0 norm0 = %.9e\n", norm0);
    assert(norm0 > 1e-12);

    /* Step 1 forward */
    float x1[RUDY_LFM3_SHORTCONV_CHANNELS];
    for (uint32_t c = 0; c < RUDY_LFM3_SHORTCONV_CHANNELS; ++c) {
        x1[c] = (float)((int)((c * 7) % 31) - 15) / 100.0f;
    }
    float out1[RUDY_LFM3_SHORTCONV_OUT_PROJ_DIM];
    assert(rudy_lfm3_shortconv_f32_step(in_proj_w, conv_w, out_proj_w, state_slots, &valid_count, x1, out1));
    assert(valid_count == 2);

    /* Verify sequence forward equivalence */
    float seq_x[2 * RUDY_LFM3_SHORTCONV_CHANNELS];
    memcpy(seq_x, x0, sizeof(x0));
    memcpy(seq_x + RUDY_LFM3_SHORTCONV_CHANNELS, x1, sizeof(x1));
    float seq_out[2 * RUDY_LFM3_SHORTCONV_OUT_PROJ_DIM];

    float* seq_state = (float*)calloc(RUDY_LFM3_SHORTCONV_SLOTS_PER_LAYER, sizeof(float));
    assert(seq_state);
    uint32_t seq_valid = 0;
    assert(rudy_lfm3_shortconv_f32_sequence(in_proj_w, conv_w, out_proj_w, seq_state, &seq_valid, seq_x, 2, seq_out));
    assert(seq_valid == 2);

    for (uint32_t i = 0; i < RUDY_LFM3_SHORTCONV_OUT_PROJ_DIM; ++i) {
        assert(fabsf(seq_out[i] - out0[i]) < 1e-6f);
        assert(fabsf(seq_out[RUDY_LFM3_SHORTCONV_OUT_PROJ_DIM + i] - out1[i]) < 1e-6f);
    }
    assert(memcmp(seq_state, state_slots, RUDY_LFM3_SHORTCONV_SLOTS_PER_LAYER * sizeof(float)) == 0);

    /* Test rollback on NaN input */
    float* backup_slots = (float*)malloc(RUDY_LFM3_SHORTCONV_SLOTS_PER_LAYER * sizeof(float));
    assert(backup_slots);
    memcpy(backup_slots, state_slots, RUDY_LFM3_SHORTCONV_SLOTS_PER_LAYER * sizeof(float));
    uint32_t prev_valid = valid_count;

    float bad_x[RUDY_LFM3_SHORTCONV_CHANNELS];
    memcpy(bad_x, x0, sizeof(x0));
    bad_x[42] = (float)NAN;
    float bad_out[RUDY_LFM3_SHORTCONV_OUT_PROJ_DIM];
    assert(!rudy_lfm3_shortconv_f32_step(in_proj_w, conv_w, out_proj_w, state_slots, &valid_count, bad_x, bad_out));
    assert(valid_count == prev_valid);
    assert(memcmp(state_slots, backup_slots, RUDY_LFM3_SHORTCONV_SLOTS_PER_LAYER * sizeof(float)) == 0);

    free(in_proj_w);
    free(conv_w);
    free(out_proj_w);
    free(state_slots);
    free(seq_state);
    free(backup_slots);
    printf("[PASS] test_lfm3_shortconv_f32_synthetic_oracle\n");
}

/* 4. Fail-closed and Boundary Negative Defense Tests */
static void test_lfm3_shortconv_negative_and_fail_closed(void) {
    printf("[RUN ] test_lfm3_shortconv_negative_and_fail_closed\n");

    float dummy[2048] = {0};
    float out[2048] = {0};

    /* Null checks */
    assert(!rudy_lfm3_causal_conv1d_step(NULL, dummy, dummy, NULL, out));
    assert(!rudy_lfm3_causal_conv1d_step(dummy, NULL, dummy, NULL, out));
    assert(!rudy_lfm3_causal_conv1d_step(dummy, dummy, NULL, NULL, out));
    assert(!rudy_lfm3_causal_conv1d_step(dummy, dummy, dummy, NULL, NULL));
    assert(!rudy_lfm3_causal_conv1d_sequence(dummy, 0, dummy, dummy, NULL, out));
    assert(!rudy_lfm3_causal_conv1d_sequence(dummy, 1000000, dummy, dummy, NULL, out));

    /* Model forward null checks */
    RudyLFM3ConvLayerWeights bad_w;
    memset(&bad_w, 0, sizeof(bad_w));
    RudyLFM3ShortConvState* state = (RudyLFM3ShortConvState*)calloc(1, sizeof(RudyLFM3ShortConvState));
    assert(state);
    rudy_lfm3_shortconv_state_init(state);

    assert(!rudy_lfm3_shortconv_forward_step(NULL, state, 0, dummy, out));
    assert(!rudy_lfm3_shortconv_forward_step(&bad_w, state, 0, dummy, out));
    assert(!rudy_lfm3_shortconv_forward_step(&bad_w, state, 0, NULL, out));
    assert(!rudy_lfm3_shortconv_forward_step(&bad_w, state, 0, dummy, NULL));

    /* Attention layer rejected (layer 2 is attention) */
    assert(!rudy_lfm3_shortconv_forward_step(&bad_w, state, 2, dummy, out));
    assert(!rudy_lfm3_shortconv_forward_step(&bad_w, state, 24, dummy, out));

    /* Uninitialized / freed state rejected */
    RudyLFM3ShortConvState dead_state;
    memset(&dead_state, 0, sizeof(dead_state));
    assert(!rudy_lfm3_shortconv_state_reset(&dead_state));

    rudy_lfm3_shortconv_state_free(state);
    assert(!rudy_lfm3_shortconv_forward_step(&bad_w, state, 0, dummy, out));

    free(state);
    printf("[PASS] test_lfm3_shortconv_negative_and_fail_closed\n");
}

/* 5. Real GGUF Layer 0 Microparity Tests Against Independent Oracle */
static void test_lfm3_shortconv_real_gguf_layer0_microparity(void) {
    printf("[RUN ] test_lfm3_shortconv_real_gguf_layer0_microparity (Real 1.1GB GGUF)\n");

    const char* path = get_real_lfm3_gguf_path();
    if (access(path, 0) != 0) {
        assert(!is_real_lfm3_fixture_required() && "Required LFM3 GGUF missing");
        printf("[SKIP] real LFM3 GGUF unavailable\n");
        return;
    }

    RudyLFM3ModelDescriptor desc;
    rudy_lfm3_descriptor_init(&desc);
    assert(rudy_lfm3_descriptor_load(path, &desc));
    assert(desc.is_fully_validated);

    /* Layer 0 is ShortConv */
    const RudyLFM3ConvLayerWeights* layer0 = &desc.layers[0].conv;
    assert(layer0->is_valid);
    assert(layer0->layer_idx == 0);

    /* Read token embeddings 0 and 1 */
    float emb0[RUDY_LFM3_SHORTCONV_CHANNELS];
    float emb1[RUDY_LFM3_SHORTCONV_CHANNELS];
    assert(rudy_native_lookup_embedding(&desc.base, 0, emb0, RUDY_LFM3_SHORTCONV_CHANNELS));
    assert(rudy_native_lookup_embedding(&desc.base, 1, emb1, RUDY_LFM3_SHORTCONV_CHANNELS));

    /* Normalize emb0 with attn_norm */
    float norm_emb0[RUDY_LFM3_SHORTCONV_CHANNELS];
    assert(rudy_native_scalar_rmsnorm(emb0,
                                     (const float*)layer0->attn_norm.data_ptr,
                                     norm_emb0,
                                     RUDY_LFM3_SHORTCONV_CHANNELS,
                                     RUDY_LFM3_RMS_EPS));

    /* Initialize sequence state on heap */
    RudyLFM3ShortConvState* state = (RudyLFM3ShortConvState*)calloc(1, sizeof(RudyLFM3ShortConvState));
    assert(state);
    rudy_lfm3_shortconv_state_init(state);

    /* Step 0: forward step on norm_emb0 */
    float out0[RUDY_LFM3_SHORTCONV_OUT_PROJ_DIM];
    assert(rudy_lfm3_shortconv_forward_step(layer0, state, 0, norm_emb0, out0));
    assert(state->layers[0].valid_count == 1);

    /* Verify Step 0 out_proj against independent oracle:
     * Check L2 norm and first 8 values
     */
    double norm2_0 = 0.0;
    for (uint32_t i = 0; i < RUDY_LFM3_SHORTCONV_OUT_PROJ_DIM; ++i) {
        norm2_0 += (double)out0[i] * (double)out0[i];
    }
    norm2_0 = sqrt(norm2_0);
    double expected_norm2_0 = (double)K_LFM3_SC_STEP0_OUT_NORM2;
    double rel_err_norm0 = fabs(norm2_0 - expected_norm2_0) / expected_norm2_0;
    printf("       Step 0 out_proj L2 norm: %.7f (expected %.7f, rel error: %.2e)\n",
           norm2_0, expected_norm2_0, rel_err_norm0);
    assert(rel_err_norm0 < 2e-3); /* within 0.2% across full 2-stage Q4_K dot pipeline */

    for (int i = 0; i < 8; ++i) {
        float diff = fabsf(out0[i] - k_lfm3_sc_step_0_out_first8[i]);
        float tol = 5e-4f * (1.0f + fabsf(k_lfm3_sc_step_0_out_first8[i]));
        assert(diff <= tol);
    }

    /* Normalize emb1 with attn_norm */
    float norm_emb1[RUDY_LFM3_SHORTCONV_CHANNELS];
    assert(rudy_native_scalar_rmsnorm(emb1,
                                     (const float*)layer0->attn_norm.data_ptr,
                                     norm_emb1,
                                     RUDY_LFM3_SHORTCONV_CHANNELS,
                                     RUDY_LFM3_RMS_EPS));

    /* Step 1: forward step on norm_emb1 with state carried over from step 0 */
    float out1[RUDY_LFM3_SHORTCONV_OUT_PROJ_DIM];
    assert(rudy_lfm3_shortconv_forward_step(layer0, state, 0, norm_emb1, out1));
    assert(state->layers[0].valid_count == 2);

    double norm2_1 = 0.0;
    for (uint32_t i = 0; i < RUDY_LFM3_SHORTCONV_OUT_PROJ_DIM; ++i) {
        norm2_1 += (double)out1[i] * (double)out1[i];
    }
    norm2_1 = sqrt(norm2_1);
    double expected_norm2_1 = (double)K_LFM3_SC_STEP1_OUT_NORM2;
    double rel_err_norm1 = fabs(norm2_1 - expected_norm2_1) / expected_norm2_1;
    printf("       Step 1 out_proj L2 norm: %.7f (expected %.7f, rel error: %.2e)\n",
           norm2_1, expected_norm2_1, rel_err_norm1);
    assert(rel_err_norm1 < 2e-3);

    for (int i = 0; i < 8; ++i) {
        float diff = fabsf(out1[i] - k_lfm3_sc_step_1_out_first8[i]);
        float tol = 5e-4f * (1.0f + fabsf(k_lfm3_sc_step_1_out_first8[i]));
        assert(diff <= tol);
    }

    /* Sequence prefill of 2 tokens [norm_emb0, norm_emb1] */
    float seq_in[2 * RUDY_LFM3_SHORTCONV_CHANNELS];
    memcpy(seq_in, norm_emb0, sizeof(norm_emb0));
    memcpy(seq_in + RUDY_LFM3_SHORTCONV_CHANNELS, norm_emb1, sizeof(norm_emb1));

    float seq_out[2 * RUDY_LFM3_SHORTCONV_OUT_PROJ_DIM];
    RudyLFM3ShortConvState* seq_state = (RudyLFM3ShortConvState*)calloc(1, sizeof(RudyLFM3ShortConvState));
    assert(seq_state);
    rudy_lfm3_shortconv_state_init(seq_state);

    assert(rudy_lfm3_shortconv_forward_sequence(layer0, seq_state, 0, seq_in, 2, seq_out));
    assert(seq_state->layers[0].valid_count == 2);

    /* Verify sequence output exactly matches step-by-step outputs */
    for (uint32_t i = 0; i < RUDY_LFM3_SHORTCONV_OUT_PROJ_DIM; ++i) {
        assert(fabsf(seq_out[i] - out0[i]) < 1e-6f);
        assert(fabsf(seq_out[RUDY_LFM3_SHORTCONV_OUT_PROJ_DIM + i] - out1[i]) < 1e-6f);
    }
    assert(memcmp(&seq_state->layers[0], &state->layers[0], sizeof(RudyLFM3ShortConvLayerState)) == 0);

    /* Test complete ShortConv Block step (sandwich norm + residual) */
    RudyLFM3ShortConvState* block_state = (RudyLFM3ShortConvState*)calloc(1, sizeof(RudyLFM3ShortConvState));
    assert(block_state);
    rudy_lfm3_shortconv_state_init(block_state);

    float block_res0[RUDY_LFM3_SHORTCONV_CHANNELS];
    assert(rudy_lfm3_shortconv_block_step(layer0, block_state, 0, RUDY_LFM3_RMS_EPS, emb0, block_res0));
    for (int i = 0; i < 8; ++i) {
        float diff = fabsf(block_res0[i] - k_lfm3_sc_step_0_res_first8[i]);
        float tol = 5e-4f * (1.0f + fabsf(k_lfm3_sc_step_0_res_first8[i]));
        assert(diff <= tol);
    }

    float block_res1[RUDY_LFM3_SHORTCONV_CHANNELS];
    assert(rudy_lfm3_shortconv_block_step(layer0, block_state, 0, RUDY_LFM3_RMS_EPS, emb1, block_res1));
    for (int i = 0; i < 8; ++i) {
        float diff = fabsf(block_res1[i] - k_lfm3_sc_step_1_res_first8[i]);
        float tol = 5e-4f * (1.0f + fabsf(k_lfm3_sc_step_1_res_first8[i]));
        assert(diff <= tol);
    }

    rudy_lfm3_shortconv_state_free(state);
    rudy_lfm3_shortconv_state_free(seq_state);
    rudy_lfm3_shortconv_state_free(block_state);
    free(state);
    free(seq_state);
    free(block_state);
    rudy_lfm3_descriptor_free(&desc);

    printf("[PASS] test_lfm3_shortconv_real_gguf_layer0_microparity (Step 0 & 1 & Sequence)\n");
}

void testNativeLFM3ShortConvSuite(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    printf("\n=== Running Native LFM3-1.7B ShortConv Kernel Suite (Phase R8-D1) ===\n");
    test_lfm3_shortconv_topology_and_lifecycle();
    test_lfm3_shortconv_causal_conv1d_synthetic_oracle();
    test_lfm3_shortconv_f32_synthetic_oracle();
    test_lfm3_shortconv_negative_and_fail_closed();
    test_lfm3_shortconv_real_gguf_layer0_microparity();
    printf("=== Native LFM3-1.7B ShortConv Kernel Suite: ALL TESTS PASSED ===\n\n");
}
