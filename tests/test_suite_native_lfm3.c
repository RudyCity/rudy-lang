#include "rudy/ai/native/lfm3.h"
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

static const char* REAL_LFM3_GGUF_PATH = "G:\\project\\cika\\build\\lfm3_rudy\\LFM3-1.7B-Q4_K_M.gguf";

static void test_lfm3_topology_helpers(void) {
    printf("[RUN ] test_lfm3_topology_helpers\n");

    /* 1. Validate all 24 layers */
    size_t conv_count = 0;
    size_t global_attn_count = 0;
    size_t swa_count = 0;

    for (uint32_t i = 0; i < RUDY_LFM3_LAYER_COUNT; ++i) {
        RudyLFM3LayerType t = rudy_lfm3_expected_layer_type(i);
        if (i == 0 || (i % 2 == 1)) {
            assert(t == RUDY_LFM3_LAYER_CONV);
            assert(rudy_lfm3_is_conv_layer(i));
            assert(!rudy_lfm3_is_attn_layer(i));
            assert(!rudy_lfm3_is_swa_layer(i));
            assert(strcmp(rudy_lfm3_layer_type_name(t), "conv") == 0);
            conv_count++;
        } else if (i % 4 == 0) {
            assert(t == RUDY_LFM3_LAYER_ATTN_SWA);
            assert(!rudy_lfm3_is_conv_layer(i));
            assert(rudy_lfm3_is_attn_layer(i));
            assert(rudy_lfm3_is_swa_layer(i));
            assert(strcmp(rudy_lfm3_layer_type_name(t), "attn_swa") == 0);
            swa_count++;
        } else {
            assert(t == RUDY_LFM3_LAYER_ATTN_GLOBAL);
            assert(!rudy_lfm3_is_conv_layer(i));
            assert(rudy_lfm3_is_attn_layer(i));
            assert(!rudy_lfm3_is_swa_layer(i));
            assert(strcmp(rudy_lfm3_layer_type_name(t), "attn_global") == 0);
            global_attn_count++;
        }
    }

    assert(conv_count == RUDY_LFM3_CONV_LAYER_COUNT);       /* 13 */
    assert(swa_count == RUDY_LFM3_SWA_LAYER_COUNT);         /* 5 */
    assert(global_attn_count == RUDY_LFM3_GLOBAL_ATTN_LAYER_COUNT); /* 6 */
    assert(swa_count + global_attn_count == RUDY_LFM3_ATTN_LAYER_COUNT); /* 11 */

    /* 2. Boundary / out-of-range checks */
    assert(rudy_lfm3_expected_layer_type(24) == RUDY_LFM3_LAYER_UNKNOWN);
    assert(rudy_lfm3_expected_layer_type(100) == RUDY_LFM3_LAYER_UNKNOWN);
    assert(!rudy_lfm3_is_conv_layer(24));
    assert(!rudy_lfm3_is_attn_layer(24));
    assert(!rudy_lfm3_is_swa_layer(24));
    assert(strcmp(rudy_lfm3_layer_type_name(RUDY_LFM3_LAYER_UNKNOWN), "unknown") == 0);

    printf("[PASS] test_lfm3_topology_helpers (13 conv, 5 SWA, 6 global attn, exact boundaries)\n");
}

static void test_lfm3_fail_closed_inputs(void) {
    printf("[RUN ] test_lfm3_fail_closed_inputs\n");

    RudyLFM3ModelDescriptor desc;
    rudy_lfm3_descriptor_init(&desc);

    /* NULL / empty checks */
    assert(!rudy_lfm3_descriptor_load(NULL, &desc));
    assert(!rudy_lfm3_descriptor_load("", &desc));
    assert(!rudy_lfm3_descriptor_load("non_existent_file.gguf", &desc));
    assert(!desc.is_fully_validated);

    /* Descriptor free on NULL is safe */
    rudy_lfm3_descriptor_free(NULL);
    rudy_lfm3_descriptor_free(&desc);

    /* Validate on uninitialized / NULL */
    assert(!rudy_lfm3_descriptor_validate(NULL));
    assert(!rudy_lfm3_descriptor_validate(&desc));
    assert(!rudy_lfm3_validate_metadata(NULL));
    assert(!rudy_lfm3_validate_inventory(NULL));
    assert(!rudy_lfm3_validate_layer_topology(NULL));

    /* Diagnostics on invalid */
    char buf[256];
    assert(!rudy_lfm3_descriptor_diagnostics(NULL, buf, sizeof(buf)));
    assert(!rudy_lfm3_descriptor_diagnostics(&desc, NULL, sizeof(buf)));
    assert(!rudy_lfm3_descriptor_diagnostics(&desc, buf, 0));

    printf("[PASS] test_lfm3_fail_closed_inputs (NULL pointers, non-existent files, uninitialized descriptors)\n");
}

static void test_lfm3_corrupted_gguf_rejection(void) {
    printf("[RUN ] test_lfm3_corrupted_gguf_rejection\n");

    const char* bad_magic_file = "test_lfm3_bad_magic.tmp";
    FILE* f = fopen(bad_magic_file, "wb");
    assert(f != NULL);
    uint32_t bad_magic = 0xDEADBEEF;
    fwrite(&bad_magic, sizeof(bad_magic), 1, f);
    for (int i = 0; i < 64; ++i) fputc(0, f);
    fclose(f);

    RudyLFM3ModelDescriptor desc;
    rudy_lfm3_descriptor_init(&desc);
    assert(!rudy_lfm3_descriptor_load(bad_magic_file, &desc));
    assert(!desc.is_fully_validated);
    remove(bad_magic_file);

    /* Truncated header file (< 32 bytes) */
    const char* trunc_file = "test_lfm3_truncated.tmp";
    f = fopen(trunc_file, "wb");
    assert(f != NULL);
    uint32_t magic = 0x46554747; /* "GGUF" */
    fwrite(&magic, sizeof(magic), 1, f);
    fclose(f);

    assert(!rudy_lfm3_descriptor_load(trunc_file, &desc));
    assert(!desc.is_fully_validated);
    remove(trunc_file);

    printf("[PASS] test_lfm3_corrupted_gguf_rejection (bad magic, truncated headers fail closed)\n");
}

static void test_lfm3_real_model_admission(void) {
    printf("[RUN ] test_lfm3_real_model_admission\n");

    if (access(REAL_LFM3_GGUF_PATH, 0) != 0) {
        printf("[SKIP] Real LFM3 model file not found at: %s\n", REAL_LFM3_GGUF_PATH);
        return;
    }

    RudyLFM3ModelDescriptor desc;
    rudy_lfm3_descriptor_init(&desc);

    printf("  Loading & validating real LFM3-1.7B-Q4_K_M descriptor from disk...\n");
    bool load_ok = rudy_lfm3_descriptor_load(REAL_LFM3_GGUF_PATH, &desc);
    assert(load_ok);
    assert(desc.is_fully_validated);
    assert(desc.base.is_tensor_bound);

    /* 1. Verify Model Metadata */
    assert(strcmp(desc.base.registry.architecture, RUDY_LFM3_ARCH_NAME) == 0);
    assert(strcmp(desc.model_name, RUDY_LFM3_EXPECTED_NAME) == 0);
    assert(desc.block_count == RUDY_LFM3_LAYER_COUNT);
    assert(desc.context_length == RUDY_LFM3_CONTEXT_LENGTH);
    assert(desc.embedding_length == RUDY_LFM3_EMBEDDING_DIM);
    assert(desc.feed_forward_length == RUDY_LFM3_FFN_DIM);
    assert(desc.head_count == RUDY_LFM3_HEAD_COUNT);
    assert(desc.head_count_kv_attn == RUDY_LFM3_HEAD_COUNT_KV);
    assert(desc.head_dim == RUDY_LFM3_HEAD_DIM);
    assert(desc.rope_dim == RUDY_LFM3_ROPE_DIM);
    assert(desc.sliding_window == RUDY_LFM3_SLIDING_WINDOW);
    assert(desc.shortconv_l_cache == RUDY_LFM3_SHORTCONV_L_CACHE);
    assert(fabsf(desc.rope_freq_base - RUDY_LFM3_ROPE_FREQ_BASE) < 1.0f);
    assert(fabsf(desc.rope_freq_base_swa - RUDY_LFM3_ROPE_FREQ_BASE_SWA) < 1.0f);
    assert(fabsf(desc.layer_norm_rms_epsilon - RUDY_LFM3_RMS_EPS) < 1e-6f);

    /* 2. Verify Tokenizer Metadata Contract */
    assert(strcmp(desc.tokenizer_model, RUDY_LFM3_TOKENIZER_MODEL) == 0);
    assert(strcmp(desc.tokenizer_pre, RUDY_LFM3_TOKENIZER_PRE) == 0);
    assert(desc.bos_token_id == RUDY_LFM3_BOS_TOKEN_ID);
    assert(desc.eos_token_id == RUDY_LFM3_EOS_TOKEN_ID);
    assert(desc.pad_token_id == RUDY_LFM3_PAD_TOKEN_ID);
    assert(desc.add_bos_token == false);
    assert(desc.add_eos_token == false);

    /* 3. Verify Non-Layer Tensors */
    /* Tied LM Head */
    assert(desc.base.has_tied_lm_head == true);
    assert(desc.base.embedding_dim == 2048);
    assert(desc.base.vocab_size == 128000);
    assert(desc.base.token_embd_view.is_valid);
    assert(desc.base.token_embd_view.desc->n_dims == 2);
    assert(desc.base.token_embd_view.desc->dims[0] == 2048);
    assert(desc.base.token_embd_view.desc->dims[1] == 128000);
    assert(desc.base.token_embd_view.desc->quant_type == RUDY_NATIVE_QUANT_Q6_K);

    /* Output Norm */
    assert(desc.base.output_norm_view.is_valid);
    assert(desc.base.output_norm_view.desc->n_dims == 1);
    assert(desc.base.output_norm_view.desc->dims[0] == 2048);
    assert(desc.base.output_norm_view.desc->quant_type == RUDY_NATIVE_QUANT_F32);

    /* RoPE Freqs */
    assert(desc.rope_freqs_view.is_valid);
    assert(desc.rope_freqs_view.desc->n_dims == 1);
    assert(desc.rope_freqs_view.desc->dims[0] == 64);
    assert(desc.rope_freqs_view.desc->quant_type == RUDY_NATIVE_QUANT_F32);

    /* 4. Verify Tensor Inventory and Quantization Breakdown */
    assert(desc.total_tensor_count == RUDY_LFM3_TOTAL_TENSORS); /* 287 */
    assert(desc.conv_layer_count == 13);
    assert(desc.attn_layer_count == 11);
    assert(desc.swa_layer_count == 5);
    assert(desc.global_attn_layer_count == 6);
    assert(desc.q4_k_tensor_count == 136);
    assert(desc.q6_k_tensor_count == 18);
    assert(desc.f32_tensor_count == 133);
    assert(desc.q4_k_tensor_count + desc.q6_k_tensor_count + desc.f32_tensor_count == 287);

    /* 5. Deep Spot Checks across Layer Types */
    /* Layer 0: Conv Block (10 tensors) */
    assert(desc.layers[0].type == RUDY_LFM3_LAYER_CONV);
    assert(desc.layers[0].is_valid);
    const RudyLFM3ConvLayerWeights* c0 = &desc.layers[0].conv;
    assert(c0->is_valid);
    assert(c0->shortconv_conv.is_valid && c0->shortconv_conv.desc->dims[0] == 7 && c0->shortconv_conv.desc->dims[1] == 2048);
    assert(c0->shortconv_in_proj.is_valid && c0->shortconv_in_proj.desc->dims[0] == 2048 && c0->shortconv_in_proj.desc->dims[1] == 6144);
    assert(c0->shortconv_out_proj.is_valid && c0->shortconv_out_proj.desc->dims[0] == 2048 && c0->shortconv_out_proj.desc->dims[1] == 2048);
    assert(c0->ffn_gate.is_valid && c0->ffn_gate.desc->dims[0] == 2048 && c0->ffn_gate.desc->dims[1] == 7680);
    assert(c0->ffn_down.is_valid && c0->ffn_down.desc->dims[0] == 7680 && c0->ffn_down.desc->dims[1] == 2048);
    assert(c0->ffn_down.desc->quant_type == RUDY_NATIVE_QUANT_Q6_K); /* Layer 0 ffn_down is Q6_K */

    /* Layer 2: Attention Global Block (14 tensors) */
    assert(desc.layers[2].type == RUDY_LFM3_LAYER_ATTN_GLOBAL);
    assert(desc.layers[2].is_valid);
    const RudyLFM3AttnLayerWeights* a2 = &desc.layers[2].attn;
    assert(a2->is_valid);
    assert(a2->attn_q.is_valid && a2->attn_q.desc->dims[0] == 2048 && a2->attn_q.desc->dims[1] == 2048);
    assert(a2->attn_k.is_valid && a2->attn_k.desc->dims[0] == 2048 && a2->attn_k.desc->dims[1] == 512);
    assert(a2->attn_v.is_valid && a2->attn_v.desc->dims[0] == 2048 && a2->attn_v.desc->dims[1] == 512);
    assert(a2->attn_gate.is_valid && a2->attn_gate.desc->dims[0] == 2048 && a2->attn_gate.desc->dims[1] == 16);
    assert(a2->attn_output.is_valid && a2->attn_output.desc->dims[0] == 2048 && a2->attn_output.desc->dims[1] == 2048);
    assert(a2->attn_q_norm.is_valid && a2->attn_q_norm.desc->dims[0] == 128);
    assert(a2->attn_k_norm.is_valid && a2->attn_k_norm.desc->dims[0] == 128);

    /* Layer 4: Attention Sliding Window Block (14 tensors) */
    assert(desc.layers[4].type == RUDY_LFM3_LAYER_ATTN_SWA);
    assert(desc.layers[4].is_valid);

    /* Layer 23: Final Conv Block */
    assert(desc.layers[23].type == RUDY_LFM3_LAYER_CONV);
    assert(desc.layers[23].is_valid);

    /* 6. Verify Diagnostics Formatter */
    char diag_buf[4096];
    bool diag_ok = rudy_lfm3_descriptor_diagnostics(&desc, diag_buf, sizeof(diag_buf));
    assert(diag_ok);
    assert(strstr(diag_buf, "LFM3 Architecture Descriptor Diagnostics:") != NULL);
    assert(strstr(diag_buf, "YES (FAIL-CLOSED PASS)") != NULL);
    assert(strstr(diag_buf, "Total Tensors         : 287") != NULL);
    assert(strstr(diag_buf, "Q4_K=136, Q6_K=18, F32=133") != NULL);
    printf("%s\n", diag_buf);

    /* 7. Clean unbind */
    rudy_lfm3_descriptor_free(&desc);
    assert(!desc.is_fully_validated);
    assert(!desc.base.mapped_file.open);

    printf("[PASS] test_lfm3_real_model_admission (All 287 tensors verified on actual 1.1GB GGUF)\n");
}

void testNativeLFM3Suite(void) {
    printf("\n=== Running Native LFM3-1.7B Architecture Descriptor Suite (Phase R8-B) ===\n");
    test_lfm3_topology_helpers();
    test_lfm3_fail_closed_inputs();
    test_lfm3_corrupted_gguf_rejection();
    test_lfm3_real_model_admission();
    printf("=== Native LFM3-1.7B Architecture Descriptor Suite: ALL TESTS PASSED ===\n\n");
}
