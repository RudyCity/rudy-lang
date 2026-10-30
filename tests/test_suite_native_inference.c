#include "rudy/common.h"
#include "rudy/ai/gguf.h"
#include "rudy/ai/gguf_pure_inference.h"
#include "rudy/ai/native/model.h"
#include "rudy/ai/native/tensor.h"
#include "rudy/ai/native/tokenizer.h"
#include "oracle_fixtures.h"
#include "rudy/runtime/vm.h"
#include "test_suites.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void testImmutableRegistryAndBounds(void) {
    const char* model_path = "models/ggml-model-i2_s.gguf";
    FILE* f = fopen(model_path, "rb");
    if (!f) {
        printf("  [SKIP] %s not present on disk, skipping registry test\n", model_path);
        return;
    }
    fclose(f);

    RudyNativeTensorRegistry reg;
    bool ok = rudy_native_tensor_registry_load(model_path, &reg);
    assert(ok && "Failed to load GGUF tensor registry");
    assert(reg.is_immutable && "Registry must be marked immutable");
    assert(reg.count == 332 && "BitNet 2B4T GGUF must have exactly 332 parsed tensors");

    // Check key tensor descriptors
    const RudyNativeTensorDesc* embd = rudy_native_registry_find(&reg, "token_embd.weight");
    assert(embd != NULL && "token_embd.weight must be present");
    assert(embd->n_dims == 2 && "token_embd.weight must be rank 2");
    assert(embd->dims[0] == 2560 && "BitNet embedding dim must be 2560");
    assert(embd->dims[1] == 128256 && "BitNet vocabulary size must be 128256");
    assert(embd->quant_type == RUDY_NATIVE_QUANT_F16 && "BitNet token_embd.weight must be F16");
    assert(embd->file_offset >= reg.data_offset && "Tensor offset must be >= data_offset");
    assert(embd->storage_span == (uint64_t)2560 * 128256 * 2 && "F16 storage span must match element bytes");

    const RudyNativeTensorDesc* norm0 = rudy_native_registry_find(&reg, "blk.0.attn_norm.weight");
    assert(norm0 != NULL && "blk.0.attn_norm.weight must be present");
    assert(norm0->layer_index == 0 && "Layer index must parse to 0");
    assert(norm0->dims[0] == 2560 && "Layer norm dim must be 2560");

    const RudyNativeTensorDesc* norm29 = rudy_native_registry_find(&reg, "blk.29.ffn_norm.weight");
    assert(norm29 != NULL && "blk.29.ffn_norm.weight must be present");
    assert(norm29->layer_index == 29 && "Layer index must parse to 29");

    const RudyNativeTensorDesc* out_norm = rudy_native_registry_find(&reg, "output_norm.weight");
    assert(out_norm != NULL && "output_norm.weight must be present");
    assert(out_norm->layer_index == -1 && "Final norm must have layer_index -1");

    // Non-existent tensor lookup must safely return NULL
    const RudyNativeTensorDesc* fake = rudy_native_registry_find(&reg, "non_existent_tensor.weight");
    assert(fake == NULL && "Lookup for non-existent tensor must return NULL");

    // Bounds rejection: view creation with invalid mapped buffer size must fail closed
    RudyNativeTensorView bad_view;
    bool bad_create = rudy_native_tensor_view_create(&reg, (const void*)0x1000, 100, "token_embd.weight", &bad_view);
    assert(!bad_create && "View create beyond mapped buffer size must fail closed");

    rudy_native_tensor_registry_free(&reg);
    assert(reg.count == 0 && "Registry free must reset count");
    assert(!reg.is_immutable && "Registry free must reset immutability flag");

    printf("  [PASS] Immutable GGUF Tensor Registry & Bounds Validation (332 tensors)\n");
}

static void testRealEmbeddingBindingAndMicroParity(void) {
    const char* model_path = "models/ggml-model-i2_s.gguf";
    FILE* f = fopen(model_path, "rb");
    if (!f) {
        printf("  [SKIP] %s not present on disk, skipping embedding test\n", model_path);
        return;
    }
    fclose(f);

    RudyNativeModelBinding binding;
    bool bound = rudy_native_model_bind(model_path, &binding);
    assert(bound && "Model binding must succeed for valid BitNet GGUF");
    assert(binding.is_tensor_bound && "Model must be marked tensor_bound");
    assert(binding.capability_status == RUDY_NATIVE_CAP_TENSOR_BOUND && "Capability status must be tensor_bound");
    assert(binding.vocab_size == 128256 && "Vocab size must be 128256");
    assert(binding.embedding_dim == 2560 && "Embedding dim must be 2560");
    assert(binding.has_tied_lm_head && "BitNet must detect tied LM head");

    // 1. Token 0 embedding lookup & numerical verification
    float emb0[2560];
    bool ok0 = rudy_native_lookup_embedding(&binding, 0, emb0, 2560);
    assert(ok0 && "Embedding lookup for token 0 must succeed");

    double norm0 = 0.0;
    for (int i = 0; i < 2560; ++i) {
        norm0 += (double)emb0[i] * (double)emb0[i];
    }
    norm0 = sqrt(norm0);
    // Reference norm: ~45.04946
    assert(fabs(norm0 - 45.04946) < 0.05 && "Token 0 embedding norm must match reference within 0.05");

    // Check first 5 elements match reference [-0.456787, 0.904785, 0.690430, 0.729980, -0.171509]
    assert(fabs(emb0[0] - (-0.456787f)) < 0.002f && "emb0[0] parity check");
    assert(fabs(emb0[1] - (0.904785f)) < 0.002f && "emb0[1] parity check");
    assert(fabs(emb0[2] - (0.690430f)) < 0.002f && "emb0[2] parity check");
    assert(fabs(emb0[3] - (0.729980f)) < 0.002f && "emb0[3] parity check");
    assert(fabs(emb0[4] - (-0.171509f)) < 0.002f && "emb0[4] parity check");

    // 2. Token 1 embedding lookup & numerical verification
    float emb1[2560];
    bool ok1 = rudy_native_lookup_embedding(&binding, 1, emb1, 2560);
    assert(ok1 && "Embedding lookup for token 1 must succeed");

    double norm1 = 0.0;
    for (int i = 0; i < 2560; ++i) {
        norm1 += (double)emb1[i] * (double)emb1[i];
    }
    norm1 = sqrt(norm1);
    // Reference norm: ~44.12860
    assert(fabs(norm1 - 44.12860) < 0.05 && "Token 1 embedding norm must match reference within 0.05");

    // Check first 5 elements match reference [-1.168945, 0.299805, -0.053223, 0.866211, 0.713867]
    assert(fabs(emb1[0] - (-1.168945f)) < 0.002f && "emb1[0] parity check");
    assert(fabs(emb1[1] - (0.299805f)) < 0.002f && "emb1[1] parity check");
    assert(fabs(emb1[2] - (-0.053223f)) < 0.002f && "emb1[2] parity check");
    assert(fabs(emb1[3] - (0.866211f)) < 0.002f && "emb1[3] parity check");
    assert(fabs(emb1[4] - (0.713867f)) < 0.002f && "emb1[4] parity check");

    // 3. Out-of-bounds token ID rejection
    float bad_emb[2560];
    assert(!rudy_native_lookup_embedding(&binding, 128256, bad_emb, 2560) && "Token ID == vocab_size must fail");
    assert(!rudy_native_lookup_embedding(&binding, 999999, bad_emb, 2560) && "Token ID > vocab_size must fail");

    // 4. Dimension mismatch rejection
    float bad_dim[128];
    assert(!rudy_native_lookup_embedding(&binding, 0, bad_dim, 128) && "Dimension mismatch must fail closed");

    rudy_native_model_unbind(&binding);
    assert(!binding.is_tensor_bound && "Unbind must clear tensor_bound flag");
    assert(binding.capability_status == RUDY_NATIVE_CAP_METADATA_ONLY && "Unbind must reset capability status");

    printf("  [PASS] Real Token Embedding Binding & Micro-Parity (Tokens 0 & 1 verified)\n");
}

static void testRealLMHeadBindingAndLogitsMicroParity(void) {
    const char* model_path = "models/ggml-model-i2_s.gguf";
    FILE* f = fopen(model_path, "rb");
    if (!f) {
        printf("  [SKIP] %s not present on disk, skipping LM head test\n", model_path);
        return;
    }
    fclose(f);

    RudyNativeModelBinding binding;
    bool bound = rudy_native_model_bind(model_path, &binding);
    assert(bound && "Model binding must succeed");

    // Get token 1 embedding as the hidden state vector
    float hidden[2560];
    assert(rudy_native_lookup_embedding(&binding, 1, hidden, 2560));

    // Compute logit for candidate token 1: dot(hidden, emb1) == norm(emb1)^2
    float logit1 = 0.0f;
    bool ok_l1 = rudy_native_compute_logit(&binding, hidden, 1, &logit1);
    assert(ok_l1 && "Compute logit for candidate 1 must succeed");
    // Expected: 44.1286^2 ~ 1947.33
    assert(fabs(logit1 - 1947.33f) < 1.0f && "Candidate 1 logit self-dot must match norm^2");

    // Compute logit for candidate token 0: dot(emb1, emb0)
    float logit0 = 0.0f;
    bool ok_l0 = rudy_native_compute_logit(&binding, hidden, 0, &logit0);
    assert(ok_l0 && "Compute logit for candidate 0 must succeed");

    float emb0[2560];
    assert(rudy_native_lookup_embedding(&binding, 0, emb0, 2560));
    float expected_dot0 = 0.0f;
    for (int i = 0; i < 2560; ++i) expected_dot0 += hidden[i] * emb0[i];
    assert(fabs(logit0 - expected_dot0) < 0.01f && "Candidate 0 logit must match dot(emb1, emb0)");

    // Out-of-bounds candidate token must fail closed
    float bad_logit = 0.0f;
    assert(!rudy_native_compute_logit(&binding, hidden, 128256, &bad_logit) && "OOB candidate must fail");
    assert(!rudy_native_compute_logit(&binding, hidden, 200000, &bad_logit) && "OOB candidate must fail");

    rudy_native_model_unbind(&binding);
    printf("  [PASS] Real LM Head Binding & Logits Micro-Parity (Tied weights dot product verified)\n");
}

static void testCapabilityStatusAndSyntheticProhibition(void) {
    // 1. Verify capability status strings
    assert(strcmp(rudy_native_capability_status_string(RUDY_NATIVE_CAP_METADATA_ONLY), "metadata_only") == 0);
    assert(strcmp(rudy_native_capability_status_string(RUDY_NATIVE_CAP_TENSOR_BOUND), "tensor_bound") == 0);
    assert(strcmp(rudy_native_capability_status_string(RUDY_NATIVE_CAP_FORWARD_READY), "forward_ready") == 0);
    assert(strcmp(rudy_native_capability_status_string(RUDY_NATIVE_CAP_GENERATION_READY), "generation_ready") == 0);

    // 2. Synthetic GGUF model must NOT report certified native inference
    initVM();
    ObjGGUFModel* syn = newGGUFModel("synthetic_test", 1000, 128, 4, 4, 256);
    assert(syn != NULL);
    assert(syn->capabilityStatus == RUDY_NATIVE_CAP_METADATA_ONLY && "Synthetic model must start at metadata_only");
    assert(syn->isCertifiedNative == false && "Synthetic model must NOT be marked certified native");

    // Call synthetic generation
    char* text = ggufModelGeneratePureC(syn, "Test prompt", 8);
    assert(text != NULL);
    assert(syn->isCertifiedNative == false && "Synthetic pure C generator MUST NEVER report certified native");
    assert(syn->capabilityStatus == RUDY_NATIVE_CAP_METADATA_ONLY && "Synthetic path must remain metadata_only");
    free(text);
    freeVM();

    // 3. Real bound model passes non-synthetic audit verification
    const char* model_path = "models/ggml-model-i2_s.gguf";
    FILE* f = fopen(model_path, "rb");
    if (f) {
        fclose(f);
        RudyNativeModelBinding binding;
        bool bound = rudy_native_model_bind(model_path, &binding);
        assert(bound);
        assert(rudy_native_verify_not_synthetic(&binding) && "Real bound model must pass non-synthetic audit");
        rudy_native_model_unbind(&binding);
    }

    printf("  [PASS] Explicit Native Capability Status & Synthetic Execution Prohibition\n");
}

static void testFailClosedOnCorruptAndMissing(void) {
    // 1. Non-existent file fails closed
    RudyNativeModelBinding b1;
    assert(!rudy_native_model_bind("non_existent_file_xyz.gguf", &b1) && "Missing file must fail closed");
    assert(b1.capability_status == RUDY_NATIVE_CAP_METADATA_ONLY);

    // 2. Truncated / empty file fails closed
    const char* empty_path = "build/test_empty.gguf";
    FILE* f = fopen(empty_path, "wb");
    if (f) {
        uint32_t magic = 0x46554747;
        fwrite(&magic, 4, 1, f);
        fclose(f);

        RudyNativeModelBinding b2;
        assert(!rudy_native_model_bind(empty_path, &b2) && "Truncated GGUF must fail closed");
        assert(b2.capability_status == RUDY_NATIVE_CAP_METADATA_ONLY);
        remove(empty_path);
    }

    // 3. Null arguments fail closed
    assert(!rudy_native_model_bind(NULL, NULL) && "Null arguments must fail closed");

    printf("  [PASS] Fail-Closed Defensive Error Handling on Corrupt & Missing Tensors\n");
}

static void testSecondaryModelQwenSupport(void) {
    const char* qwen_path = "models/qwen2.5-0.5b-instruct-q4_k_m.gguf";
    FILE* f = fopen(qwen_path, "rb");
    if (!f) {
        printf("  [SKIP] %s not found on disk, skipping secondary model test\n", qwen_path);
        return;
    }
    fclose(f);

    RudyNativeModelBinding qwen;
    bool bound = rudy_native_model_bind(qwen_path, &qwen);
    assert(bound && "Qwen model binding must succeed");
    assert(qwen.is_tensor_bound && "Qwen must be tensor_bound");
    assert(!qwen.has_tied_lm_head && "Qwen has separate output.weight (untied LM head)");
    assert(qwen.embedding_dim == 896 && "Qwen embedding dim must be 896");
    assert(qwen.vocab_size == 151936 && "Qwen vocab size must be 151936");
    assert(qwen.output_view.desc->quant_type == RUDY_NATIVE_QUANT_Q8_0 && "Qwen output.weight must be Q8_0");
    assert(qwen.token_embd_view.desc->quant_type == RUDY_NATIVE_QUANT_Q5_0 && "Qwen token_embd.weight must be Q5_0");

    // Lookup token 0 embedding from Q5_0 weights
    float emb0[896];
    assert(rudy_native_lookup_embedding(&qwen, 0, emb0, 896));
    double norm0 = 0.0;
    for (int i = 0; i < 896; ++i) norm0 += (double)emb0[i] * (double)emb0[i];
    assert(norm0 > 0.0 && "Qwen embedding vector must be non-zero");

    // Compute logit using separate Q8_0 LM head weights
    float logit0 = 0.0f;
    assert(rudy_native_compute_logit(&qwen, emb0, 0, &logit0));

    rudy_native_model_unbind(&qwen);
    printf("  [PASS] Secondary Model Architecture Parity (Qwen2.5-0.5B Q8_0 LM Head & Q5_0 Embedding)\n");
}

static void testNativeTokenizerGGUFLoadAndBounds(void) {
    const char* model_path = "models/ggml-model-i2_s.gguf";
    FILE* f = fopen(model_path, "rb");
    if (!f) {
        printf("  [SKIP] %s not found on disk, skipping tokenizer load test\n", model_path);
        return;
    }
    fclose(f);

    RudyNativeTokenizer tok;
    bool ok = rudy_native_tokenizer_load_gguf(model_path, &tok);
    assert(ok && "Failed to load native tokenizer from BitNet GGUF");
    assert(tok.is_loaded && "Tokenizer must be marked loaded");
    assert(tok.vocab_size == 128256 && "BitNet b1.58 vocab_size must be 128256");
    assert(tok.merges_count == 280147 && "BitNet b1.58 merges_count must be 280147");
    assert(tok.model_type == RUDY_NATIVE_TOKENIZER_MODEL_GPT2 && "Model type must be GPT2/BPE");
    assert(tok.pre_profile == RUDY_NATIVE_PRE_PROFILE_LLAMA3 && "Pre-tokenizer profile must be Llama-3");
    assert(tok.bos_token_id == 128000 && "BOS token ID must be 128000");
    assert(tok.eos_token_id == 128001 && "EOS token ID must be 128001");
    assert(tok.eot_token_id == 128009 && "EOT token ID must be 128009");

    // Check direct single-byte tokens table (0..255)
    assert(tok.byte_to_token_id[32] == 220 && "Byte 32 (' ') must map to token 220 (Ġ)");
    assert(tok.byte_to_token_id[10] == 198 && "Byte 10 ('\\n') must map to token 198 (Ċ)");
    assert(tok.byte_to_token_id[65] == 32 && "Byte 65 ('A') must map to token 32 ('A')");
    assert(tok.byte_to_token_id[255] == 187 && "Byte 255 must map to token 187");

    // Check special tokens registration
    assert(tok.special_tokens_count >= 256 && "Must register special tokens");

    rudy_native_tokenizer_free(&tok);
    assert(!tok.is_loaded && "Free must reset loaded flag");
    assert(tok.vocab_size == 0 && "Free must reset vocab size");
    assert(tok.merges_count == 0 && "Free must reset merges count");

    printf("  [PASS] Native GGUF BitNet Tokenizer Load & Metadata Bounds (128256 tokens, 280147 merges)\n");
}

static void testNativeTokenizerOracleParity(void) {
    const char* model_path = "models/ggml-model-i2_s.gguf";
    FILE* f = fopen(model_path, "rb");
    if (!f) {
        printf("  [SKIP] %s not found on disk, skipping oracle parity test\n", model_path);
        return;
    }
    fclose(f);

    RudyNativeTokenizer tok;
    assert(rudy_native_tokenizer_load_gguf(model_path, &tok));

    int32_t tokens_buf[1024];

    for (size_t i = 0; i < RUDY_ORACLE_TEST_COUNT; i++) {
        const RudyOracleTestCase* tc = &k_oracle_test_cases[i];
        size_t count = 0;
        bool enc_ok = rudy_native_tokenizer_encode(&tok,
                                                   tc->text,
                                                   -1,
                                                   tokens_buf,
                                                   1024,
                                                   &count,
                                                   false, // add_bos
                                                   tc->parse_special);
        assert(enc_ok && "Encoding must succeed for oracle test case");
        assert(count == tc->expected_count && "Emitted token count must match oracle exactly");

        for (size_t j = 0; j < count; j++) {
            if (tokens_buf[j] != tc->expected_tokens[j]) {
                printf("  [FAIL] Token mismatch in test case '%s' at index %zu: got %d, expected %d\n",
                       tc->name, j, tokens_buf[j], tc->expected_tokens[j]);
                assert(tokens_buf[j] == tc->expected_tokens[j]);
            }
        }

        // Test detokenizer roundtrip
        size_t dec_len = 0;
        char* decoded = rudy_native_tokenizer_decode(&tok, tokens_buf, count, false, &dec_len);
        assert(decoded != NULL && "Detokenizer must produce string");
        assert(strcmp(decoded, tc->text) == 0 && "Detokenizer must reproduce original text 100%");
        free(decoded);
    }

    // Also test with add_bos = true
    size_t count_bos = 0;
    assert(rudy_native_tokenizer_encode(&tok, "Hello", -1, tokens_buf, 1024, &count_bos, true, false));
    assert(count_bos == 2 && "Must emit BOS + Hello token");
    assert(tokens_buf[0] == 128000 && "First token must be 128000 (BOS)");
    assert(tokens_buf[1] == 9906 && "Second token must be 9906 ('Hello')");

    rudy_native_tokenizer_free(&tok);
    printf("  [PASS] 100%% Exact Token ID & Detokenizer Roundtrip Parity Across 19 Oracle Test Cases\n");
}

static void testNativeStreamingDetokenizer(void) {
    const char* model_path = "models/ggml-model-i2_s.gguf";
    FILE* f = fopen(model_path, "rb");
    if (!f) {
        printf("  [SKIP] %s not found on disk, skipping streaming detokenizer test\n", model_path);
        return;
    }
    fclose(f);

    RudyNativeTokenizer tok;
    assert(rudy_native_tokenizer_load_gguf(model_path, &tok));

    // Test text containing multi-byte UTF-8 emoji and Indonesian
    const char* test_text = "Halo dunia! 🚀 Selamat pagi Indonesia!";
    int32_t tokens[256];
    size_t count = 0;
    assert(rudy_native_tokenizer_encode(&tok, test_text, -1, tokens, 256, &count, false, false));

    // Initialize streaming detokenizer
    RudyNativeStreamingDetokenizer sdet;
    rudy_native_streaming_detokenizer_init(&sdet, &tok, false);

    char accumulated[512];
    size_t acc_len = 0;

    char piece[64];
    for (size_t i = 0; i < count; i++) {
        size_t emitted = 0;
        bool ok = rudy_native_streaming_detokenizer_feed(&sdet, tokens[i], piece, sizeof(piece), &emitted);
        assert(ok && "Streaming feed must succeed");
        if (emitted > 0) {
            memcpy(accumulated + acc_len, piece, emitted);
            acc_len += emitted;
        }
    }

    size_t flushed = 0;
    assert(rudy_native_streaming_detokenizer_flush(&sdet, piece, sizeof(piece), &flushed));
    if (flushed > 0) {
        memcpy(accumulated + acc_len, piece, flushed);
        acc_len += flushed;
    }
    accumulated[acc_len] = '\0';

    assert(strcmp(accumulated, test_text) == 0 && "Streaming detokenizer must reproduce test text exactly");

    rudy_native_tokenizer_free(&tok);
    printf("  [PASS] Native Streaming Detokenizer State Machine & Multi-byte UTF-8 Buffering\n");
}

static void testNativeTokenizerFailClosedAndMalformedUTF8(void) {
    const char* model_path = "models/ggml-model-i2_s.gguf";
    FILE* f = fopen(model_path, "rb");
    if (!f) {
        printf("  [SKIP] %s not found on disk, skipping malformed test\n", model_path);
        return;
    }
    fclose(f);

    RudyNativeTokenizer tok;
    assert(rudy_native_tokenizer_load_gguf(model_path, &tok));

    int32_t tokens[128];
    size_t count = 0;

    // 1. Truncated 2-byte UTF-8 sequence
    const char bad1[] = "Hello \xC2";
    assert(!rudy_native_tokenizer_encode(&tok, bad1, 7, tokens, 128, &count, false, false) && "Truncated UTF-8 must fail closed");

    // 2. Truncated 3-byte UTF-8 sequence
    const char bad2[] = "World \xE0\xA0";
    assert(!rudy_native_tokenizer_encode(&tok, bad2, 8, tokens, 128, &count, false, false) && "Truncated 3-byte UTF-8 must fail closed");

    // 3. Invalid continuation byte
    const char bad3[] = "Test \x80\xBF";
    assert(!rudy_native_tokenizer_encode(&tok, bad3, 7, tokens, 128, &count, false, false) && "Invalid continuation byte must fail closed");

    // 4. Overlong encoding (0xC0 0xAF)
    const char bad4[] = "Overlong \xC0\xAF";
    assert(!rudy_native_tokenizer_encode(&tok, bad4, 11, tokens, 128, &count, false, false) && "Overlong encoding must fail closed");

    // 5. Surrogate codepoint (0xED 0xA0 0x80 = U+D800)
    const char bad5[] = "Surrogate \xED\xA0\x80";
    assert(!rudy_native_tokenizer_encode(&tok, bad5, 13, tokens, 128, &count, false, false) && "Surrogate codepoint must fail closed");

    // 6. Null argument handling
    assert(!rudy_native_tokenizer_encode(NULL, "text", 4, tokens, 128, &count, false, false));
    assert(!rudy_native_tokenizer_encode(&tok, NULL, 0, tokens, 128, &count, false, false));
    assert(!rudy_native_tokenizer_encode(&tok, "text", 4, NULL, 128, &count, false, false));
    assert(!rudy_native_tokenizer_encode(&tok, "text", 4, tokens, 128, NULL, false, false));

    // 7. Non-existent GGUF file fails closed
    RudyNativeTokenizer bad_tok;
    assert(!rudy_native_tokenizer_load_gguf("non_existent_tokenizer_file.gguf", &bad_tok) && "Missing GGUF file must fail closed");
    assert(!bad_tok.is_loaded);

    rudy_native_tokenizer_free(&tok);
    printf("  [PASS] Fail-Closed Defensive Rejection of Malformed UTF-8 & Unsupported Inputs\n");
}

void testNativeInferenceSuite(void) {
    printf("Running Native Inference Runtime & Real Tensor Binding Suite (Phase R0 + R1 + R2)...\n");

    // Phase R1 Tests (Preserved)
    testImmutableRegistryAndBounds();
    testRealEmbeddingBindingAndMicroParity();
    testRealLMHeadBindingAndLogitsMicroParity();
    testCapabilityStatusAndSyntheticProhibition();
    testFailClosedOnCorruptAndMissing();
    testSecondaryModelQwenSupport();

    // Phase R2 Tests (Native Tokenizer & Detokenizer Certification)
    testNativeTokenizerGGUFLoadAndBounds();
    testNativeTokenizerOracleParity();
    testNativeStreamingDetokenizer();
    testNativeTokenizerFailClosedAndMalformedUTF8();

    printf("Native Inference Runtime Suite: ALL ASSERTIONS PASSED (Phase R0 + R1 + R2)!\n");
}
