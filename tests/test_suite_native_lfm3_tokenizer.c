#include "rudy/ai/native/lfm3.h"
#include "rudy/ai/native/tokenizer.h"
#include "test_suites.h"
#include "oracle_fixtures.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <io.h>
#define access _access
#else
#include <unistd.h>
#endif

// =============================================================================
// Helper Paths and Fixtures
// =============================================================================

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

// =============================================================================
// Certified Oracle Test Vectors (Phase R8-C Exact Contract)
// Generated from official Hugging Face LiquidAI/LFM3-1.7B tokenizer.json
// =============================================================================

typedef struct TestCaseOracle {
    const char* name;
    const char* text;
    const int32_t* expected_tokens;
    size_t expected_count;
    bool parse_special;
} TestCaseOracle;

// 1. Hello world
static const int32_t EXP_HELLO_WORLD[] = {35808, 1530};
static const size_t EXP_HELLO_WORLD_LEN = 2;

// 2. Fox
static const int32_t EXP_FOX[] = {597, 4104, 10299, 35886, 56085, 890, 278, 45698, 4448, 22};
static const size_t EXP_FOX_LEN = 10;

// 3. Contractions
static const int32_t EXP_CONTRACTIONS[] = {
    3354, 46088, 34, 435, 589, 1507, 1400, 685, 4143, 522, 5901,
    358, 5716, 509, 5515, 449, 5850, 12321, 23905, 65980, 32139
};
static const size_t EXP_CONTRACTIONS_LEN = 21;

// 4. Indonesian Photosynthesis
static const int32_t EXP_INDONESIAN_PHOTOSYNTHESIS[] = {
    50, 307, 82408, 68746, 77955, 45449, 661, 9277, 77938, 78057, 36957, 21063, 82698, 22
};
static const size_t EXP_INDONESIAN_PHOTOSYNTHESIS_LEN = 14;

// 5. Indonesian Math
static const int32_t EXP_INDONESIAN_MATH[] = {
    21865, 15308, 78729, 229, 873, 78115, 4677, 229, 31, 39, 57473, 396, 80176, 78137, 22
};
static const size_t EXP_INDONESIAN_MATH_LEN = 15;

// 6. Indonesian Order
static const int32_t EXP_INDONESIAN_ORDER[] = {
    30999, 605, 1071, 293, 5564, 773, 34, 951, 113743, 81950, 78603,
    17663, 347, 81655, 356, 22, 3232, 15308, 79066, 19058, 77915, 28127
};
static const size_t EXP_INDONESIAN_ORDER_LEN = 22;

// 7. Indonesian Greeting
static const int32_t EXP_INDONESIAN_GREETING[] = {
    48, 8499, 9, 7775, 15308, 9171, 330, 93, 39, 10875, 81026, 16556, 81, 78625, 22
};
static const size_t EXP_INDONESIAN_GREETING_LEN = 15;

// 8. Numbers
static const int32_t EXP_NUMBERS[] = {
    25, 229, 873, 229, 9792, 229, 9792, 28, 229, 9792, 2136, 229,
    9792, 25677, 229, 27, 22, 13387, 33468, 2257, 229, 25878, 25332, 23587, 24
};
static const size_t EXP_NUMBERS_LEN = 25;

// 9. Whitespace
static const int32_t EXP_WHITESPACE[] = {266, 12413, 360, 462, 1654, 309, 1263, 360};
static const size_t EXP_WHITESPACE_LEN = 8;

// 10. Newlines & Tabs
static const int32_t EXP_NEWLINES_TABS[] = {
    1421, 25, 207, 1421, 26, 52099, 1421, 27, 8, 1421, 28, 206, 14652, 396
};
static const size_t EXP_NEWLINES_TABS_LEN = 14;

// 11. Unicode Diacritics
static const int32_t EXP_UNICODE_DIACRITICS[] = {
    43, 1804, 359, 20, 1615, 6337, 623, 20, 6989, 51020, 20, 531, 118, 87, 7520,
    20, 12915, 20, 51101, 20, 41557, 20, 229, 19873, 20, 229, 9792, 13575
};
static const size_t EXP_UNICODE_DIACRITICS_LEN = 28;

// 12. Emoji
static const int32_t EXP_EMOJI[] = {
    71778, 231, 89611, 231, 88456, 262, 23304, 238, 115, 115684, 111, 90160, 107
};
static const size_t EXP_EMOJI_LEN = 13;

// 13. Special Single BOS
static const int32_t EXP_SPECIAL_SINGLE_BOS[] = {124894};
static const size_t EXP_SPECIAL_SINGLE_BOS_LEN = 1;

// 14. Special Single EOS
static const int32_t EXP_SPECIAL_SINGLE_EOS[] = {124900};
static const size_t EXP_SPECIAL_SINGLE_EOS_LEN = 1;

// 15. Special Single PAD
static const int32_t EXP_SPECIAL_SINGLE_PAD[] = {124893};
static const size_t EXP_SPECIAL_SINGLE_PAD_LEN = 1;

// 16. Special Single Think
static const int32_t EXP_SPECIAL_SINGLE_THINK[] = {124901};
static const size_t EXP_SPECIAL_SINGLE_THINK_LEN = 1;

// 17. Special Single EndThink
static const int32_t EXP_SPECIAL_SINGLE_ENDTHINK[] = {124902};
static const size_t EXP_SPECIAL_SINGLE_ENDTHINK_LEN = 1;

// 18. ChatML Full
static const int32_t EXP_CHATML_FULL[] = {
    124894, 124899, 23630, 207, 3582, 437, 267, 11037, 16200, 22, 124900,
    207, 124899, 5922, 207, 21865, 15308, 78729, 229, 873, 78115, 4677, 229,
    31, 39, 124900, 207, 124899, 63514, 207, 124901, 207, 124902, 8957, 124900
};
static const size_t EXP_CHATML_FULL_LEN = 35;

static const TestCaseOracle ORACLE_CASES[] = {
    {"hello_world", "Hello world", EXP_HELLO_WORLD, sizeof(EXP_HELLO_WORLD) / sizeof(EXP_HELLO_WORLD[0]), false},
    {"fox", "The quick brown fox jumps over the lazy dog.", EXP_FOX, sizeof(EXP_FOX) / sizeof(EXP_FOX[0]), false},
    {"contractions", "Contractions: it's don't they're we've I'm you'll he'd IT'S DON'T", EXP_CONTRACTIONS, sizeof(EXP_CONTRACTIONS) / sizeof(EXP_CONTRACTIONS[0]), false},
    {"indonesian_photosynthesis", "Jelaskan apa itu fotosintesis dalam satu kalimat sederhana.", EXP_INDONESIAN_PHOTOSYNTHESIS, sizeof(EXP_INDONESIAN_PHOTOSYNTHESIS) / sizeof(EXP_INDONESIAN_PHOTOSYNTHESIS[0]), false},
    {"indonesian_math", "Berapa hasil 12 dikali 7? Jawab angka saja.", EXP_INDONESIAN_MATH, sizeof(EXP_INDONESIAN_MATH) / sizeof(EXP_INDONESIAN_MATH[0]), false},
    {"indonesian_order", "Pelanggan berkata: 'Saya pesan dua kaos ukuran M. Berapa ongkirnya?'", EXP_INDONESIAN_ORDER, sizeof(EXP_INDONESIAN_ORDER) / sizeof(EXP_INDONESIAN_ORDER[0]), false},
    {"indonesian_greeting", "Halo! Siapa namamu? Selamat pagi dunia.", EXP_INDONESIAN_GREETING, sizeof(EXP_INDONESIAN_GREETING) / sizeof(EXP_INDONESIAN_GREETING[0]), false},
    {"numbers", "1 12 123 1234 12345 123456 3.14159265 9876543210", EXP_NUMBERS, sizeof(EXP_NUMBERS) / sizeof(EXP_NUMBERS[0]), false},
    {"whitespace", "   spaces    at start and end   ", EXP_WHITESPACE, sizeof(EXP_WHITESPACE) / sizeof(EXP_WHITESPACE[0]), false},
    {"newlines_tabs", "line1\nline2\r\nline3\n\nline4\t\ttab", EXP_NEWLINES_TABS, sizeof(EXP_NEWLINES_TABS) / sizeof(EXP_NEWLINES_TABS[0]), false},
    {"unicode_diacritics", "Café, naïve, résumé, ñoño, Über, façade, 서울, 東京, 123 €", EXP_UNICODE_DIACRITICS, sizeof(EXP_UNICODE_DIACRITICS) / sizeof(EXP_UNICODE_DIACRITICS[0]), false},
    {"emoji", "😀 🚀 🌟 🇮🇩 🔥", EXP_EMOJI, sizeof(EXP_EMOJI) / sizeof(EXP_EMOJI[0]), false},
    {"special_single_bos", "<|startoftext|>", EXP_SPECIAL_SINGLE_BOS, sizeof(EXP_SPECIAL_SINGLE_BOS) / sizeof(EXP_SPECIAL_SINGLE_BOS[0]), true},
    {"special_single_eos", "<|im_end|>", EXP_SPECIAL_SINGLE_EOS, sizeof(EXP_SPECIAL_SINGLE_EOS) / sizeof(EXP_SPECIAL_SINGLE_EOS[0]), true},
    {"special_single_pad", "<|pad|>", EXP_SPECIAL_SINGLE_PAD, sizeof(EXP_SPECIAL_SINGLE_PAD) / sizeof(EXP_SPECIAL_SINGLE_PAD[0]), true},
    {"special_single_think", "<think>", EXP_SPECIAL_SINGLE_THINK, sizeof(EXP_SPECIAL_SINGLE_THINK) / sizeof(EXP_SPECIAL_SINGLE_THINK[0]), true},
    {"special_single_endthink", "</think>", EXP_SPECIAL_SINGLE_ENDTHINK, sizeof(EXP_SPECIAL_SINGLE_ENDTHINK) / sizeof(EXP_SPECIAL_SINGLE_ENDTHINK[0]), true},
    {"chatml_full", "<|startoftext|><|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nBerapa hasil 12 dikali 7?<|im_end|>\n<|im_start|>assistant\n<think>\n</think>84<|im_end|>", EXP_CHATML_FULL, sizeof(EXP_CHATML_FULL) / sizeof(EXP_CHATML_FULL[0]), true}
};
static const size_t NUM_ORACLE_CASES = sizeof(ORACLE_CASES) / sizeof(ORACLE_CASES[0]);

// =============================================================================
// Unit Tests
// =============================================================================

static void test_lfm3_tokenizer_load_and_contracts(void) {
    printf("[RUN ] test_lfm3_tokenizer_load_and_contracts\n");

    const char* path = get_real_lfm3_gguf_path();
    if (access(path, 0) != 0) {
        if (is_real_lfm3_fixture_required()) {
            fprintf(stderr, "FATAL: required real LFM3 fixture not found at %s\n", path);
            assert(false && "Required LFM3 fixture missing");
        }
        printf("[SKIP] real LFM3 fixture not found at %s\n", path);
        return;
    }

    RudyNativeTokenizer tok;
    memset(&tok, 0, sizeof(tok));

    bool ok = rudy_lfm3_tokenizer_load(path, &tok);
    assert(ok);
    assert(tok.is_loaded);

    // Verify canonical contract invariants
    assert(tok.vocab_size == RUDY_LFM3_VOCAB_SIZE); // 128,000
    assert(tok.merges_count == 293320);
    assert(tok.bos_token_id == RUDY_LFM3_BOS_TOKEN_ID); // 124894
    assert(tok.eos_token_id == RUDY_LFM3_EOS_TOKEN_ID); // 124900
    assert(tok.pad_token_id == RUDY_LFM3_PAD_TOKEN_ID); // 124893
    assert(!tok.add_bos);
    assert(!tok.add_eos);
    assert(tok.model_type == RUDY_NATIVE_TOKENIZER_MODEL_GPT2);
    assert(tok.pre_profile == RUDY_NATIVE_PRE_PROFILE_LFM2);
    assert(strcmp(tok.pre_name, "lfm2") == 0);
    assert(strcmp(rudy_native_pre_profile_name(tok.pre_profile), "lfm2") == 0);

    // Verify special tokens count and types
    assert(tok.special_tokens_count == 140);
    assert(tok.token_types != NULL);
    assert(rudy_native_tokenizer_is_special_token(&tok, 124894)); // <|startoftext|>
    assert(rudy_native_tokenizer_is_special_token(&tok, 124900)); // <|im_end|>
    assert(rudy_native_tokenizer_is_special_token(&tok, 124893)); // <|pad|>
    assert(rudy_native_tokenizer_is_special_token(&tok, 124901)); // <think>
    assert(rudy_native_tokenizer_is_special_token(&tok, 124902)); // </think>
    assert(rudy_native_tokenizer_token_type(&tok, 124894) == 3);   // Control
    assert(rudy_native_tokenizer_token_type(&tok, 124901) == 4);   // User Defined
    assert(!rudy_native_tokenizer_is_special_token(&tok, 35808)); // "Hello" (Normal)
    assert(rudy_native_tokenizer_token_type(&tok, 35808) == 1);   // Normal

    // Verify chat template parsed
    assert(strlen(tok.chat_template) > 0);
    assert(strstr(tok.chat_template, "bos_token") != NULL);
    assert(strstr(tok.chat_template, "enable_thinking") != NULL);

    // Verify loading through ModelDescriptor
    RudyLFM3ModelDescriptor desc;
    rudy_lfm3_descriptor_init(&desc);
    assert(rudy_lfm3_descriptor_load(path, &desc));

    RudyNativeTokenizer desc_tok;
    memset(&desc_tok, 0, sizeof(desc_tok));
    assert(rudy_lfm3_tokenizer_load_descriptor(&desc, &desc_tok));
    assert(desc_tok.vocab_size == 128000);
    assert(desc_tok.bos_token_id == 124894);
    assert(desc_tok.eos_token_id == 124900);
    assert(desc_tok.pad_token_id == 124893);
    assert(desc_tok.special_tokens_count == 140);

    rudy_native_tokenizer_free(&desc_tok);
    rudy_lfm3_descriptor_free(&desc);
    rudy_native_tokenizer_free(&tok);

    printf("[PASS] test_lfm3_tokenizer_load_and_contracts\n");
}

static void test_lfm3_tokenizer_oracle_exact_parity(void) {
    printf("[RUN ] test_lfm3_tokenizer_oracle_exact_parity (18 certified vectors)\n");

    const char* path = get_real_lfm3_gguf_path();
    if (access(path, 0) != 0) {
        if (is_real_lfm3_fixture_required()) {
            fprintf(stderr, "FATAL: required real LFM3 fixture not found at %s\n", path);
            assert(false);
        }
        printf("[SKIP] real LFM3 fixture not found at %s\n", path);
        return;
    }

    RudyNativeTokenizer tok;
    assert(rudy_lfm3_tokenizer_load(path, &tok));

    int32_t out_tokens[512];
    size_t out_count = 0;

    for (size_t c = 0; c < NUM_ORACLE_CASES; c++) {
        const TestCaseOracle* tc = &ORACLE_CASES[c];
        out_count = 0;

        bool ok = rudy_native_tokenizer_encode(&tok, tc->text, -1, out_tokens, 512,
                                               &out_count, false, tc->parse_special);
        if (!ok || out_count != tc->expected_count) {
            fprintf(stderr, "PARITY FAILURE on case '%s': expected count %zu, got %zu (ok=%d)\n",
                    tc->name, tc->expected_count, out_count, ok);
            for (size_t i = 0; i < out_count; i++) {
                fprintf(stderr, "  got[%zu] = %d\n", i, out_tokens[i]);
            }
            assert(ok && out_count == tc->expected_count);
        }

        for (size_t i = 0; i < out_count; i++) {
            if (out_tokens[i] != tc->expected_tokens[i]) {
                fprintf(stderr, "PARITY MISMATCH on case '%s' at token [%zu]: expected %d, got %d\n",
                        tc->name, i, tc->expected_tokens[i], out_tokens[i]);
                assert(out_tokens[i] == tc->expected_tokens[i]);
            }
        }
    }

    rudy_native_tokenizer_free(&tok);
    printf("[PASS] test_lfm3_tokenizer_oracle_exact_parity (100%% match across all 18 cases)\n");
}

static void test_lfm3_tokenizer_roundtrip_decode(void) {
    printf("[RUN ] test_lfm3_tokenizer_roundtrip_decode\n");

    const char* path = get_real_lfm3_gguf_path();
    if (access(path, 0) != 0) {
        printf("[SKIP] real LFM3 fixture not found\n");
        return;
    }

    RudyNativeTokenizer tok;
    assert(rudy_lfm3_tokenizer_load(path, &tok));

    int32_t tokens[512];
    size_t count = 0;

    for (size_t c = 0; c < NUM_ORACLE_CASES; c++) {
        const TestCaseOracle* tc = &ORACLE_CASES[c];
        count = 0;

        assert(rudy_native_tokenizer_encode(&tok, tc->text, -1, tokens, 512, &count, false, tc->parse_special));
        size_t dec_len = 0;
        char* decoded = rudy_native_tokenizer_decode(&tok, tokens, count, false, &dec_len);
        assert(decoded != NULL);
        assert(dec_len == strlen(tc->text));
        assert(strcmp(decoded, tc->text) == 0);
        free(decoded);
    }

    rudy_native_tokenizer_free(&tok);
    printf("[PASS] test_lfm3_tokenizer_roundtrip_decode (18/18 cases exact byte-for-byte roundtrip)\n");
}

static void test_lfm3_streaming_detokenizer(void) {
    printf("[RUN ] test_lfm3_streaming_detokenizer\n");

    const char* path = get_real_lfm3_gguf_path();
    if (access(path, 0) != 0) {
        printf("[SKIP] real LFM3 fixture not found\n");
        return;
    }

    RudyNativeTokenizer tok;
    assert(rudy_lfm3_tokenizer_load(path, &tok));

    // Test streaming decode on chatml_full (with skip_special = false)
    const TestCaseOracle* tc = &ORACLE_CASES[17]; // chatml_full
    RudyNativeStreamingDetokenizer sdet;
    rudy_native_streaming_detokenizer_init(&sdet, &tok, false);

    char full_streamed[1024];
    size_t stream_pos = 0;

    for (size_t i = 0; i < tc->expected_count; i++) {
        char chunk[128];
        size_t emitted = 0;
        assert(rudy_native_streaming_detokenizer_feed(&sdet, tc->expected_tokens[i],
                                                      chunk, sizeof(chunk), &emitted));
        if (emitted > 0) {
            memcpy(full_streamed + stream_pos, chunk, emitted);
            stream_pos += emitted;
        }
    }

    char flush_buf[32];
    size_t flush_emitted = 0;
    assert(rudy_native_streaming_detokenizer_flush(&sdet, flush_buf, sizeof(flush_buf), &flush_emitted));
    if (flush_emitted > 0) {
        memcpy(full_streamed + stream_pos, flush_buf, flush_emitted);
        stream_pos += flush_emitted;
    }
    full_streamed[stream_pos] = '\0';

    assert(strcmp(full_streamed, tc->text) == 0);

    // Test streaming decode with skip_special = true
    rudy_native_streaming_detokenizer_init(&sdet, &tok, true);
    stream_pos = 0;
    for (size_t i = 0; i < tc->expected_count; i++) {
        char chunk[128];
        size_t emitted = 0;
        assert(rudy_native_streaming_detokenizer_feed(&sdet, tc->expected_tokens[i],
                                                      chunk, sizeof(chunk), &emitted));
        if (emitted > 0) {
            memcpy(full_streamed + stream_pos, chunk, emitted);
            stream_pos += emitted;
        }
    }
    rudy_native_streaming_detokenizer_flush(&sdet, flush_buf, sizeof(flush_buf), &flush_emitted);
    full_streamed[stream_pos] = '\0';

    // Verify special tokens were suppressed
    assert(strstr(full_streamed, "<|startoftext|>") == NULL);
    assert(strstr(full_streamed, "<|im_start|>") == NULL);
    assert(strstr(full_streamed, "<|im_end|>") == NULL);
    assert(strstr(full_streamed, "<think>") == NULL);
    assert(strstr(full_streamed, "</think>") == NULL);
    assert(strstr(full_streamed, "You are a helpful assistant.") != NULL);
    assert(strstr(full_streamed, "Berapa hasil 12 dikali 7?") != NULL);
    assert(strstr(full_streamed, "84") != NULL);

    rudy_native_tokenizer_free(&tok);
    printf("[PASS] test_lfm3_streaming_detokenizer (multi-byte UTF-8 & special suppression)\n");
}

static void test_lfm3_chat_template(void) {
    printf("[RUN ] test_lfm3_chat_template\n");

    RudyLFM3ChatMessage msgs[3];
    msgs[0].role = "system";
    msgs[0].content = "You are a helpful assistant.";
    msgs[0].thinking = NULL;

    msgs[1].role = "user";
    msgs[1].content = "Berapa hasil 12 dikali 7?";
    msgs[1].thinking = NULL;

    msgs[2].role = "assistant";
    msgs[2].content = "84";
    msgs[2].thinking = "\n";

    char out_buf[1024];
    size_t out_len = 0;

    assert(rudy_lfm3_apply_chat_template(msgs, 3, false, false, out_buf, sizeof(out_buf), &out_len));

    const char* expected_chatml =
        "<|startoftext|><|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        "<|im_start|>user\nBerapa hasil 12 dikali 7?<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n</think>84<|im_end|>\n";

    assert(out_len == strlen(expected_chatml));
    assert(strcmp(out_buf, expected_chatml) == 0);

    // Generation prompt tests
    char gen_buf[128];
    size_t gen_len = 0;
    assert(rudy_lfm3_format_generation_prompt(gen_buf, sizeof(gen_buf), &gen_len, true));
    assert(strcmp(gen_buf, "<|im_start|>assistant\n<think>\n") == 0);

    assert(rudy_lfm3_format_generation_prompt(gen_buf, sizeof(gen_buf), &gen_len, false));
    assert(strcmp(gen_buf, "<|im_start|>assistant\n<think></think>") == 0);

    // Buffer limit defense (fail closed without buffer overrun)
    char tiny_buf[10];
    size_t tiny_len = 0;
    assert(!rudy_lfm3_apply_chat_template(msgs, 3, false, false, tiny_buf, sizeof(tiny_buf), &tiny_len));
    assert(tiny_len == 0);

    assert(!rudy_lfm3_format_generation_prompt(tiny_buf, sizeof(tiny_buf), &tiny_len, true));
    assert(tiny_len == 0);

    printf("[PASS] test_lfm3_chat_template\n");
}

static void test_lfm3_tokenizer_fail_closed_defenses(void) {
    printf("[RUN ] test_lfm3_tokenizer_fail_closed_defenses\n");

    const char* path = get_real_lfm3_gguf_path();
    if (access(path, 0) != 0) {
        printf("[SKIP] real LFM3 fixture not found\n");
        return;
    }

    RudyNativeTokenizer tok;
    assert(rudy_lfm3_tokenizer_load(path, &tok));

    int32_t out_tokens[64];
    size_t out_count = 0;

    // 1. NULL parameter checks
    assert(!rudy_native_tokenizer_encode(NULL, "test", -1, out_tokens, 64, &out_count, false, false));
    assert(!rudy_native_tokenizer_encode(&tok, NULL, -1, out_tokens, 64, &out_count, false, false));
    assert(!rudy_native_tokenizer_encode(&tok, "test", -1, NULL, 64, &out_count, false, false));
    assert(!rudy_native_tokenizer_encode(&tok, "test", -1, out_tokens, 64, NULL, false, false));
    assert(rudy_native_tokenizer_decode(NULL, out_tokens, 1, false, NULL) == NULL);
    assert(rudy_native_tokenizer_decode(&tok, NULL, 1, false, NULL) == NULL);
    char char_buf[64];
    assert(!rudy_native_streaming_detokenizer_feed(NULL, 1, char_buf, 64, &out_count));

    // 2. Invalid UTF-8: Truncated multi-byte
    const char truncated_2byte[] = "abc\xC2";
    assert(!rudy_native_tokenizer_encode(&tok, truncated_2byte, 4, out_tokens, 64, &out_count, false, false));

    const char truncated_3byte[] = "abc\xE0\xA0";
    assert(!rudy_native_tokenizer_encode(&tok, truncated_3byte, 5, out_tokens, 64, &out_count, false, false));

    const char truncated_4byte[] = "abc\xF0\x90\x80";
    assert(!rudy_native_tokenizer_encode(&tok, truncated_4byte, 6, out_tokens, 64, &out_count, false, false));

    // 3. Invalid UTF-8: Overlong encodings
    const char overlong_null[] = "\xC0\x80";
    assert(!rudy_native_tokenizer_encode(&tok, overlong_null, 2, out_tokens, 64, &out_count, false, false));

    const char overlong_slash[] = "\xC0\xAF";
    assert(!rudy_native_tokenizer_encode(&tok, overlong_slash, 2, out_tokens, 64, &out_count, false, false));

    // 4. Invalid UTF-8: UTF-16 surrogates (U+D800..U+DFFF)
    const char surrogate[] = "\xED\xA0\x80";
    assert(!rudy_native_tokenizer_encode(&tok, surrogate, 3, out_tokens, 64, &out_count, false, false));

    // 5. Invalid UTF-8: Out of range codepoints (> U+10FFFF)
    const char out_of_range[] = "\xF5\x80\x80\x80";
    assert(!rudy_native_tokenizer_encode(&tok, out_of_range, 4, out_tokens, 64, &out_count, false, false));

    // 6. Max tokens buffer capacity overflow protection
    int32_t tiny_out[2];
    assert(!rudy_native_tokenizer_encode(&tok, "The quick brown fox jumps over the lazy dog.", -1,
                                         tiny_out, 2, &out_count, false, false));

    // 7. Invalid Token IDs detokenize safely without crash
    int32_t invalid_ids[] = {-1, 999999, -500};
    size_t dec_len = 0;
    char* dec = rudy_native_tokenizer_decode(&tok, invalid_ids, 3, false, &dec_len);
    assert(dec != NULL);
    assert(dec_len == 0);
    assert(strcmp(dec, "") == 0);
    free(dec);

    rudy_native_tokenizer_free(&tok);
    printf("[PASS] test_lfm3_tokenizer_fail_closed_defenses\n");
}

static void test_lfm3_tokenizer_lifecycle(void) {
    printf("[RUN ] test_lfm3_tokenizer_lifecycle (5 load-free cycles)\n");

    const char* path = get_real_lfm3_gguf_path();
    if (access(path, 0) != 0) {
        printf("[SKIP] real LFM3 fixture not found\n");
        return;
    }

    for (int cycle = 0; cycle < 5; cycle++) {
        RudyNativeTokenizer tok;
        memset(&tok, 0, sizeof(tok));
        assert(rudy_lfm3_tokenizer_load(path, &tok));
        assert(tok.is_loaded);
        assert(tok.vocab_size == 128000);

        int32_t out_tokens[16];
        size_t count = 0;
        assert(rudy_native_tokenizer_encode(&tok, "Hello world", -1, out_tokens, 16, &count, false, false));
        assert(count == 2);
        assert(out_tokens[0] == 35808 && out_tokens[1] == 1530);

        rudy_native_tokenizer_free(&tok);
        assert(!tok.is_loaded);
        assert(tok.vocab_size == 0);
        assert(tok.id_to_token == NULL);
        assert(tok.token_types == NULL);
    }

    printf("[PASS] test_lfm3_tokenizer_lifecycle\n");
}

// =============================================================================
// Synthetic Bounded GGUF Fixture Builder (P0-D1, P0-D2, P0-D3, P1-D4 Remediation)
// =============================================================================

typedef struct SynthGGUF {
    uint8_t* data;
    size_t cap;
    size_t len;
} SynthGGUF;

static void sgguf_init(SynthGGUF* b) {
    b->cap = 4096;
    b->len = 0;
    b->data = (uint8_t*)malloc(b->cap);
    assert(b->data != NULL);
}

static void sgguf_free(SynthGGUF* b) {
    if (b->data) free(b->data);
    b->data = NULL;
    b->len = b->cap = 0;
}

static void sgguf_write(SynthGGUF* b, const void* src, size_t len) {
    while (b->len + len > b->cap) {
        b->cap *= 2;
        b->data = (uint8_t*)realloc(b->data, b->cap);
        assert(b->data != NULL);
    }
    memcpy(b->data + b->len, src, len);
    b->len += len;
}

static void sgguf_write_u32(SynthGGUF* b, uint32_t val) {
    sgguf_write(b, &val, sizeof(val));
}

static void sgguf_write_u64(SynthGGUF* b, uint64_t val) {
    sgguf_write(b, &val, sizeof(val));
}

static void sgguf_write_str(SynthGGUF* b, const char* s) {
    uint64_t slen = s ? strlen(s) : 0;
    sgguf_write_u64(b, slen);
    if (slen > 0) sgguf_write(b, s, (size_t)slen);
}

static void sgguf_write_kv_str(SynthGGUF* b, const char* key, const char* val) {
    sgguf_write_str(b, key);
    sgguf_write_u32(b, 8); // vtype = STRING
    sgguf_write_str(b, val);
}

static void sgguf_write_kv_strings(SynthGGUF* b, const char* key, const char** arr, uint64_t count) {
    sgguf_write_str(b, key);
    sgguf_write_u32(b, 9); // vtype = ARRAY
    sgguf_write_u32(b, 8); // etype = STRING
    sgguf_write_u64(b, count);
    for (uint64_t i = 0; i < count; i++) {
        sgguf_write_str(b, arr[i]);
    }
}

static void sgguf_write_kv_i32s(SynthGGUF* b, const char* key, const int32_t* arr, uint64_t count) {
    sgguf_write_str(b, key);
    sgguf_write_u32(b, 9); // vtype = ARRAY
    sgguf_write_u32(b, 5); // etype = INT32
    sgguf_write_u64(b, count);
    for (uint64_t i = 0; i < count; i++) {
        sgguf_write_u32(b, (uint32_t)arr[i]);
    }
}

static bool run_load_synth_fixture(const SynthGGUF* b, RudyNativeTokenizer* out_tok) {
    const char* tmp_path = "build/tmp_test_synth.gguf";
    FILE* f = fopen(tmp_path, "wb");
    if (!f) return false;
    fwrite(b->data, 1, b->len, f);
    fclose(f);

    bool ok = rudy_native_tokenizer_load_gguf(tmp_path, out_tok);
    remove(tmp_path);
    return ok;
}

static void test_lfm3_tokenizer_malformed_gguf_fixtures(void) {
    printf("[RUN ] test_lfm3_tokenizer_malformed_gguf_fixtures\n");

    RudyNativeTokenizer tok;
    const char* sample_tokens[5] = {"<|startoftext|>", "a", "b", "c", "d"};
    const char* sample_merges[1] = {"a b"};

    // 1. Truncated Header (< 24 bytes)
    {
        SynthGGUF b; sgguf_init(&b);
        sgguf_write_u32(&b, 0x46554747); // magic
        sgguf_write_u32(&b, 3);          // version
        assert(!run_load_synth_fixture(&b, &tok));
        sgguf_free(&b);
    }

    // 2. Corrupt Magic
    {
        SynthGGUF b; sgguf_init(&b);
        sgguf_write_u32(&b, 0x11223344);
        sgguf_write_u32(&b, 3);
        sgguf_write_u64(&b, 0);
        sgguf_write_u64(&b, 0);
        assert(!run_load_synth_fixture(&b, &tok));
        sgguf_free(&b);
    }

    // 3. Unsupported GGUF Version (e.g. 1 or 99)
    {
        SynthGGUF b; sgguf_init(&b);
        sgguf_write_u32(&b, 0x46554747);
        sgguf_write_u32(&b, 99);
        sgguf_write_u64(&b, 0);
        sgguf_write_u64(&b, 0);
        assert(!run_load_synth_fixture(&b, &tok));
        sgguf_free(&b);
    }

    // 4. UINT64_MAX string length (P0-D1 integer overflow)
    {
        SynthGGUF b; sgguf_init(&b);
        sgguf_write_u32(&b, 0x46554747);
        sgguf_write_u32(&b, 3);
        sgguf_write_u64(&b, 0);
        sgguf_write_u64(&b, 1); // 1 KV pair
        sgguf_write_u64(&b, UINT64_MAX); // wrapped length
        assert(!run_load_synth_fixture(&b, &tok));
        sgguf_free(&b);
    }

    // 5. Overflow array count * type_size (P0-D1)
    {
        SynthGGUF b; sgguf_init(&b);
        sgguf_write_u32(&b, 0x46554747);
        sgguf_write_u32(&b, 3);
        sgguf_write_u64(&b, 0);
        sgguf_write_u64(&b, 1);
        sgguf_write_str(&b, "general.dummy");
        sgguf_write_u32(&b, 9); // ARRAY
        sgguf_write_u32(&b, 4); // UINT32 (4 bytes)
        sgguf_write_u64(&b, 0x4000000000000001ULL); // count * 4 wraps around 64-bit integer
        assert(!run_load_synth_fixture(&b, &tok));
        sgguf_free(&b);
    }

    // 6. Missing tokenizer.ggml.model (P1-D4)
    {
        SynthGGUF b; sgguf_init(&b);
        sgguf_write_u32(&b, 0x46554747);
        sgguf_write_u32(&b, 3);
        sgguf_write_u64(&b, 0);
        sgguf_write_u64(&b, 2);
        sgguf_write_kv_strings(&b, "tokenizer.ggml.tokens", sample_tokens, 5);
        sgguf_write_kv_strings(&b, "tokenizer.ggml.merges", sample_merges, 1);
        assert(!run_load_synth_fixture(&b, &tok));
        sgguf_free(&b);
    }

    // 7. Unrecognized tokenizer.ggml.model (P1-D4)
    {
        SynthGGUF b; sgguf_init(&b);
        sgguf_write_u32(&b, 0x46554747);
        sgguf_write_u32(&b, 3);
        sgguf_write_u64(&b, 0);
        sgguf_write_u64(&b, 3);
        sgguf_write_kv_str(&b, "tokenizer.ggml.model", "unsupported_bert_model");
        sgguf_write_kv_strings(&b, "tokenizer.ggml.tokens", sample_tokens, 5);
        sgguf_write_kv_strings(&b, "tokenizer.ggml.merges", sample_merges, 1);
        assert(!run_load_synth_fixture(&b, &tok));
        sgguf_free(&b);
    }

    // 8. Explicit unrecognized tokenizer.ggml.pre (P1-D4)
    {
        SynthGGUF b; sgguf_init(&b);
        sgguf_write_u32(&b, 0x46554747);
        sgguf_write_u32(&b, 3);
        sgguf_write_u64(&b, 0);
        sgguf_write_u64(&b, 4);
        sgguf_write_kv_str(&b, "tokenizer.ggml.model", "gpt2");
        sgguf_write_kv_str(&b, "tokenizer.ggml.pre", "custom_unknown_pre");
        sgguf_write_kv_strings(&b, "tokenizer.ggml.tokens", sample_tokens, 5);
        sgguf_write_kv_strings(&b, "tokenizer.ggml.merges", sample_merges, 1);
        assert(!run_load_synth_fixture(&b, &tok));
        sgguf_free(&b);
    }

    // 9. Short token_type vs vocab_size (P0-D3): tokens before token_type
    {
        int32_t short_types[2] = {3, 1}; // count 2 vs vocab 5
        SynthGGUF b; sgguf_init(&b);
        sgguf_write_u32(&b, 0x46554747);
        sgguf_write_u32(&b, 3);
        sgguf_write_u64(&b, 0);
        sgguf_write_u64(&b, 5);
        sgguf_write_kv_str(&b, "tokenizer.ggml.model", "gpt2");
        sgguf_write_kv_str(&b, "tokenizer.ggml.pre", "lfm2");
        sgguf_write_kv_strings(&b, "tokenizer.ggml.tokens", sample_tokens, 5);
        sgguf_write_kv_i32s(&b, "tokenizer.ggml.token_type", short_types, 2);
        sgguf_write_kv_strings(&b, "tokenizer.ggml.merges", sample_merges, 1);
        assert(!run_load_synth_fixture(&b, &tok));
        sgguf_free(&b);
    }

    // 10. Short token_type vs vocab_size (P0-D3): token_type BEFORE tokens (reversed metadata order)
    {
        int32_t short_types[2] = {3, 1}; // count 2 vs vocab 5
        SynthGGUF b; sgguf_init(&b);
        sgguf_write_u32(&b, 0x46554747);
        sgguf_write_u32(&b, 3);
        sgguf_write_u64(&b, 0);
        sgguf_write_u64(&b, 5);
        sgguf_write_kv_str(&b, "tokenizer.ggml.model", "gpt2");
        sgguf_write_kv_str(&b, "tokenizer.ggml.pre", "lfm2");
        sgguf_write_kv_i32s(&b, "tokenizer.ggml.token_type", short_types, 2); // comes FIRST!
        sgguf_write_kv_strings(&b, "tokenizer.ggml.tokens", sample_tokens, 5); // comes SECOND!
        sgguf_write_kv_strings(&b, "tokenizer.ggml.merges", sample_merges, 1);
        assert(!run_load_synth_fixture(&b, &tok));
        sgguf_free(&b);
    }

    // 11. Truncated tokens array (P0-D2)
    {
        SynthGGUF b; sgguf_init(&b);
        sgguf_write_u32(&b, 0x46554747);
        sgguf_write_u32(&b, 3);
        sgguf_write_u64(&b, 0);
        sgguf_write_u64(&b, 3);
        sgguf_write_kv_str(&b, "tokenizer.ggml.model", "gpt2");
        sgguf_write_str(&b, "tokenizer.ggml.tokens");
        sgguf_write_u32(&b, 9); // ARRAY
        sgguf_write_u32(&b, 8); // STRING
        sgguf_write_u64(&b, 10); // Declares 10 tokens
        sgguf_write_str(&b, "tok0");
        sgguf_write_str(&b, "tok1"); // Only writes 2 tokens, then file ends!
        assert(!run_load_synth_fixture(&b, &tok));
        sgguf_free(&b);
    }

    // 12. Truncated merges array (P0-D2)
    {
        SynthGGUF b; sgguf_init(&b);
        sgguf_write_u32(&b, 0x46554747);
        sgguf_write_u32(&b, 3);
        sgguf_write_u64(&b, 0);
        sgguf_write_u64(&b, 3);
        sgguf_write_kv_str(&b, "tokenizer.ggml.model", "gpt2");
        sgguf_write_kv_strings(&b, "tokenizer.ggml.tokens", sample_tokens, 5);
        sgguf_write_str(&b, "tokenizer.ggml.merges");
        sgguf_write_u32(&b, 9);
        sgguf_write_u32(&b, 8);
        sgguf_write_u64(&b, 10); // Declares 10 merges
        sgguf_write_str(&b, "a b"); // Only writes 1 merge, then file ends!
        assert(!run_load_synth_fixture(&b, &tok));
        sgguf_free(&b);
    }

    // 13. Duplicate tokens array rejection
    {
        SynthGGUF b; sgguf_init(&b);
        sgguf_write_u32(&b, 0x46554747);
        sgguf_write_u32(&b, 3);
        sgguf_write_u64(&b, 0);
        sgguf_write_u64(&b, 4);
        sgguf_write_kv_str(&b, "tokenizer.ggml.model", "gpt2");
        sgguf_write_kv_strings(&b, "tokenizer.ggml.tokens", sample_tokens, 5);
        sgguf_write_kv_strings(&b, "tokenizer.ggml.tokens", sample_tokens, 5); // Duplicate!
        sgguf_write_kv_strings(&b, "tokenizer.ggml.merges", sample_merges, 1);
        assert(!run_load_synth_fixture(&b, &tok));
        sgguf_free(&b);
    }

    // 14. Deterministic Valid Minimal Synthetic GGUF (Roundtrip verification)
    {
        int32_t types[4] = {3, 1, 1, 1};
        const char* vtokens[4] = {"<|startoftext|>", "a", "b", "ab"};
        const char* vmerges[1] = {"a b"};

        SynthGGUF b; sgguf_init(&b);
        sgguf_write_u32(&b, 0x46554747);
        sgguf_write_u32(&b, 3);
        sgguf_write_u64(&b, 0);
        sgguf_write_u64(&b, 5);
        sgguf_write_kv_str(&b, "tokenizer.ggml.model", "gpt2");
        sgguf_write_kv_str(&b, "tokenizer.ggml.pre", "lfm2");
        sgguf_write_kv_strings(&b, "tokenizer.ggml.tokens", vtokens, 4);
        sgguf_write_kv_i32s(&b, "tokenizer.ggml.token_type", types, 4);
        sgguf_write_kv_strings(&b, "tokenizer.ggml.merges", vmerges, 1);

        assert(run_load_synth_fixture(&b, &tok));
        assert(tok.is_loaded);
        assert(tok.vocab_size == 4);
        assert(tok.merges_count == 1);
        assert(tok.token_types_count == 4);

        // Verify bounds checks on queries
        assert(rudy_native_tokenizer_is_special_token(&tok, 0) == true);
        assert(rudy_native_tokenizer_is_special_token(&tok, 1) == false);
        assert(rudy_native_tokenizer_is_special_token(&tok, -1) == false);
        assert(rudy_native_tokenizer_is_special_token(&tok, 4) == false);
        assert(rudy_native_tokenizer_is_special_token(&tok, 9999) == false);

        assert(rudy_native_tokenizer_token_type(&tok, 0) == 3);
        assert(rudy_native_tokenizer_token_type(&tok, 1) == 1);
        assert(rudy_native_tokenizer_token_type(&tok, -1) == -1);
        assert(rudy_native_tokenizer_token_type(&tok, 4) == -1);
        assert(rudy_native_tokenizer_token_type(&tok, 9999) == -1);

        rudy_native_tokenizer_free(&tok);
        assert(!tok.is_loaded);
        sgguf_free(&b);
    }

    printf("[PASS] test_lfm3_tokenizer_malformed_gguf_fixtures (14 deterministic adversarial cases)\n");
}

static void test_lfm3_tokenizer_long_bpe_token_limits(void) {
    printf("[RUN ] test_lfm3_tokenizer_long_bpe_token_limits\n");

    const char* path = get_real_lfm3_gguf_path();
    if (access(path, 0) != 0) {
        printf("[SKIP] real LFM3 fixture not found\n");
        return;
    }

    RudyNativeTokenizer tok;
    assert(rudy_lfm3_tokenizer_load(path, &tok));

    // 1. Test 500-char unbroken alphabetic sequence
    char long_word[512];
    memset(long_word, 'a', 500);
    long_word[500] = '\0';

    int32_t out_tokens[1024];
    size_t count = 0;
    assert(rudy_native_tokenizer_encode(&tok, long_word, 500, out_tokens, 1024, &count, false, false));
    assert(count > 0);

    size_t dec_len = 0;
    char* decoded = rudy_native_tokenizer_decode(&tok, out_tokens, count, false, &dec_len);
    assert(decoded != NULL);
    assert(dec_len == 500);
    assert(strcmp(decoded, long_word) == 0);
    free(decoded);

    // 2. Test 2000-char unbroken alphanumeric sequence
    char huge_text[2048];
    for (int i = 0; i < 2000; i++) {
        huge_text[i] = (char)('0' + (i % 10));
    }
    huge_text[2000] = '\0';

    int32_t huge_tokens[4096];
    size_t huge_count = 0;
    assert(rudy_native_tokenizer_encode(&tok, huge_text, 2000, huge_tokens, 4096, &huge_count, false, false));
    assert(huge_count > 0);

    size_t huge_dec_len = 0;
    char* huge_dec = rudy_native_tokenizer_decode(&tok, huge_tokens, huge_count, false, &huge_dec_len);
    assert(huge_dec != NULL);
    assert(huge_dec_len == 2000);
    assert(strcmp(huge_dec, huge_text) == 0);
    free(huge_dec);

    rudy_native_tokenizer_free(&tok);
    printf("[PASS] test_lfm3_tokenizer_long_bpe_token_limits (500b & 2000b byte-exact roundtrips)\n");
}

static void test_bitnet_oracle_exact_parity(void) {
    printf("[RUN ] test_bitnet_oracle_exact_parity (19 BitNet reference vectors)\n");

    const char* bitnet_path = "models/ggml-model-i2_s.gguf";
    if (access(bitnet_path, 0) != 0) {
        printf("[SKIP] %s not found on disk, skipping BitNet parity\n", bitnet_path);
        return;
    }

    RudyNativeTokenizer tok;
    assert(rudy_native_tokenizer_load_gguf(bitnet_path, &tok));
    assert(tok.is_loaded);
    assert(tok.model_type == RUDY_NATIVE_TOKENIZER_MODEL_GPT2);
    assert(tok.pre_profile == RUDY_NATIVE_PRE_PROFILE_LLAMA3);
    assert(tok.vocab_size == 128256);
    assert(tok.merges_count == 280147);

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
            assert(tokens_buf[j] == tc->expected_tokens[j]);
        }

        // Test detokenizer roundtrip
        size_t dec_len = 0;
        char* decoded = rudy_native_tokenizer_decode(&tok, tokens_buf, count, false, &dec_len);
        assert(decoded != NULL && "Detokenizer must produce string");
        assert(strcmp(decoded, tc->text) == 0 && "Detokenizer must reproduce original text 100%");
        free(decoded);
    }

    rudy_native_tokenizer_free(&tok);
    printf("[PASS] test_bitnet_oracle_exact_parity (19/19 exact token-ID and roundtrip match)\n");
}

// =============================================================================
// Main Test Suite Entry Point
// =============================================================================

void testNativeLFM3TokenizerSuite(void) {
    printf("\n=== Running testNativeLFM3TokenizerSuite (Phase R8-C) ===\n");

    test_lfm3_tokenizer_load_and_contracts();
    test_lfm3_tokenizer_oracle_exact_parity();
    test_lfm3_tokenizer_roundtrip_decode();
    test_lfm3_streaming_detokenizer();
    test_lfm3_chat_template();
    test_lfm3_tokenizer_fail_closed_defenses();
    test_lfm3_tokenizer_lifecycle();
    test_lfm3_tokenizer_malformed_gguf_fixtures();
    test_lfm3_tokenizer_long_bpe_token_limits();
    test_bitnet_oracle_exact_parity();

    printf("=== testNativeLFM3TokenizerSuite PASSED ===\n\n");
}
