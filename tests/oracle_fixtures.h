/* Auto-generated BitNet Oracle Input-Token Sequences for R2 Certification */
#ifndef RUDY_AI_NATIVE_ORACLE_FIXTURES_H
#define RUDY_AI_NATIVE_ORACLE_FIXTURES_H

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>

typedef struct RudyOracleTestCase {
    const char* name;
    const char* text;
    bool parse_special;
    size_t expected_count;
    const int32_t* expected_tokens;
} RudyOracleTestCase;

static const int32_t k_oracle_prompt_0_japan[5] = {
    791, 6864, 315, 6457, 374
};

static const int32_t k_oracle_prompt_1_math[6] = {
    3923, 374, 4848, 3115, 8254, 30
};

static const int32_t k_oracle_prompt_2_hamlet[5] = {
    15546, 6267, 9777, 1169, 30
};

static const int32_t k_oracle_prompt_3_mars[9] = {
    23956, 11841, 374, 3967, 439, 279, 3816, 29935, 30
};

static const int32_t k_oracle_prompt_4_indonesia[8] = {
    32, 6733, 19185, 84, 597, 6217, 24922, 30
};

static const int32_t k_oracle_en_contractions[21] = {
    2181, 596, 11, 568, 3358, 11, 814, 3077, 11, 13434, 956, 11, 1541, 956, 11, 358, 2846, 11, 499, 4265, 13
};

static const int32_t k_oracle_numbers_digits[4] = {
    4513, 10961, 16474, 15
};

static const int32_t k_oracle_numbers_float[7] = {
    18, 13, 9335, 20128, 21598, 22905, 24531
};

static const int32_t k_oracle_punctuation_symbols[20] = {
    0, 31, 49177, 46999, 5, 9, 368, 62, 22192, 31792, 6390, 91, 26, 1232, 498, 1761, 21806, 30, 63, 93
};

static const int32_t k_oracle_emojis[22] = {
    9906, 62904, 233, 1917, 11410, 234, 235, 0, 11410, 248, 222, 9468, 236, 231, 38798, 101, 9468, 229, 106, 9468, 229, 102
};

static const int32_t k_oracle_whitespace_newlines[11] = {
    256, 2380, 12908, 271, 7530, 40127, 319, 34, 81758, 197, 8750
};

static const int32_t k_oracle_whitespace_edges[5] = {
    256, 6522, 323, 28848, 262
};

static const int32_t k_oracle_accented_latin[9] = {
    936, 59958, 9517, 1264, 978, 95980, 588, 48790, 38026
};

static const int32_t k_oracle_japanese[2] = {
    90115, 102616
};

static const int32_t k_oracle_chinese[7] = {
    57668, 53901, 3922, 17792, 49792, 118034, 6447
};

static const int32_t k_oracle_cyrillic[6] = {
    54745, 28089, 8341, 11, 115388, 0
};

static const int32_t k_oracle_arabic[6] = {
    101244, 30925, 103645, 100700, 24102, 101952
};

static const int32_t k_oracle_chat_markers[16] = {
    128000, 128006, 882, 128007, 271, 9906, 11, 1268, 527, 499, 30, 128009, 128006, 78191, 128007, 271
};

static const int32_t k_oracle_long_string[94] = {
    791, 80219, 15840, 4221, 320, 49, 18339, 27317, 348, 22, 13, 4146, 13, 16, 8, 5280, 264, 1579, 58574, 10068, 45478, 15964, 369, 6631, 7099, 293, 16, 13, 2970, 13, 1102, 67349, 72717, 661, 14661, 468, 304, 30769, 16, 11, 220, 15, 11, 489, 16, 92, 449, 220, 23, 15615, 93595, 2085, 9434, 15964, 20113, 13, 1789, 3187, 25, 711, 4741, 2120, 25, 27127, 8, 1492, 27127, 25, 471, 7990, 55028, 2120, 11, 468, 8, 489, 15837, 13, 6914, 596, 10356, 56541, 520, 8451, 284, 220, 15, 13, 868, 449, 220, 1041, 26771, 0
};

static const RudyOracleTestCase k_oracle_test_cases[19] = {
    { "prompt_0_japan", "The capital of Japan is", false, 5, k_oracle_prompt_0_japan },
    { "prompt_1_math", "What is six times seven?", false, 6, k_oracle_prompt_1_math },
    { "prompt_2_hamlet", "Who wrote Hamlet?", false, 5, k_oracle_prompt_2_hamlet },
    { "prompt_3_mars", "Which planet is known as the Red Planet?", false, 9, k_oracle_prompt_3_mars },
    { "prompt_4_indonesia", "Apa ibu kota Indonesia?", false, 8, k_oracle_prompt_4_indonesia },
    { "en_contractions", "It's, he'll, they've, shouldn't, don't, I'm, you'd.", false, 21, k_oracle_en_contractions },
    { "numbers_digits", "1234567890", false, 4, k_oracle_numbers_digits },
    { "numbers_float", "3.141592653589793", false, 7, k_oracle_numbers_float },
    { "punctuation_symbols", "!@#$%^&*()_+-=[]{}|;':\",./<>?`~", false, 20, k_oracle_punctuation_symbols },
    { "emojis", "Hello 👋 world 🌍! 🚀🎉✨🇮🇩", false, 22, k_oracle_emojis },
    { "whitespace_newlines", "   three spaces\n\nDouble newline\r\nCRLF\tTab", false, 11, k_oracle_whitespace_newlines },
    { "whitespace_edges", "   leading and trailing   ", false, 5, k_oracle_whitespace_edges },
    { "accented_latin", "café résumé naïve São Paulo", false, 9, k_oracle_accented_latin },
    { "japanese", "こんにちは世界", false, 2, k_oracle_japanese },
    { "chinese", "你好，人工智能！", false, 7, k_oracle_chinese },
    { "cyrillic", "Привет, мир!", false, 6, k_oracle_cyrillic },
    { "arabic", "مرحبا بالعالم", false, 6, k_oracle_arabic },
    { "chat_markers", "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nHello, how are you?<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n", true, 16, k_oracle_chat_markers },
    { "long_string", "The Rudy programming language (RudyLang v7.256.1) implements a high-performance native inference runtime for BitNet b1.58. It evaluates ternary weights W in {-1, 0, +1} with 8-bit activations without external runtime dependencies. For example: def forward(x: Tensor) -> Tensor: return torch.matmul(x, W) + bias. Let's verify convergence at alpha = 0.15 with 100 iterations!", false, 94, k_oracle_long_string },
};

#define RUDY_ORACLE_TEST_COUNT 19

#endif // RUDY_AI_NATIVE_ORACLE_FIXTURES_H
