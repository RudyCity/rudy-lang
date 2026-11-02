#include "rudy/ai/native/lfm3_chat.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>

#define LFM3_IM_START_TOKEN_ID 124899u

static bool tokenizer_valid(const RudyNativeTokenizer* t) {
    return t && t->is_loaded && t->id_to_token && t->token_lens &&
        t->vocab_size == RUDY_LFM3_VOCAB_SIZE &&
        t->model_type == RUDY_NATIVE_TOKENIZER_MODEL_GPT2 &&
        t->pre_profile == RUDY_NATIVE_PRE_PROFILE_LFM2 &&
        t->bos_token_id == RUDY_LFM3_BOS_TOKEN_ID &&
        t->eos_token_id == RUDY_LFM3_EOS_TOKEN_ID &&
        t->pad_token_id == RUDY_LFM3_PAD_TOKEN_ID &&
        LFM3_IM_START_TOKEN_ID < t->vocab_size &&
        t->id_to_token[LFM3_IM_START_TOKEN_ID] &&
        strcmp(t->id_to_token[LFM3_IM_START_TOKEN_ID], "<|im_start|>") == 0 &&
        t->id_to_token[RUDY_LFM3_EOS_TOKEN_ID] &&
        strcmp(t->id_to_token[RUDY_LFM3_EOS_TOKEN_ID], "<|im_end|>") == 0 &&
        t->id_to_token[RUDY_LFM3_BOS_TOKEN_ID] &&
        strcmp(t->id_to_token[RUDY_LFM3_BOS_TOKEN_ID], "<|startoftext|>") == 0 &&
        t->id_to_token[124901] && t->id_to_token[124902] &&
        strcmp(t->id_to_token[124901], "<think>") == 0 &&
        strcmp(t->id_to_token[124902], "</think>") == 0;
}

static bool add_raw(uint64_t* ids, size_t* n, size_t cap, uint64_t id) {
    if (*n >= cap) return false;
    ids[(*n)++] = id;
    return true;
}

static bool add_noncontrol(const RudyNativeTokenizer* t,
                           uint64_t* ids, size_t* n, size_t cap,
                           const char* role, const char* text) {
    if (!t || !role || !text || !ids || !n || *n > cap) return false;
    const size_t role_len = strlen(role), content_len = strlen(text);
    if (content_len > RUDY_LFM3_CHAT_MAX_INPUT_BYTES ||
        role_len > SIZE_MAX - content_len - 2u) return false;
    /* Strict structural role is fixed by caller, not provided by the user. */
    const size_t total = role_len + 1u + content_len;
    char* source = (char*)malloc(total + 1u);
    if (!source) return false;
    memcpy(source, role, role_len);
    source[role_len] = '\n';
    memcpy(source + role_len + 1u, text, content_len);
    source[total] = '\0';

    int32_t tmp[RUDY_LFM3_CHAT_MAX_PROMPT_TOKENS];
    size_t consumed = 0;
    const bool ok = rudy_native_tokenizer_encode(
        t, source, (int64_t)total, tmp, RUDY_LFM3_CHAT_MAX_PROMPT_TOKENS,
        &consumed, false, false);
    free(source);
    if (!ok || consumed > cap - *n) return false;
    for (size_t i = 0; i < consumed; ++i) {
        if (tmp[i] < 0 || (uint32_t)tmp[i] >= t->vocab_size ||
            rudy_native_tokenizer_is_special_token(t, tmp[i]))
            return false;
    }
    for (size_t i = 0; i < consumed; ++i)
        ids[(*n)++] = (uint64_t)(uint32_t)tmp[i];
    return true;
}

bool rudy_lfm3_chat_encode_user_prompt(const RudyNativeTokenizer* t,
                                      const char* system_text,
                                      const char* user_text,
                                      bool enable_thinking,
                                      uint64_t* out_prompt_ids,
                                      size_t output_capacity,
                                      size_t* out_prompt_count) {
    if (!tokenizer_valid(t) || !user_text || !out_prompt_ids ||
        !out_prompt_count || output_capacity == 0) return false;
    if (output_capacity > RUDY_LFM3_CHAT_MAX_PROMPT_TOKENS)
        output_capacity = RUDY_LFM3_CHAT_MAX_PROMPT_TOKENS;
    if (strlen(user_text) > RUDY_LFM3_CHAT_MAX_INPUT_BYTES ||
        (system_text && strlen(system_text) > RUDY_LFM3_CHAT_MAX_INPUT_BYTES))
        return false;
    uint64_t tmp[RUDY_LFM3_CHAT_MAX_PROMPT_TOKENS];
    size_t n = 0;
    if (!add_raw(tmp, &n, output_capacity, RUDY_LFM3_BOS_TOKEN_ID))
        return false;
    if (system_text && system_text[0]) {
        if (!add_raw(tmp, &n, output_capacity, LFM3_IM_START_TOKEN_ID) ||
            !add_noncontrol(t, tmp, &n, output_capacity, "system", system_text) ||
            !add_raw(tmp, &n, output_capacity, RUDY_LFM3_EOS_TOKEN_ID))
            return false;
        /* The GGUF chat template includes a newline after im_end. */
        if (!add_noncontrol(t, tmp, &n, output_capacity, "", ""))
            return false;
    }
    if (!add_raw(tmp, &n, output_capacity, LFM3_IM_START_TOKEN_ID) ||
        !add_noncontrol(t, tmp, &n, output_capacity, "user", user_text) ||
        !add_raw(tmp, &n, output_capacity, RUDY_LFM3_EOS_TOKEN_ID) ||
        !add_noncontrol(t, tmp, &n, output_capacity, "", "") ||
        !add_raw(tmp, &n, output_capacity, LFM3_IM_START_TOKEN_ID) ||
        !add_noncontrol(t, tmp, &n, output_capacity, "assistant", ""))
        return false;

    if (enable_thinking) {
        if (!add_raw(tmp, &n, output_capacity, 124901u))
            return false;
    } else {
        if (!add_raw(tmp, &n, output_capacity, 124901u) ||
            !add_raw(tmp, &n, output_capacity, 124902u))
            return false;
    }
    memcpy(out_prompt_ids, tmp, n * sizeof(uint64_t));
    *out_prompt_count = n;
    return true;
}

/* Strict output validation: a sampling cut at a byte-level BPE boundary can
 * otherwise expose truncated Unicode as if it were a valid UTF-8 response. */
static bool valid_utf8_output(const unsigned char* s, size_t n) {
    size_t i = 0;
    while (i < n) {
        const unsigned char c = s[i];
        if (c < 0x80u) { ++i; continue; }
        if (c >= 0xC2u && c <= 0xDFu) {
            if (i + 1u >= n || (s[i+1u] & 0xC0u) != 0x80u) return false;
            i += 2u;
        } else if (c >= 0xE0u && c <= 0xEFu) {
            if (i + 2u >= n ||
                (s[i+1u] & 0xC0u) != 0x80u ||
                (s[i+2u] & 0xC0u) != 0x80u ||
                (c == 0xE0u && s[i+1u] < 0xA0u) ||
                (c == 0xEDu && s[i+1u] > 0x9Fu))
                return false;
            i += 3u;
        } else if (c >= 0xF0u && c <= 0xF4u) {
            if (i + 3u >= n ||
                (s[i+1u] & 0xC0u) != 0x80u ||
                (s[i+2u] & 0xC0u) != 0x80u ||
                (s[i+3u] & 0xC0u) != 0x80u ||
                (c == 0xF0u && s[i+1u] < 0x90u) ||
                (c == 0xF4u && s[i+1u] > 0x8Fu))
                return false;
            i += 4u;
        } else return false;
    }
    return true;
}

bool rudy_lfm3_chat_decode_ids(const RudyNativeTokenizer* t,
                              const uint64_t* generated_ids,
                              size_t id_count,
                              bool skip_special,
                              char* output_utf8,
                              size_t output_capacity,
                              size_t* out_utf8_bytes) {
    if (!tokenizer_valid(t) || !generated_ids || !output_utf8 ||
        !out_utf8_bytes || id_count == 0 ||
        id_count > RUDY_LFM3_GREEDY_GENERATION_MAX_TOKENS ||
        output_capacity == 0 || output_capacity > RUDY_LFM3_CHAT_MAX_OUTPUT_BYTES)
        return false;
    int32_t tmp[RUDY_LFM3_GREEDY_GENERATION_MAX_TOKENS];
    for (size_t i = 0; i < id_count; ++i) {
        if (generated_ids[i] >= t->vocab_size) return false;
        tmp[i] = (int32_t)generated_ids[i];
    }
    size_t bytes = 0;
    char* text = rudy_native_tokenizer_decode(
        t, tmp, id_count, skip_special, &bytes);
    if (!text) return false;
    if (bytes >= output_capacity || memchr(text, '\0', bytes) ||
        !valid_utf8_output((const unsigned char*)text, bytes)) {
        free(text);
        return false;
    }
    memcpy(output_utf8, text, bytes + 1u);
    *out_utf8_bytes = bytes;
    free(text);
    return true;
}

bool rudy_lfm3_chat_generate(const RudyNativeTokenizer* t,
                             RudyLFM3ForwardSession* session,
                             const char* system_text,
                             const char* user_text,
                             bool enable_thinking,
                             uint32_t max_new_tokens,
                             bool stop_on_eos,
                             char* output_utf8,
                             size_t text_capacity,
                             uint64_t* output_token_ids,
                             float* output_logits,
                             size_t output_capacity,
                             size_t* out_generated_count,
                             size_t* out_utf8_bytes) {
    if (!tokenizer_valid(t) || !session || !session->model ||
        !session->model->is_fully_validated ||
        strcmp(t->model_path, session->model->base.model_path) != 0 ||
        !output_utf8 || text_capacity == 0 ||
        text_capacity > RUDY_LFM3_CHAT_MAX_OUTPUT_BYTES ||
        !output_token_ids || !out_generated_count || !out_utf8_bytes ||
        !max_new_tokens ||
        max_new_tokens > RUDY_LFM3_GREEDY_GENERATION_MAX_TOKENS ||
        output_capacity < max_new_tokens)
        return false;
    uint64_t ids[RUDY_LFM3_CHAT_MAX_PROMPT_TOKENS];
    size_t prompt_count = 0;
    if (!rudy_lfm3_chat_encode_user_prompt(
            t, system_text, user_text, enable_thinking,
            ids, RUDY_LFM3_CHAT_MAX_PROMPT_TOKENS, &prompt_count))
        return false;
    uint64_t generated[RUDY_LFM3_GREEDY_GENERATION_MAX_TOKENS];
    float scores[RUDY_LFM3_GREEDY_GENERATION_MAX_TOKENS];
    size_t count = 0, bytes = 0;
    char* text = (char*)malloc(text_capacity);
    if (!text) return false;
    bool ok = rudy_lfm3_generate_greedy_ids(
        session, ids, prompt_count, max_new_tokens, stop_on_eos,
        generated, scores, RUDY_LFM3_GREEDY_GENERATION_MAX_TOKENS, &count);
    if (ok)
        ok = rudy_lfm3_chat_decode_ids(
            t, generated, count, true, text, text_capacity, &bytes);
    if (ok) {
        memcpy(output_utf8, text, bytes + 1);
        memcpy(output_token_ids, generated, count * sizeof(uint64_t));
        if (output_logits) memcpy(output_logits, scores, count * sizeof(float));
        *out_generated_count = count;
        *out_utf8_bytes = bytes;
    } else if (session->magic == RUDY_LFM3_FORWARD_SESSION_MAGIC &&
               session->next_token > 0) {
        (void)rudy_lfm3_forward_session_reset(session);
    }
    free(text);
    return ok;
}
