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
    if (content_len > RUDY_LFM3_CHAT_MAX_TOTAL_BYTES ||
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


/* Text-only, typed multi-turn prompt renderer. Structural im_start/im_end/BOS
 * are inserted exclusively as known token IDs; untrusted text uses
 * parse_special=false and is rejected if it produces a control-token ID. */
typedef struct RudyLFM3ChatBuilder {
    char* bytes;
    size_t used;
    size_t capacity;
} RudyLFM3ChatBuilder;

static bool lfm3_builder_add(RudyLFM3ChatBuilder* b, const char* text) {
    if (!b || !b->bytes || !text) return false;
    const size_t n = strlen(text);
    if (n > b->capacity - b->used) return false;
    memcpy(b->bytes + b->used, text, n);
    b->used += n;
    b->bytes[b->used] = '\0';
    return true;
}
static bool lfm3_valid_name(const char* s) {
    if (!s || !s[0]) return false;
    const unsigned char c = (unsigned char)s[0];
    if (!((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_'))
        return false;
    size_t i = 1;
    for (; s[i] && i < 128u; ++i) {
        const unsigned char x = (unsigned char)s[i];
        if (!((x >= 'A' && x <= 'Z') || (x >= 'a' && x <= 'z') ||
              (x >= '0' && x <= '9') || x == '_')) return false;
    }
    return i < 128u;
}
static bool lfm3_has_reserved_markup(const char* s);
static bool lfm3_json_valid_bounded(const char* s, size_t max_bytes);

static bool lfm3_schema_valid(const RudyLFM3ChatTool* tool) {
    if (!tool || !lfm3_valid_name(tool->name) || !tool->schema_json)
        return false;
    const size_t n = strlen(tool->schema_json);
    if (n < 2u || n > 8192u || tool->schema_json[0] != '{' ||
        tool->schema_json[n - 1u] != '}' ||
        lfm3_has_reserved_markup(tool->schema_json) ||
        !lfm3_json_valid_bounded(tool->schema_json,8192u)) return false;
    /* JSON schema must already have been validated by the trusted harness.
     * Merely checking these delimiters is NOT a JSON parser. */
    return true;
}
static const RudyLFM3ChatTool* lfm3_tool_by_name(
    const RudyLFM3ChatTool* tools, size_t count, const char* name) {
    if (!name) return NULL;
    for (size_t i = 0; i < count; ++i)
        if (tools[i].name && strcmp(tools[i].name, name) == 0)
            return &tools[i];
    return NULL;
}

/* Bounded RFC 8259 non-string JSON literal validator.  Normalization of
 * object key ordering/spaces belongs to the trusted Jinja-compatible caller;
 * this code verifies the supplied serialized value is well-formed. */
static void lfm3_json_ws(const char** p) {
    while (**p==' ' || **p=='\n' || **p=='\t' || **p=='\r') ++*p;
}
static bool lfm3_json_hex4(const char** p, unsigned* value) {
    unsigned result=0;
    for (unsigned i=0; i<4; ++i) {
        const unsigned char c=(unsigned char)**p;
        if (!c) return false;
        unsigned digit=0;
        if (c>='0' && c<='9') digit=c-'0';
        else if (c>='a' && c<='f') digit=c-'a'+10u;
        else if (c>='A' && c<='F') digit=c-'A'+10u;
        else return false;
        result=(result<<4u)|digit;
        ++*p;
    }
    *value=result;
    return true;
}
static bool lfm3_json_string(const char** p) {
    if (**p!='"') return false;
    ++*p;
    while (**p && **p!='"') {
        const unsigned char c=(unsigned char)**p;
        if (c<0x20u) return false;
        if (c!='\\') { ++*p; continue; }
        ++*p;
        const char escape=**p;
        if (!escape) return false;
        if (escape=='u') {
            ++*p;
            unsigned hi=0;
            if (!lfm3_json_hex4(p,&hi)) return false;
            if (hi>=0xDC00u && hi<=0xDFFFu) return false;
            if (hi>=0xD800u && hi<=0xDBFFu) {
                if ((*p)[0]!='\\' || (*p)[1]!='u') return false;
                *p+=2;
                unsigned lo=0;
                if (!lfm3_json_hex4(p,&lo) ||
                    lo<0xDC00u || lo>0xDFFFu) return false;
            }
        } else if (escape=='"' || escape=='\\' || escape=='/' ||
                   escape=='b' || escape=='f' || escape=='n' ||
                   escape=='r' || escape=='t') {
            ++*p;
        } else return false;
    }
    if (**p!='"') return false;
    ++*p;
    return true;
}
static bool lfm3_json_value(const char** p, unsigned depth) {
    if (depth>16u) return false;
    lfm3_json_ws(p);
    if (**p=='"') return lfm3_json_string(p);
    if (**p=='[') {
        ++*p;
        lfm3_json_ws(p);
        if (**p==']') { ++*p; return true; }
        for (;;) {
            if (!lfm3_json_value(p,depth+1u)) return false;
            lfm3_json_ws(p);
            if (**p==']') { ++*p; return true; }
            if (**p!=',') return false;
            ++*p;
        }
    }
    if (**p=='{') {
        ++*p;
        lfm3_json_ws(p);
        if (**p=='}') { ++*p; return true; }
        for (;;) {
            if (!lfm3_json_string(p)) return false;
            lfm3_json_ws(p);
            if (**p!=':') return false;
            ++*p;
            if (!lfm3_json_value(p,depth+1u)) return false;
            lfm3_json_ws(p);
            if (**p=='}') { ++*p; return true; }
            if (**p!=',') return false;
            ++*p;
            lfm3_json_ws(p);
        }
    }
    if (strncmp(*p,"true",4)==0) { *p+=4; return true; }
    if (strncmp(*p,"false",5)==0) { *p+=5; return true; }
    if (strncmp(*p,"null",4)==0) { *p+=4; return true; }
    const char* start=*p;
    if (**p=='-') ++*p;
    if (**p=='0') ++*p;
    else if (**p>='1' && **p<='9') {
        do { ++*p; } while (**p>='0' && **p<='9');
    } else return false;
    if (**p=='.') {
        ++*p;
        if (**p<'0' || **p>'9') return false;
        do { ++*p; } while (**p>='0' && **p<='9');
    }
    if (**p=='e' || **p=='E') {
        ++*p;
        if (**p=='+' || **p=='-') ++*p;
        if (**p<'0' || **p>'9') return false;
        do { ++*p; } while (**p>='0' && **p<='9');
    }
    return *p>start;
}
static bool lfm3_json_valid_bounded(const char* value, size_t max_bytes) {
    if (!value) return false;
    const size_t bytes=strlen(value);
    if (!bytes || bytes>max_bytes ||
        value[0]=='"' || value[0]==' ' || value[0]=='\t' ||
        value[0]=='\n' || value[0]=='\r' ||
        lfm3_has_reserved_markup(value) ||
        !valid_utf8_output((const unsigned char*)value,bytes))
        return false;
    const char* p=value;
    if (!lfm3_json_value(&p,0u)) return false;
    return *p=='\0'; /* Outer whitespace and trailing content prohibited. */
}
bool rudy_lfm3_chat_validate_json_argument(const char* value) {
    return lfm3_json_valid_bounded(value,RUDY_LFM3_CHAT_MAX_INPUT_BYTES);
}

static bool lfm3_append_xml_tool_call(RudyLFM3ChatBuilder* b,
                                      const char* function_name,
                                      const RudyLFM3ChatArgument* legacy,
                                      const RudyLFM3ChatTypedArgument* typed,
                                      size_t count) {
    if (!lfm3_valid_name(function_name) ||
        count>RUDY_LFM3_CHAT_MAX_TOOL_ARGS ||
        (count && !legacy && !typed) || (legacy && typed)) return false;
    if (!lfm3_builder_add(b, "<tool_call>\n<function=") ||
        !lfm3_builder_add(b, function_name) ||
        !lfm3_builder_add(b, ">\n")) return false;
    for (size_t i=0; i<count; ++i) {
        const char* name=typed?typed[i].name:legacy[i].name;
        const char* value=typed?typed[i].value:legacy[i].value;
        if (!lfm3_valid_name(name) || !value ||
            strlen(value)>RUDY_LFM3_CHAT_MAX_INPUT_BYTES ||
            lfm3_has_reserved_markup(value)) return false;
        if (typed) {
            if (typed[i].kind==RUDY_LFM3_CHAT_ARG_JSON) {
                if (!rudy_lfm3_chat_validate_json_argument(value)) return false;
            } else if (typed[i].kind!=RUDY_LFM3_CHAT_ARG_STRING) return false;
        }
        if (!lfm3_builder_add(b, "<parameter=") ||
            !lfm3_builder_add(b, name) ||
            !lfm3_builder_add(b, ">\n") ||
            !lfm3_builder_add(b, value) ||
            !lfm3_builder_add(b, "\n</parameter>\n")) return false;
    }
    return lfm3_builder_add(b, "</function>\n</tool_call>");
}


/* Scan structural tags only in internally assembled assistant/tool schemas.
 * User input must never be promoted to structural control tokens. */
static bool lfm3_encode_literal(const RudyNativeTokenizer* t,
                                const char* text, size_t bytes,
                                uint64_t* ids, size_t* n, size_t cap,
                                const char* role_if_first) {
    if (bytes > RUDY_LFM3_CHAT_MAX_TOTAL_BYTES) return false;
    char* piece=(char*)malloc(bytes+1u);
    if (!piece) return false;
    memcpy(piece,text,bytes); piece[bytes]=0;
    bool ok;
    if (role_if_first) {
        ok=add_noncontrol(t,ids,n,cap,role_if_first,piece);
    } else {
        int32_t tmp[RUDY_LFM3_CHAT_MAX_PROMPT_TOKENS];
        size_t used=0;
        ok=rudy_native_tokenizer_encode(
            t,piece,(int64_t)bytes,tmp,
            RUDY_LFM3_CHAT_MAX_PROMPT_TOKENS,&used,false,false);
        if (ok && used>cap-*n) ok=false;
        for(size_t i=0;ok && i<used;++i)
            if (tmp[i]<0 || (uint32_t)tmp[i]>=t->vocab_size ||
                rudy_native_tokenizer_is_special_token(t,tmp[i]))
                ok=false;
        if (ok)
            for(size_t i=0;i<used;++i) ids[(*n)++]=(uint64_t)tmp[i];
    }
    free(piece);
    return ok;
}
static bool lfm3_encode_structured(const RudyNativeTokenizer* t,
                                   const char* role,
                                   const char* body,
                                   uint64_t* ids, size_t* n, size_t cap) {
    static const struct { const char* text; uint32_t id; } tags[] = {
        {"<think>",124901u}, {"</think>",124902u},
        {"<tools>",125017u}, {"</tools>",125018u},
        {"<tool_call>",125019u}, {"</tool_call>",125020u},
        {"<function=",125021u}, {"</function>",125022u},
        {"<parameter=",125023u}, {"</parameter>",125024u},
        {"<tool_response>",125025u}, {"</tool_response>",125026u},
        {"<additional_tools>",125027u}, {"</additional_tools>",125028u}
    };
    const char* p=body;
    bool first=true;
    while (*p) {
        const char* best=NULL;
        size_t found=0;
        for(size_t i=0;i<sizeof(tags)/sizeof(tags[0]);++i) {
            const char* x=strstr(p,tags[i].text);
            if (x && (!best || x<best)) { best=x; found=i; }
        }
        if (!best) break;
        if (!lfm3_encode_literal(t,p,(size_t)(best-p),ids,n,cap,
                                 first?role:NULL))
            return false;
        first=false;
        if (!add_raw(ids,n,cap,tags[found].id)) return false;
        p=best+strlen(tags[found].text);
    }
    return lfm3_encode_literal(t,p,strlen(p),ids,n,cap,first?role:NULL);
}
static bool lfm3_has_reserved_markup(const char* s) {
    if (!s) return false;
    return strstr(s,"<|") || strstr(s,"<function=") ||
        strstr(s,"</function>") || strstr(s,"<parameter=") ||
        strstr(s,"</parameter>") || strstr(s,"<think>") ||
        strstr(s,"</think>") || strstr(s,"<tool_call>") ||
        strstr(s,"</tool_call>") || strstr(s,"<tool_response>") ||
        strstr(s,"</tool_response>") || strstr(s,"<additional_tools>") ||
        strstr(s,"</additional_tools>") || strstr(s,"<tools>") ||
        strstr(s,"</tools>");
}


/* A trusted tool turn is either plain text (with optional legacy reference),
 * or a typed multipart payload. Adjacent tool turns with one call ID are
 * flattened into one official LiquidAI tool response. No tool is executed.
 * All generated structural markup is assembled here, never copied from data. */
static bool lfm3_tool_id_valid(const char* id) {
    if (!id) return true;
    size_t i=0;
    for (; id[i] && i<128u; ++i) {
        const unsigned char c=(unsigned char)id[i];
        if (!((c>='a' && c<='z') || (c>='A' && c<='Z') ||
              (c>='0' && c<='9') || c=='_' || c=='-' || c==':'))
            return false;
    }
    return i>0 && i<128u;
}
static bool lfm3_tool_payload(RudyLFM3ChatBuilder* b,
                              const RudyLFM3ChatTurn* messages,
                              size_t first, size_t last,
                              const RudyLFM3ChatTool* tools,
                              size_t tool_count) {
    const size_t max_parts =
        (size_t)RUDY_LFM3_CHAT_MAX_TURNS * RUDY_LFM3_CHAT_MAX_TOOL_PARTS;
    RudyLFM3ChatPart* items=(RudyLFM3ChatPart*)calloc(max_parts,sizeof(*items));
    if (!items) return false;
    bool ok=true;
    size_t count=0;
    for (size_t m=first; m<=last && ok; ++m) {
        const RudyLFM3ChatTurn* turn=&messages[m];
        const char* content=turn->content ? turn->content : "";
        if (turn->role!=RUDY_LFM3_CHAT_TOOL ||
            !lfm3_tool_id_valid(turn->tool_call_id) ||
            turn->reasoning || turn->tool_call_name || turn->tool_arg_count ||
            turn->tool_args || turn->tool_calls || turn->tool_call_count ||
            turn->tool_part_count>RUDY_LFM3_CHAT_MAX_TOOL_PARTS ||
            ((turn->tool_parts==NULL)!=(turn->tool_part_count==0)) ||
            (turn->tool_part_count &&
             (content[0] || turn->tool_reference_name))) {
            ok=false; break;
        }
        if (turn->tool_part_count) {
            if (turn->tool_part_count>max_parts-count) { ok=false; break; }
            for (size_t j=0;j<turn->tool_part_count;++j)
                items[count++]=turn->tool_parts[j];
        } else {
            if (content[0]) {
                if (count==max_parts) {ok=false;break;}
                items[count++]=(RudyLFM3ChatPart){
                    RUDY_LFM3_CHAT_PART_TEXT,content
                };
            }
            if (turn->tool_reference_name) {
                if (count==max_parts) {ok=false;break;}
                items[count++]=(RudyLFM3ChatPart){
                    RUDY_LFM3_CHAT_PART_REFERENCE,turn->tool_reference_name
                };
            }
        }
    }
    if (ok) ok=lfm3_builder_add(b,"<tool_response>\n");
    bool last_ref=false;
    for (size_t j=0; ok && j<count; ++j) {
        const RudyLFM3ChatPart* item=&items[j];
        const char* v=item->value;
        if (!v || strlen(v)>RUDY_LFM3_CHAT_MAX_INPUT_BYTES) {
            ok=false; break;
        }
        const bool ref=item->kind==RUDY_LFM3_CHAT_PART_REFERENCE;
        if (item->kind!=RUDY_LFM3_CHAT_PART_TEXT &&
            item->kind!=RUDY_LFM3_CHAT_PART_JSON && !ref) {
            ok=false; break;
        }
        if (ref) {
            if (!lfm3_valid_name(v) ||
                !lfm3_tool_by_name(tools,tool_count,v)) {
                ok=false; break;
            }
        } else if (lfm3_has_reserved_markup(v) ||
                   (item->kind==RUDY_LFM3_CHAT_PART_JSON &&
                    !rudy_lfm3_chat_validate_json_argument(v))) {
            ok=false; break;
        }
        if (last_ref && !ref)
            ok=lfm3_builder_add(b,"\n</additional_tools>");
        if (ok && j>0) ok=lfm3_builder_add(b,"\n");
        if (ok && ref && !last_ref)
            ok=lfm3_builder_add(b,"<additional_tools>\n");
        if (ok) {
            const char* rendered=ref
                ? lfm3_tool_by_name(tools,tool_count,v)->schema_json : v;
            ok=lfm3_builder_add(b,rendered);
        }
        last_ref=ref;
    }
    if (ok && last_ref) ok=lfm3_builder_add(b,"\n</additional_tools>");
    if (ok) ok=lfm3_builder_add(b,"\n</tool_response>");
    free(items);
    return ok;
}

bool rudy_lfm3_chat_encode_messages(const RudyNativeTokenizer* t,
                                    const char* system_text,
                                    const RudyLFM3ChatTurn* messages,
                                    size_t message_count,
                                    const RudyLFM3ChatTool* tools,
                                    size_t tool_count,
                                    bool enable_thinking,
                                    bool preserve_thinking,
                                    uint64_t* out_prompt_ids,
                                    size_t output_capacity,
                                    size_t* out_prompt_count) {
    if (!tokenizer_valid(t) || !messages ||
        message_count == 0 || message_count > RUDY_LFM3_CHAT_MAX_TURNS ||
        tool_count > RUDY_LFM3_CHAT_MAX_TOOLS || (tool_count && !tools) ||
        !out_prompt_ids || !out_prompt_count || output_capacity == 0 ||
        (system_text && strlen(system_text) > RUDY_LFM3_CHAT_MAX_INPUT_BYTES) ||
        lfm3_has_reserved_markup(system_text))
        return false;
    if (output_capacity > RUDY_LFM3_CHAT_MAX_PROMPT_TOKENS)
        output_capacity = RUDY_LFM3_CHAT_MAX_PROMPT_TOKENS;
    for (size_t i=0; i<tool_count; ++i) {
        if (!lfm3_schema_valid(&tools[i])) return false;
        for (size_t j=0; j<i; ++j)
            if (strcmp(tools[i].name,tools[j].name)==0) return false;
    }
    size_t last_user = SIZE_MAX;
    for (size_t i=0; i<message_count; ++i)
        if (messages[i].role == RUDY_LFM3_CHAT_USER) last_user = i;
    if (last_user == SIZE_MAX) return false;

    uint64_t* tokens = (uint64_t*)malloc(
        RUDY_LFM3_CHAT_MAX_PROMPT_TOKENS * sizeof(uint64_t));
    char* scratch = (char*)malloc(RUDY_LFM3_CHAT_MAX_TOTAL_BYTES + 1u);
    if (!tokens || !scratch) { free(tokens); free(scratch); return false; }
    RudyLFM3ChatBuilder b = {
        scratch, 0, RUDY_LFM3_CHAT_MAX_TOTAL_BYTES
    };
    scratch[0] = '\0';
    bool ok = true;
    size_t n = 0, total_bytes = 0;
    if (!add_raw(tokens, &n, output_capacity, RUDY_LFM3_BOS_TOKEN_ID))
        ok = false;

    /* The official Jinja template appends visible non-deferred definitions
     * to the optional system message, wrapped in <tools>...</tools>. */
    if (ok && system_text && system_text[0])
        ok = lfm3_builder_add(&b, system_text);
    bool any_tools = false;
    for (size_t i=0; i<tool_count; ++i) {
        if (tools[i].defer_loading) continue;
        if (!any_tools) {
            if (b.used && !lfm3_builder_add(&b, "\n\n")) { ok=false; break; }
            if (!lfm3_builder_add(&b, "<tools>\n")) { ok=false; break; }
        } else if (!lfm3_builder_add(&b, "\n")) { ok=false; break; }
        if (!lfm3_builder_add(&b, tools[i].schema_json)) { ok=false; break; }
        any_tools = true;
    }
    if (ok && any_tools) ok = lfm3_builder_add(&b, "\n</tools>");
    if (ok && b.used) {
        if (!add_raw(tokens, &n, output_capacity, LFM3_IM_START_TOKEN_ID) ||
            !lfm3_encode_structured(t,"system",b.bytes,
                                    tokens,&n,output_capacity) ||
            !add_raw(tokens, &n, output_capacity, RUDY_LFM3_EOS_TOKEN_ID) ||
            !add_noncontrol(t, tokens, &n, output_capacity, "", ""))
            ok = false;
        total_bytes = b.used;
    }

    for (size_t i=0; ok && i<message_count; ++i) {
        const RudyLFM3ChatTurn* msg = &messages[i];
        const char* content = msg->content ? msg->content : "";
        const size_t bytes = strlen(content);
        if (bytes > RUDY_LFM3_CHAT_MAX_INPUT_BYTES ||
            lfm3_has_reserved_markup(content) ||
            total_bytes > RUDY_LFM3_CHAT_MAX_TOTAL_BYTES - bytes) {
            ok=false; break;
        }
        total_bytes += bytes;
        b.used = 0;
        scratch[0] = '\0';
        const char* role = NULL;
        if (msg->role == RUDY_LFM3_CHAT_USER) {
            role = "user";
            if (msg->reasoning || msg->tool_call_name ||
                msg->tool_arg_count || msg->tool_reference_name ||
                msg->tool_calls || msg->tool_call_count ||
                msg->tool_call_id || msg->tool_parts || msg->tool_part_count)
                { ok=false; break; }
            ok = lfm3_builder_add(&b, content);
        } else if (msg->role == RUDY_LFM3_CHAT_ASSISTANT) {
            role = "assistant";
            if (msg->tool_reference_name || msg->tool_call_id ||
                msg->tool_parts || msg->tool_part_count ||
                (!msg->tool_call_name && msg->tool_arg_count) ||
                msg->tool_call_count > RUDY_LFM3_CHAT_MAX_CALLS_PER_TURN ||
                ((msg->tool_call_count == 0) != (msg->tool_calls == NULL)) ||
                (msg->tool_call_count && (msg->tool_call_name ||
                                          msg->tool_args || msg->tool_arg_count)))
                { ok=false; break; }
            if (msg->tool_call_name &&
                !lfm3_tool_by_name(tools,tool_count,msg->tool_call_name))
                { ok=false; break; }
            for (size_t j=0; j<msg->tool_call_count; ++j) {
                if (!lfm3_tool_by_name(tools,tool_count,msg->tool_calls[j].name))
                    { ok=false; break; }
            }
            if (!ok) break;
            if (msg->reasoning && (preserve_thinking || i > last_user)) {
                if (strlen(msg->reasoning) > RUDY_LFM3_CHAT_MAX_INPUT_BYTES ||
                    lfm3_has_reserved_markup(msg->reasoning)) { ok=false; break; }
                ok = lfm3_builder_add(&b, "<think>") &&
                     lfm3_builder_add(&b, msg->reasoning) &&
                     lfm3_builder_add(&b, "</think>");
            } else {
                ok = lfm3_builder_add(&b, "<think></think>");
            }
            if (ok) ok = lfm3_builder_add(&b, content);
            if (ok && msg->tool_call_name)
                ok = lfm3_append_xml_tool_call(&b,msg->tool_call_name,
                                               msg->tool_args,NULL,
                                               msg->tool_arg_count);
            for (size_t j=0; ok && j<msg->tool_call_count; ++j) {
                const RudyLFM3ChatFunctionCall* call=&msg->tool_calls[j];
                if (j && !lfm3_builder_add(&b,"\n\n")) { ok=false; break; }
                ok=lfm3_append_xml_tool_call(
                    &b,call->name,NULL,call->arguments,call->argument_count);
            }
        } else if (msg->role == RUDY_LFM3_CHAT_TOOL) {
            role = "tool";
            /* Upstream merges consecutive TOOL turns with matching nonempty
             * call IDs into one role frame. An absent ID never merges. */
            size_t last=i;
            if (msg->tool_call_id && lfm3_tool_id_valid(msg->tool_call_id)) {
                while (last+1u<message_count &&
                       messages[last+1u].role==RUDY_LFM3_CHAT_TOOL &&
                       messages[last+1u].tool_call_id &&
                       strcmp(msg->tool_call_id,
                              messages[last+1u].tool_call_id)==0)
                    ++last;
            }
            ok=lfm3_tool_payload(&b,messages,i,last,tools,tool_count);
            i=last;
        } else { ok = false; break; }
        if (!ok || total_bytes >
            RUDY_LFM3_CHAT_MAX_TOTAL_BYTES - b.used)
            { ok = false; break; }
        total_bytes += b.used;
        if (!add_raw(tokens,&n,output_capacity,LFM3_IM_START_TOKEN_ID) ||
            !(msg->role == RUDY_LFM3_CHAT_USER
                ? add_noncontrol(t,tokens,&n,output_capacity,role,b.bytes)
                : lfm3_encode_structured(t,role,b.bytes,
                                          tokens,&n,output_capacity)) ||
            !add_raw(tokens,&n,output_capacity,RUDY_LFM3_EOS_TOKEN_ID) ||
            !add_noncontrol(t,tokens,&n,output_capacity,"",""))
            ok = false;
    }
    if (ok) {
        ok = add_raw(tokens,&n,output_capacity,LFM3_IM_START_TOKEN_ID) &&
             add_noncontrol(t,tokens,&n,output_capacity,"assistant","");
    }
    if (ok) {
        ok = add_raw(tokens,&n,output_capacity,124901u);
        if (ok && !enable_thinking)
            ok = add_raw(tokens,&n,output_capacity,124902u);
    }
    if (ok) {
        memcpy(out_prompt_ids,tokens,n*sizeof(*tokens));
        *out_prompt_count = n;
    }
    free(scratch);
    free(tokens);
    return ok;
}

bool rudy_lfm3_chat_generate_messages(const RudyNativeTokenizer* t,
                                      RudyLFM3ForwardSession* session,
                                      const char* system_text,
                                      const RudyLFM3ChatTurn* messages,
                                      size_t message_count,
                                      const RudyLFM3ChatTool* tools,
                                      size_t tool_count,
                                      bool enable_thinking,
                                      bool preserve_thinking,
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
        strcmp(t->model_path,session->model->base.model_path)!=0 ||
        !output_utf8 || !output_token_ids || !out_generated_count ||
        !out_utf8_bytes || text_capacity==0 ||
        text_capacity>RUDY_LFM3_CHAT_MAX_OUTPUT_BYTES ||
        max_new_tokens==0 ||
        max_new_tokens>RUDY_LFM3_GREEDY_GENERATION_MAX_TOKENS ||
        output_capacity<max_new_tokens) return false;
    uint64_t* prompt=(uint64_t*)calloc(
        RUDY_LFM3_CHAT_MAX_PROMPT_TOKENS,sizeof(uint64_t));
    uint64_t* generated=(uint64_t*)calloc(max_new_tokens,sizeof(uint64_t));
    float* scores=(float*)calloc(max_new_tokens,sizeof(float));
    char* decoded=(char*)malloc(text_capacity);
    if (!prompt || !generated || !scores || !decoded) {
        free(prompt);free(generated);free(scores);free(decoded);
        return false;
    }
    size_t prompt_count=0, count=0, bytes=0;
    bool ok = rudy_lfm3_chat_encode_messages(
        t, system_text, messages, message_count, tools, tool_count,
        enable_thinking, preserve_thinking, prompt,
        RUDY_LFM3_CHAT_MAX_PROMPT_TOKENS, &prompt_count);
    if (ok) ok = rudy_lfm3_generate_greedy_ids(
        session,prompt,prompt_count,max_new_tokens,stop_on_eos,
        generated,scores,max_new_tokens,&count);
    if (ok) ok = rudy_lfm3_chat_decode_ids(
        t,generated,count,false,decoded,text_capacity,&bytes);
    if (ok) {
        memcpy(output_utf8,decoded,bytes+1u);
        memcpy(output_token_ids,generated,count*sizeof(uint64_t));
        if (output_logits) memcpy(output_logits,scores,count*sizeof(float));
        *out_generated_count=count;
        *out_utf8_bytes=bytes;
    } else if (session->magic==RUDY_LFM3_FORWARD_SESSION_MAGIC &&
               session->next_token>0) {
        (void)rudy_lfm3_forward_session_reset(session);
    }
    free(prompt);free(generated);free(scores);free(decoded);
    return ok;
}

static bool lfm3_copy_identifier(char* dest, size_t cap,
                                  const char* start, size_t bytes) {
    if (!dest || !start || bytes == 0 || bytes >= cap) return false;
    memcpy(dest,start,bytes);
    dest[bytes] = '\0';
    return lfm3_valid_name(dest);
}


/* Any incomplete/nested tool-control markup in prose is ambiguous: fail
 * closed rather than extracting a partial call from a malformed reply. */
static bool lfm3_stray_tool_markup(const char* start, const char* stop) {
    static const char* const tags[]={
        "<tool_call", "</tool_call>", "<function=", "</function>",
        "<parameter=", "</parameter>", "<tool_response",
        "</tool_response>", "<additional_tools", "</additional_tools>"
    };
    for (size_t i=0;i<sizeof(tags)/sizeof(tags[0]);++i) {
        const char* found=strstr(start,tags[i]);
        if (found && (!stop || found<stop)) return true;
    }
    return false;
}

/* Strict, non-executing XML tool-call parser. Tool arguments remain strings.
 * The caller must separately enforce schema types and tenant capabilities. */
bool rudy_lfm3_chat_parse_tool_calls(const char* generated_text,
                                    RudyLFM3ParsedToolCall* output_calls,
                                    size_t output_capacity,
                                    size_t* out_call_count) {
    if (!generated_text || !output_calls || !out_call_count ||
        output_capacity == 0 ||
        output_capacity > RUDY_LFM3_CHAT_MAX_PARSED_CALLS ||
        strlen(generated_text) > RUDY_LFM3_CHAT_MAX_OUTPUT_BYTES)
        return false;
    RudyLFM3ParsedToolCall* tmp=(RudyLFM3ParsedToolCall*)calloc(
        output_capacity,sizeof(*tmp));
    if (!tmp) return false;
    size_t count=0;
    const char* p=generated_text;
    bool success=true;
    for (;;) {
        const char* start=strstr(p,"<tool_call>");
        if (lfm3_stray_tool_markup(p,start)) { success=false; break; }
        if (!start) break;
        if (count >= output_capacity) { success=false; break; }
        p=start+strlen("<tool_call>");
        if (*p!='\n') { success=false; break; }
        ++p;
        if (strncmp(p,"<function=",10)!=0) { success=false; break; }
        p+=10;
        const char* end=strchr(p,'>');
        if (!end || !lfm3_copy_identifier(
                tmp[count].function_name,sizeof(tmp[count].function_name),
                p,(size_t)(end-p))) { success=false; break; }
        p=end+1;
        if (*p!='\n') { success=false; break; }
        ++p;
        for (;;) {
            if (strncmp(p,"</function>\n</tool_call>",24)==0) {
                p+=24;
                break;
            }
            if (tmp[count].argument_count >= RUDY_LFM3_CHAT_MAX_TOOL_ARGS ||
                strncmp(p,"<parameter=",11)!=0) {
                success=false; break;
            }
            p+=11;
            end=strchr(p,'>');
            RudyLFM3ParsedArgument* arg=&tmp[count].arguments[
                tmp[count].argument_count];
            if (!end || !lfm3_copy_identifier(
                    arg->name,sizeof(arg->name),p,(size_t)(end-p))) {
                success=false; break;
            }
            p=end+1;
            if (*p!='\n') { success=false; break; }
            ++p;
            end=strstr(p,"\n</parameter>\n");
            if (!end || (size_t)(end-p)>=sizeof(arg->value)) {
                success=false; break;
            }
            const size_t vlen=(size_t)(end-p);
            if (lfm3_stray_tool_markup(p,end)) { success=false; break; }
            memcpy(arg->value,p,vlen);
            arg->value[vlen]='\0';
            if (lfm3_has_reserved_markup(arg->value)) { success=false; break; }
            bool duplicate=false;
            for (size_t k=0;k<tmp[count].argument_count;++k)
                if (strcmp(tmp[count].arguments[k].name,arg->name)==0)
                    duplicate=true;
            if (duplicate) { success=false; break; }
            ++tmp[count].argument_count;
            p=end+strlen("\n</parameter>\n");
        }
        if (!success) break;
        ++count;
    }
    if (success) {
        memcpy(output_calls,tmp,count*sizeof(*tmp));
        *out_call_count=count;
    }
    free(tmp);
    return success;
}
