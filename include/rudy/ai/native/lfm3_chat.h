#ifndef RUDY_AI_NATIVE_LFM3_CHAT_H
#define RUDY_AI_NATIVE_LFM3_CHAT_H

#include "rudy/ai/native/lfm3_generate.h"
#include "rudy/ai/native/tokenizer.h"

#ifdef __cplusplus
extern "C" {
#endif

#define RUDY_LFM3_CHAT_MAX_INPUT_BYTES 4096u
#define RUDY_LFM3_CHAT_MAX_PROMPT_TOKENS 8192u
#define RUDY_LFM3_CHAT_MAX_OUTPUT_BYTES 16384u
#define RUDY_LFM3_CHAT_MAX_TURNS 64u
#define RUDY_LFM3_CHAT_MAX_TOOLS 32u
#define RUDY_LFM3_CHAT_MAX_TOOL_ARGS 16u
#define RUDY_LFM3_CHAT_MAX_TOTAL_BYTES 32768u

/* Strict chat prompt subset of the GGUF LFM3 chat template:
 * optional system message, one user message, assistant generation prefix.
 * The untrusted message content is tokenized with parse_special=false,
 * so it cannot inject <|im_start|>, <|im_end|>, <think>, etc as control IDs.
 * No tools, multimodal content, assistant history or structured content.
 * add_bos=false is deliberate: the structural BOS ID is inserted explicitly.
 *
 * The user/system header and content are encoded together as ordinary text
 * to preserve BPE merges across the newline/header boundary.
 * Caller owns output and receives it only after full validation.
 */
bool rudy_lfm3_chat_encode_user_prompt(const RudyNativeTokenizer* tokenizer,
                                      const char* system_text,
                                      const char* user_text,
                                      bool enable_thinking,
                                      uint64_t* out_prompt_ids,
                                      size_t output_capacity,
                                      size_t* out_prompt_count);

/* Decode generation token IDs to UTF-8 via the verified byte-level tokenizer.
 * skip_special suppresses token markers, not reasoning content.
 * This is not a reasoning filter or safety sanitizer.
 */
bool rudy_lfm3_chat_decode_ids(const RudyNativeTokenizer* tokenizer,
                              const uint64_t* generated_ids,
                              size_t id_count,
                              bool skip_special,
                              char* output_utf8,
                              size_t output_capacity,
                              size_t* out_utf8_bytes);

/* Complete bounded text bridge. Requires a fresh, pre-initialized session
 * matching the GGUF tokenizer. On failure, session reset is attempted and
 * output text, token IDs, scores and length remain untouched. */
bool rudy_lfm3_chat_generate(const RudyNativeTokenizer* tokenizer,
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
                             size_t* out_utf8_bytes);


/* Typed, bounded LFM3 tool harness representation. Function and parameter
 * names are strict identifiers. JSON schema strings are trusted, prevalidated
 * application metadata (never accept untrusted user text as a schema).
 * Tool arguments here are UTF-8 STRING values only; for JSON/list arguments
 * the application must use a dedicated typed schema renderer later.
 * No native API in this module executes tools. */
typedef enum RudyLFM3ChatRole {
    RUDY_LFM3_CHAT_USER = 1,
    RUDY_LFM3_CHAT_ASSISTANT = 2,
    RUDY_LFM3_CHAT_TOOL = 3
} RudyLFM3ChatRole;

typedef struct RudyLFM3ChatArgument {
    const char* name;
    const char* value;
} RudyLFM3ChatArgument;

typedef struct RudyLFM3ChatTool {
    const char* name;
    const char* schema_json; /* Validated single function-schema JSON object */
    bool defer_loading;
} RudyLFM3ChatTool;

/* JSON-typed multi-function calls. STRING sends the bytes verbatim; JSON
 * requires one strict RFC 8259 non-string literal, pre-rendered with official
 * Jinja tojson whitespace/key ordering by the trusted harness. This layer
 * validates JSON syntax and never interprets strings as commands.
 */
#define RUDY_LFM3_CHAT_MAX_CALLS_PER_TURN 8u
typedef enum RudyLFM3ChatArgKind {
    RUDY_LFM3_CHAT_ARG_STRING = 0,
    RUDY_LFM3_CHAT_ARG_JSON = 1
} RudyLFM3ChatArgKind;
typedef struct RudyLFM3ChatTypedArgument {
    const char* name;
    const char* value;
    RudyLFM3ChatArgKind kind;
} RudyLFM3ChatTypedArgument;
typedef struct RudyLFM3ChatFunctionCall {
    const char* name;
    const RudyLFM3ChatTypedArgument* arguments;
    size_t argument_count;
} RudyLFM3ChatFunctionCall;

/* Validate a single non-string JSON value without allocation. Requires
 * valid UTF-8, no trailing bytes, depth <=16, bounded length and no injected
 * LFM3 special tokens. Returns false for quoted JSON strings (STRING kind).
 */
bool rudy_lfm3_chat_validate_json_argument(const char* value);

/* Structured text-only tool result pieces. References are resolved from
 * the trusted schema allowlist; model output is never treated as a tool.
 * A single tool turn may carry up to 16 multipart items.
 */
#define RUDY_LFM3_CHAT_MAX_TOOL_PARTS 16u
typedef enum RudyLFM3ChatPartKind {
    RUDY_LFM3_CHAT_PART_TEXT = 1,
    RUDY_LFM3_CHAT_PART_REFERENCE = 2,
    RUDY_LFM3_CHAT_PART_JSON = 3
} RudyLFM3ChatPartKind;
typedef struct RudyLFM3ChatPart {
    RudyLFM3ChatPartKind kind;
    const char* value;
} RudyLFM3ChatPart;

typedef struct RudyLFM3ChatTurn {
    RudyLFM3ChatRole role;
    const char* content; /* UTF-8, may be empty; content is never special-token parsed */
    const char* reasoning; /* assistant only: retain if preserve_thinking/after last user */
    const char* tool_call_name; /* assistant only; if non-NULL, render XML call */
    const RudyLFM3ChatArgument* tool_args;
    size_t tool_arg_count;
    const char* tool_reference_name; /* tool only; include deferred schema in tool result */
    /* Optional extended API; NULL/0 keeps old single-call fields intact.
     * Do not provide legacy tool_call_name/tool_args when this is nonempty. */
    const RudyLFM3ChatFunctionCall* tool_calls;
    size_t tool_call_count;
    /* Only TOOL turns: consecutive matching nonempty tool_call_id values
     * merge into one tool message, matching LiquidAI Jinja. */
    const char* tool_call_id;
    /* Optional multipart TOOL content; mutually exclusive with nonempty
     * content and legacy tool_reference_name. */
    const RudyLFM3ChatPart* tool_parts;
    size_t tool_part_count;
} RudyLFM3ChatTurn;

/* Render typed history + optional trusted tool definitions exactly according
 * to the supported text-only LiquidAI Jinja roles. Does not accept arbitrary
 * raw structural tokens from user/tool result fields. Transactional output.
 * Context is bounded by caller capacity and separate per-session KV budget.
 * Supports multiple text-tool calls per assistant turn and bounded typed
 * JSON non-string arguments, text/JSON/reference multipart tool responses
 * and consecutive tool_call_id merging. Image/video content, automatic
 * call-ID correlation/authorization and tool execution remain unsupported.
 */
bool rudy_lfm3_chat_encode_messages(const RudyNativeTokenizer* tokenizer,
                                    const char* system_text,
                                    const RudyLFM3ChatTurn* messages,
                                    size_t message_count,
                                    const RudyLFM3ChatTool* tools,
                                    size_t tool_count,
                                    bool enable_thinking,
                                    bool preserve_thinking,
                                    uint64_t* out_prompt_ids,
                                    size_t output_capacity,
                                    size_t* out_prompt_count);

/* The typed generation API intentionally retains model-generated structural
 * tags such as <tool_call>, <function=>, <parameter=>, <think> and EOS in
 * returned text (skip_special=false). These tags are data for a separate
 * trusted harness, NOT automatically executable or display-sanitized content.
 * Use rudy_lfm3_chat_parse_tool_calls and then schema/policy validation.
 */
/* Generate from typed conversation history. Requires an initialized fresh
 * session that has enough KV admission for prompt_count + output tokens.
 * Does not execute returned tool calls. Outputs publish atomically on success.
 */
bool rudy_lfm3_chat_generate_messages(const RudyNativeTokenizer* tokenizer,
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
                                      size_t* out_utf8_bytes);


/* Parse model-generated XML calls for an external, explicitly authorized tool
 * harness. This function NEVER executes functions, validates only syntax and
 * identifier grammar, and does NOT grant permission to invoke a tool. The
 * harness must validate names, argument types, allowlists and policy before use.
 */
#define RUDY_LFM3_CHAT_MAX_PARSED_CALLS 8u
#define RUDY_LFM3_CHAT_PARSED_VALUE_BYTES 2048u
typedef struct RudyLFM3ParsedArgument {
    char name[128];
    char value[RUDY_LFM3_CHAT_PARSED_VALUE_BYTES];
} RudyLFM3ParsedArgument;
typedef struct RudyLFM3ParsedToolCall {
    char function_name[128];
    size_t argument_count;
    RudyLFM3ParsedArgument arguments[RUDY_LFM3_CHAT_MAX_TOOL_ARGS];
} RudyLFM3ParsedToolCall;

/* Returns true with count=0 if text contains no XML call; malformed/truncated
 * or oversized calls fail without publishing any output or count. */
bool rudy_lfm3_chat_parse_tool_calls(const char* generated_text,
                                    RudyLFM3ParsedToolCall* output_calls,
                                    size_t output_capacity,
                                    size_t* out_call_count);

#ifdef __cplusplus
}
#endif
#endif
