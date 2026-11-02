# Rudy Lang — LFM3 R8-E9 Multi-Turn, Tool Calling, Long-Context Admission & Extended Generation

Date: 2026-11-02 (Asia/Jakarta)
Workspace: `G:\project\rudy-lang` — branch `master`
Result: **Text-only native API implementation and scoped test PASS. Full 256K serving, general typed-tool semantics, model-backed tool-use quality, official BF16 parity, and Instabox certification remain NO-GO.**

## Authoritative upstream contract

Source: official LiquidAI LFM3-1.7B `chat_template.jinja` + `tokenizer.json` at pinned locally cached revision `ac2586a34f1a1c03329dbdcdefabd8b6478ddaa7`; official model card `https://huggingface.co/LiquidAI/LFM3-1.7B`. These are the actual current model template and tokenizer, not a hand-written imitation. See raw audit `docs/audits/2026-11-02-rudy-lfm3-extended-upstream-jinja-fixtures.json` for SHA256 and complete reference rendered messages/token IDs; fixtures generated with Hugging Face `tokenizers.Tokenizer` and upstream Jinja2 compiled with `transformers`.

The upstream text model advertises 256K tokens context (input + output), 24 layers, tool call/result markup, function schemas, deferred tool lookup, multi-turn roles and optional thinking. **Architectural context length is not synonymous with 8 GiB machine viability**.

## Native API changes

### Extended generation

- `RUDY_LFM3_GREEDY_GENERATION_MAX_TOKENS` increased from 32 to **1024**. Existing bounds still require `prompt + output <= session.global_capacity`; output is published atomically on success, session reset on runtime failure. No silent infinite generation.
- Both original plain-chat bridge and typed message generation now use this bounded max. Native GGUF/CPU **40 generated token** real chat smoke passed with the existing prompt `Hi` and its original first token/logit, plus 40-token synthetic decode test.
- Do **not** interpret 1024 as a service SLA or tested p95; 1024-token full generation was not run.

### Typed chat history and controlled tool formatting

- `RudyLFM3ChatTurn` (separate from the existing legacy `RudyLFM3ChatMessage` in `lfm3.h`) supports user, assistant, tool roles; optional assistant reasoning; one typed tool call per assistant turn with string arguments; optional tool reference from a tool-result turn.
- `RudyLFM3ChatTool` is a trusted, prevalidated function-schema JSON object with a controlled name and `defer_loading` flag.
- `rudy_lfm3_chat_encode_messages` builds exact upstream-compatible multi-turn text-only structure: BOS, typed roles, system `<tools>` definitions, call `<tool_call>/<function=...>/<parameter=...>`, result `<tool_response>`, deferred `<additional_tools>` and thinking preserve/strip policy. All structural token IDs are inserted by code only; user/tool content is not parsed as structural special tokens.
- `rudy_lfm3_chat_generate_messages` runs the typed prompt against a fresh real GGUF/session, with bounded caller output. To support downstream parsers, it intentionally decodes with `skip_special=false` (returns structural markup including tool tags; may also contain reasoning or EOS and is NOT a sanitized display string). **No tools are executed by this module.**
- `rudy_lfm3_chat_parse_tool_calls` parses a bounded list of strict generated XML calls into owned function names/string argument values; does not execute calls. A separate harness must enforce tenant permission, tool-name allowlist, schema and value types, PII policy, confirmation and side-effect authorization.
- Existing plain one-user `rudy_lfm3_chat_encode_user_prompt` remains compatible and matches prior official oracle cases.

### Bounded capacity / memory truth

- `RUDY_LFM3_CHAT_MAX_PROMPT_TOKENS`: 512 -> **8192** prompt-token capacity in the typed/legacy chat builder (text-only).
- Other explicit builder limits: **64 turns**, **32 tool definitions**, **16 string args per call**, **4096 UTF-8 bytes per message**, **32768 total message/schema bytes**, and 16384 output text bytes.
- `rudy_lfm3_forward_required_cache_bytes` computes admission estimate of 13 ShortConv states and 11 F32 KV/position buffers without allocation, checking all overflow and capacity bounds. `session_init` uses the same estimator to compare against `max_cache_bytes` BEFORE allocating.
- Actual observed estimated native cache requirements: **64 tokens = 7,574,588 B; 32K = 812,877,884 B; 256K = 6,461,032,508 B (6.017 GiB)**, without model GGUF mmap, process heap, tokenization and additional resident pages. A 256K context request with only 8 MiB cache budget must reject without allocating.
- The **native forward architecture already accepts** `global_capacity=262144` with a sufficiently large budget; no real 256K prompt, decode, cgroup peak, p95 or paged/F16 KV has been certified. Chat text builder remains intentionally bounded to 8192 tokens; **do not claim 256K end-to-end text chat implemented**.

## Independent tests / output parity

- Original official tokenizer/template vectors: **3 HF plus 6 upstream Jinja cases** PASS.
- New official Jinja and tokenizer fixtures: **five exact token-ID cases** PASS: multi-turn; structured tool call + result with schema; deferred tool reference/search; reasoning preserved; reasoning stripped.
- Token and structure security tests PASS: caller output untouched on encode failure, markup injection rejection in tool arguments/result, nonexistent tool reference and function grammar errors.
- Tool parser tests PASS: two sequential generated calls, parsed string args, no-tool text, bad function name, truncated parameter closing, injection text, insufficient output capacity and transactional failure.
- Native `skip_special=true` correctly strips tool-specific tokens; typed native generation was deliberately changed to preserve raw tool markup with `skip_special=false`. This fixes an otherwise critical integration blocker.
- Real GGUF text generation `LFM3_CHAT_E2E_REQUIRED=1 LFM3_CHAT_E2E_TOKENS=40` PASS: 40 tokens, initial ID 35808, no failure, decoded UTF-8 output returned, unchanged original prompt.
- Real typed chat `LFM3_CHAT_MULTI_E2E_REQUIRED=1` PASS: first sampled token identical to original `Hello`, ID 35808, 12 prompt + 1 generated.
- Native forward independent 1/2/3-token GGUF/NumPy cases and new 256K cache estimator PASS. Entire 232 registered suites, official model BF16 full-sequence parity and real 4-vCPU Instabox were not run as part of this milestone.
- Windows MSVC Release build PASS; Ubuntu/WSL GCC syntax check of modified chat/generation/forward sources PASS.

## Known gaps / next production gates

1. **True 256K text serving**: requires a redesigned paged/compressed or lower-precision global KV, hard cgroup-aware budget, page residency/prefetch and attention kernels preserving independent numerical tolerances. No huge one-shot cache allocations on 8-GiB hosts.
2. **Extended structured content**: current typed history supports one XML function call per assistant turn and string arguments only. Support multiple tool calls in the same turn, typed JSON/list/bool/number values, multi-part tool messages, tool_call_id merging, tool search result metadata and multimodal content via separate contracts before claiming complete upstream template support.
3. **Tool safety integration**: parser produces **data** only. Production harness must validate trusted schemas, provider tool permissions/tenant identity, restrict side-effects, rate-limit, log auditing and apply PII masking.
4. **Performance**: large prompt tokenization and output decoding need streaming APIs, causal batched/multi-token prefill, fair CPU worker quotas, and 10/30 repeat runs for p50/p95. Do not compare workstation WSL/MSVC timings against LiquidAI GPU benchmarks.
5. **Full certification**: official LiquidAI BF16 checkpoint parity for 8/32/long sequence, full 232-suite smoke and sanitizers, real 4-vCPU/8-GiB Instabox test.

All changes in the original workspace; no new worktree, no blanket stage/reset, no commit/push without request.
