# Rudy Lang — R8-E11 Official LFM3 Tool-Result Merge and Multipart Verification

Date: 2026-11-02 (Asia/Jakarta)
Workspace: `G:\project\rudy-lang` (branch `master`, no worktree)

**Verdict:** Native typed tool-result merge and text/JSON/reference multipart prompt formatting **PASS** against pinned official LiquidAI Jinja + tokenizer references. Not production release certification.

## Source and contract

Read the actual cached `LiquidAI/LFM3-1.7B` `chat_template.jinja` revision `ac2586a34f1a1c03329dbdcdefabd8b6478ddaa7`. Its tool-turn loop merges consecutive adjacent tool messages when both have the same nonempty `tool_call_id` and no separate `additional_tools` override. Multipart response content supports text items, structured tool references grouped in `<additional_tools>`, and other JSON-serializable values. Assistant `tool_calls` already supported multiple calls from R8-E10.

## Implemented

- `include/rudy/ai/native/lfm3_chat.h`: append optional `tool_call_id`, `tool_parts`, `tool_part_count` to `RudyLFM3ChatTurn`. New bounded `RudyLFM3ChatPart` types: TEXT, REFERENCE, JSON. Existing fields and legacy API unchanged.
- `src/ai/native/lfm3_chat.c`: flatten adjacent same-ID tool results into one role frame; render multipart text/reference/JSON as the pinned Jinja template; group adjacent tool references, resolve only trusted tool declarations; check IDs, counts, malformed structure, conflicting plain/multipart fields and reserved markup; all output remains transactional. This component **never executes tools**.
- `tools/ai/lfm3_extended_upstream_jinja_oracle.py`: add three independent rendered/tokenized cases from genuine cached LiquidAI Jinja2 and Hugging Face tokenizer.
- `tests/test_suite_native_lfm3_chat.c`: precise token parity, unknown reference, invalid ID, injected structural markup, conflicting content/parts and overflow tests.
- `tools/ai/lfm3_posix_chat_extended_smoke.c`: cross-platform genuine GGUF tokenizer parity fixture, sanitizer-enabled.

## Verification

| Case | Official reference IDs | Native result |
|---|---:|---|
| Same `tool_call_id`, two tool text results | 112 | Exact parity |
| Multipart tool: text, two references, text | 194 | Exact parity |
| Same-ID merged multipart+text tool results | 132 | Exact parity |

Windows MSVC Release `rudy_test` rebuild and `testNativeLFM3ChatSuite` passed; the pre-existing seven prompt fixture cases remain green. Ubuntu/WSL GCC, `-fsanitize=address,undefined`, loaded native GGUF tokenizer and matched the official vectors; exit 0 with no sanitizer findings on this scope. `git diff --check` passed for scoped files.

**Limitations:** Only text, pre-rendered JSON, and trusted references in multipart content. Image/video markers, automatic tool execution, full `tool_call_id` authorization/correlation, dynamic schema authorization, specialized `additional_tools` object variants, 256K real serving and full 232-suite regression remain pending.

## KV-memory audit and blocker

Read `src/ai/native/lfm3_attention.c`: F32 K/V allocated for the configured global capacity, and both reset and free currently scrub the entire allocation. This can fault in untouched pages on oversized virtual caches. A targeted active-slot scrub change was prepared but **the connector blocked writing the file**; consequently **KV reset/free optimization is NOT implemented in this milestone**. No result should claim reduced KV RSS or paged/F16 KV support. Next step requires an approved write path and a verified lifecycle/rollback/sanitizer test, followed by real 4-vCPU/8-GiB host measurements.

The project's in-place concurrent CPython compatibility changes were left untouched. No blanket staging, no commit or push.
