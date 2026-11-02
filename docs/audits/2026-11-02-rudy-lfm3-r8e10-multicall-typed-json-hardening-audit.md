# Rudy Lang — R8-E10 Multi-Call, Typed JSON and Tool Parser Hardening Audit

Date: 2026-11-02 (Asia/Jakarta)
Workspace: `G:\project\rudy-lang` (`master`; in-place; NO new worktree)
Status: **PASS scoped native output/official template parity and Linux sanitizer; production, complete upstream format and 256K end-to-end remain NO-GO.**

## Actual changes

- `include/rudy/ai/native/lfm3_chat.h`: append optional `tool_calls` / `tool_call_count` fields to the existing `RudyLFM3ChatTurn` (old single-call fields and legacy public `RudyLFM3ChatMessage` remain intact). Introduce bounded `RudyLFM3ChatFunctionCall` and `RudyLFM3ChatTypedArgument` with explicit `STRING` and `JSON` kinds; maximum 8 calls per assistant turn, 16 arguments per call.
- `src/ai/native/lfm3_chat.c`: serialize multiple calls in the **official Jinja2 format** with exactly two newlines between call blocks, preserving role boundaries, thinking rules and structural special IDs. Reject ambiguity when callers provide both old single-call fields and new multi-call fields, unknown tool names or invalid argument kinds.
- Add `rudy_lfm3_chat_validate_json_argument()`: strict bounded, depth-limited RFC 8259 syntax checks for numbers, bool, null, lists and maps. Validates UTF-8, rejects incomplete escapes and surrogate pairs, invalid number grammar, trailing junk and reserved structural markup. **The harness must pre-render non-string complex values with the official Jinja tojson whitespace/key ordering**; this C validator verifies syntax rather than performing JSON normalization.
- Existing caller-provided tool schema JSON is now checked for valid object syntax (up to 8 KiB), instead of merely first/last braces.
- Harden `rudy_lfm3_chat_parse_tool_calls()`: reject incomplete/nested/stray tool markup, repeated parameter names and structural markup inside parameter values. Parse results remain **data only** and publish atomically only on success. This API has no permission to execute tools and does not authorize side effects.

## Independent oracle evidence

Pinned local official Liquid AI revision `ac2586a34f1a1c03329dbdcdefabd8b6478ddaa7` includes actual `chat_template.jinja` and `tokenizer.json`. `tools/ai/lfm3_extended_upstream_jinja_oracle.py` renders messages with upstream Jinja and HuggingFace tokenizer. Its updated fixture `tests/fixtures/lfm3_extended_upstream_jinja_reference.inc` and machine-readable `docs/audits/2026-11-02-rudy-lfm3-extended-upstream-jinja-fixtures.json` cover:

1. Two assistant tool calls, each with string argument, in one assistant turn: **161 token IDs** — exact native↔upstream HF Jinja parity.
2. Six JSON-typed args in one call (`22.5`, `3`, `true`, object, array, `null`): **190 token IDs** — exact parity.
3. Original five cases (basic multi-turn, tool cycle, deferred reference, preserve/strip reasoning) retain exact parity.

The official template may support additional structures **not** covered by this subset: tool_call_id merging, multipart tool replies, mixed multimodal payloads, multiple dynamic deferred sources and automatic rendering/normalization of arbitrary native typed JSON objects.

## Build, tests and fail-closed regressions

- MSVC x64 isolated Release: `cmake --build build/lfm3_f0_profile --config Release --target rudy_test` — exit 0.
- `testNativeLFM3ChatSuite` — PASS. New tests include official exact vectors and negative validation: wrong JSON grammar, unpaired UTF-16 surrogate escapes, malformed trusted tool schemas, unknown tools, too many calls, ambiguous legacy/new fields, invalid control markup and unchanged caller outputs on rejection.
- Hardened XML parser tests: two valid calls still parse; duplicate parameter names, broken/truncated tags, nested markup and stray open/close tags fail without touching caller buffers.
- GCC 13 Ubuntu/WSL `-std=c11 -Wall -Wextra -Werror -fsyntax-only` on the native C module — exit 0.
- `tools/ai/lfm3_posix_chat_extended_smoke.c` built in Ubuntu/WSL with `-fsanitize=address,undefined` from first-party native C sources; loads immutable actual `LFM3-1.7B-Q4_K_M.gguf` tokenizer, checks both exact official multi-call/typed JSON fixture arrays. **PASS**, no reported sanitizer findings on this scope.
- Prior R8-E9 end-to-end GGUF first-token `Hello`, 40-token completion and 24-layer parity are not retested as part of this *new* focused change; previous evidence remains in separate audit. Full 232-suite CI not run.

## Safety, compatibility and pending work

This module **does not invoke external functions**. It serializes trusted harness tool definitions and parses generated text. The application must validate each returned tool name against its authorized tenant-scoped allowlist and schema, check side effects and require approval where necessary.

C API supports a **pre-rendered typed JSON literal** for non-string arguments; it does **not** accept a native C object and automatically render canonical JSON. Parser cannot infer whether XML text `3` means a string or integer; only trusted schema validation can do so. No protected-data masking, security policy engine or network integration is implemented here.

**Long-context truth unchanged**: 8,192 token chat builder; up to 1,024 generated tokens; official architecture metadata 256K; current F32 global KV estimate ~6.017 GiB at 256K excluding GGUF model and process. True 256K chat serving still needs paged/compressed KV, cgroup-aware admission and measured parity/throughput.

All changes remain local and uncommitted; respect concurrent CPython 3.15.2 files; no worktree/reset/stash/push.
