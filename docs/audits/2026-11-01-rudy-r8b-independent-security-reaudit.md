# Rudy Lang R8-B — Independent Security Reaudit

Date: 2026-11-01 Asia/Jakarta; project <REPO>; audited implementation e640aef on master.
Independent source inspection through @s009 (not implementing Agy). Verdict: BASIC FUNCTIONAL PASS; SECURITY/PRODUCTION NO-GO.

Independent test evidence: ./build/Release/rudy_test.exe testNativeLFM3Suite exit 0 (cmd_1793496258336_26tgh), 1/1 suite, 4/4 subtests pass; real 1.1 GB GGUF parsed and 287 tensors bound. This is not native LFM3 execution or production certification.

P0-B1 non-finite numeric metadata: src/ai/native/lfm3.c lines 307-332 parses floats without finite checks. lines 649-651 tests fabsf(actual - expected) > tolerance; NaN comparisons are false, so corrupted NaN may PASS. Require isfinite and explicit positive finite bounds, negative fixture tests.
P1-B2 GGUF array element types: lines 239-255 and 279-297 read elem_type but never enforce it; head_count_kv reads UINT32 regardless of declared type and sliding pattern reads 1 byte regardless of declared type. Check exact GGUF array types and reject mismatches; test poisoned metadata.
P1-B3 reload leak: lines 426-429 unconditionally zero descriptor on load even if prior mmap and registry allocation are active. Repeat load on live descriptor leaks resources. Enforce checked lifecycle; add reinit/reload/free tests, preserve caller-owned memory invariants.
P1-B4 skipped schema fields: parser derives rope_dim from attention.key_length but does not verify explicit lfm3.rope.dimension_count or lfm3.attention.value_length. Validate both exact keys separately; reject absence, mismatch, invalid scalar types, casting overflow.
P2-B5 real-model test skips absent Windows-only hardcoded path at tests/test_suite_native_lfm3.c:17,136-139 yet returns green. Make fixture configurable and mandatory for R8 certification (e.g. LFM3_REAL_GGUF_REQUIRED=1); portable unit tests may still skip.
P2-B6 bind_tensor src/ai/native/lfm3.c:420 shifts 1U by descriptor quant type without checking quant_type < 32. Add guard. Metadata reopened by path after mmap allows filesystem swap/TOCTOU; harden or document security limit.

Required next step: remediate P0/P1 before R8-C; scoped build + targeted tests + full registered suite where feasible, follow-up independent review. No worktree, no unrelated edits, no push.