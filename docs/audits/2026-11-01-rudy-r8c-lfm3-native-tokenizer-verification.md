# Rudy Lang R8-C — Native LFM3-1.7B Tokenizer Verification

Date: 2026-11-01 (Asia/Jakarta)
Workspace: G:\project\rudy-lang, branch master, in place. Target: native C11 LFM3 tokenizer with GGUF, no llama.dll / llama.cpp production dependency.
Status: **Scoped functional pass; wider production security certification pending.**

## Model evidence
Canonical read-only GGUF: G:\project\cika\build\lfm3_rudy\LFM3-1.7B-Q4_K_M.gguf; size 1,099,627,808 bytes; SHA-256 previously verified 3793E1E6E2266919D6E015287221B41100175A98EDDABA92E111AED3B05C93C4.
Tokenizer GGUF: gpt2 ByteLevel BPE; pre-tokenizer `lfm2`; vocab 128000, merges 293320, BOS 124894, EOS 124900, PAD 124893, add_bos=false, add_eos=false; special token table (140).

## Scope of implementation
- Added LFM2 pre-profile metadata handling, token-type and special-token lookup, tokenizer chat template metadata and ignore-merges handling in include/rudy/ai/native/tokenizer.h and src/ai/native/tokenizer.c.
- Added `rudy_lfm3_tokenizer_load`, `rudy_lfm3_tokenizer_load_descriptor`, `rudy_lfm3_apply_chat_template`, and `rudy_lfm3_format_generation_prompt` in LFM3 native header/source.
- Added tests/test_suite_native_lfm3_tokenizer.c and registered testNativeLFM3TokenizerSuite via CMakeLists.txt, tests/test_runner.c, tests/test_suites.h.
- Preserved existing BitNet tokenizer implementation path and existing Python compiler work; no worktree and no push.

## Verified test evidence
1. **Native LFM3 tokenizer**: independent connector execution `./build/Release/rudy_test.exe testNativeLFM3TokenizerSuite` command cmd_1793520565019_1nyxe, exit code 0, 1/1 suite, seven subtests PASS. Real on-disk GGUF loaded. 18/18 embedded exact token-ID reference cases pass (English, Indonesian, contractions, numbers, whitespace, Unicode, emoji, special markers and ChatML); 18/18 exact roundtrip decode; streaming detokenizer, chat template, malformed argument/UTF8 tests and five lifecycle load/free iterations PASS.
2. **Existing BitNet / Llama-3 cross-regression**: preceding AGY job clj_1793516813101_5013c6f7 ran `./build/Release/rudy_test.exe --filter=testNativeInferenceSuite`, exit code 0, total 798.24 seconds; the log records 19/19 BitNet token-ID/detokenizer reference oracles and native 30-layer forward / R5 transaction tests all PASS. This test completed before its enclosing AGY job timed out.
3. **Native LFM3 GGUF descriptor**: preceding job ran `testNativeLFM3Suite`, exit code 0, 6/6 subtests PASS. Tokenizer and descriptor tests registered in binary with 226 suites.
4. **Source whitespace validation**: `git diff --check` exit code 0, with line-ending conversion warnings for existing Windows file encodings.

## Evidence qualifications
- Enclosing AGY job clj_1793516813101_5013c6f7 timed out after test execution, leaving source, test and build edits uncommitted. It did not create a verification artifact, so this report records the evidence recovered and independently checked. A timeout is NOT completion proof.
- 18 exact token-ID vectors are embedded in the added test file and annotated as derived from LiquidAI/LFM3-1.7B Hugging Face tokenizer.json. This review independently reran the IDs against the real GGUF but did **not** rerun a fresh separate Python/HF tokenizer reference oracle. Full token-space parity across all possible inputs is NOT proven.
- Native `split_lfm2` shares the existing Llama-3 splitter: this matches these cases but does not prove regex parity on all exotic Unicode or Unicode-version boundaries.
- Tokenizer generic GGUF reader currently has raw integer-pointer reads and metadata offset arithmetic on file bytes, originally present before R8-C. A separate fuzz/sanitizer audit on adversarial GGUF inputs and integer overflow/alloc failures is required before a production-security declaration. Scope passed functional smoke/parity, **not** all-data fail-closed certification.
- The 226-suite entire regression binary was NOT run end-to-end as one invocation after changes. Targeted R8-C, R8-B, and long BitNet suite were run successfully. No native LFM3 forward-pass inference/generation exists yet; R8-D remains pending.

## Recommended next gates
Independent source/security reaudit for GGUF parser bounds and memory ownership, independent reproducible Hugging Face tokenizer oracle generation (including adversarial Unicode), then R8-D ShortConv + hybrid attention + RoPE/GQA + quantized matvec first-party operators and real-model logits parity. Keep a strict distinction between tokenizer parity and model inference.

## Source and worktree policy
Only stage and commit the eight R8-C files: CMakeLists.txt; include/rudy/ai/native/lfm3.h; include/rudy/ai/native/tokenizer.h; src/ai/native/lfm3.c; src/ai/native/tokenizer.c; tests/test_runner.c; tests/test_suites.h; tests/test_suite_native_lfm3_tokenizer.c; plus this report. Preserve unrelated `src/stdlib/builtin_stdlib_io.c` and other users' dirty/untracked plans and audit artifacts. No worktree, no reset/clean/stash, no push.