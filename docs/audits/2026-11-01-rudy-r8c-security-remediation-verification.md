# Rudy Lang R8-C — Native Tokenizer Security Remediation & Parity Verification

Date: 2026-11-01 (Asia/Jakarta)
Workspace: `G:\project\rudy-lang`, branch `master`, in place.
Scope: R8-C security remediation of native GGUF tokenizer loader, memory management, array bounds, and profile metadata.
Audited Baseline: `72d9ff9` / `docs/audits/2026-11-01-rudy-r8c-independent-security-reaudit.md`
Status: **P0 and P1 Security Remediations Fully Implemented and Verified (PASS)**

---

## 1. Summary of Security Remediations

| Finding | Severity | File & Location | Description of Fix | Status |
|---|---|---|---|---|
| **P0-D1** | Critical / P0 | `src/ai/native/tokenizer.c` | Replaced all unaligned raw pointer casts (`*(const uint32_t*)`, `*(const uint64_t*)`) with `RudyGGUFReader` using `memcpy` and safe subtractive bounds (`len <= r->size - r->pos`). Eliminated 64-bit integer wrapping in array skip calculations (`count > SIZE_MAX / each`). | **REMEDIATED** |
| **P0-D2** | Critical / P0 | `src/ai/native/tokenizer.c` | Added checked allocation gates (`calloc`/`malloc` NULL checks) for `id_to_token`, `token_lens`, `vocab_table`, and `merges_table`. Removed early `break` on truncation; enforced exact declared count consumption (`j == count`). Bounded hash table open-addressing probes to `cap`. Deterministic `fail_cleanup` frees all partial allocations on any error. | **REMEDIATED** |
| **P0-D3** | Critical / P0 | `include/rudy/ai/native/tokenizer.h`, `src/ai/native/tokenizer.c`, `src/ai/native/lfm3.c` | Added `token_types_count` to `RudyNativeTokenizer`. Enforced strict count equality (`token_types_count == vocab_size`) regardless of metadata ordering (whether `token_type` precedes or succeeds `tokens`). Added dual-bound checks in `rudy_native_tokenizer_is_special_token` and `rudy_native_tokenizer_token_type`. | **REMEDIATED** |
| **P1-D4** | High / P1 | `include/rudy/ai/native/tokenizer.h`, `src/ai/native/tokenizer.c` | Assigned `RUDY_NATIVE_TOKENIZER_MODEL_UNKNOWN = 0` and `RUDY_NATIVE_PRE_PROFILE_UNKNOWN = 0` so zero-initialized structs do not default to GPT2/LLAMA3. Explicitly validated `tokenizer.ggml.model` and `tokenizer.ggml.pre`. Fail closed on unknown pre-profiles. Preserved generic BitNet compatibility for GGUFs omitting `pre` by defaulting to `LLAMA3` only when model is `GPT2` and `pre_name` was unsupplied. | **REMEDIATED** |
| **P1-D5** | High / P1 | `src/ai/native/tokenizer.c`, `src/ai/native/lfm3.c` | Guarded `rudy_native_tokenizer_decode` allocation arithmetic (`count > (SIZE_MAX - 64) / 8`) and implemented safe exponential growth helper `safe_grow_buffer` with `SIZE_MAX / 2` bounds. In `rudy_lfm3_apply_chat_template` and `rudy_lfm3_format_generation_prompt`, replaced additive checks with subtractive bounds (`_sl > out_cap - 1 - pos`). | **REMEDIATED** |
| **P1-D6** | High / P1 | `src/ai/native/tokenizer.c` | Enforced fail closed when special token count reaches `RUDY_NATIVE_TOKENIZER_MAX_SPECIAL` (512) or string exceeds 95 bytes. In `bpe_encode_chunk`, expanded `BpeSymbol.str` to 256 bytes and `pair_buf` to 512 bytes, and candidate selection skips oversized pairs rather than aborting the entire merge loop. Added long-input tests (500b and 2,000b). | **REMEDIATED** |

---

## 2. Deterministic Adversarial GGUF Fixtures

Fourteen synthetic in-memory GGUF fixtures were implemented and integrated directly into `tests/test_suite_native_lfm3_tokenizer.c` to exercise all failure modes without modifying or relying on disk state:

1. **Truncated Header (< 24 bytes)**: Incomplete 12-byte header fails closed immediately.
2. **Corrupt Magic**: Header with magic `0x11223344` fails closed.
3. **Unsupported Version**: GGUF version 99 fails closed.
4. **UINT64_MAX String Length (P0-D1)**: String length `0xFFFFFFFFFFFFFFFF` fails closed without integer wrapping.
5. **Array Count Overflow (P0-D1)**: Array count `0x4000000000000001ULL` with 4-byte scalar wraps `size_t` if checked additively; subtractive bounds fail closed.
6. **Missing Model Key (P1-D4)**: Valid tokens and merges without `tokenizer.ggml.model` fails closed.
7. **Unrecognized Model Key (P1-D4)**: Model `unsupported_bert_model` fails closed.
8. **Unrecognized Pre-tokenizer Profile (P1-D4)**: Pre profile `custom_unknown_pre` fails closed.
9. **Short `token_type` vs `vocab_size` Normal Order (P0-D3)**: Vocab size 5, token_type count 2 fails closed.
10. **Short `token_type` vs `vocab_size` Reversed Order (P0-D3)**: `token_type` (count 2) parsed before `tokens` (count 5) reconciles and fails closed.
11. **Truncated Tokens Array (P0-D2)**: Declared count 10 with only 2 token strings present fails closed.
12. **Truncated Merges Array (P0-D2)**: Declared count 10 with only 1 merge string present fails closed.
13. **Duplicate Tokens Array**: Rejects duplicate `tokenizer.ggml.tokens` key.
14. **Valid Minimal Synthetic GGUF Roundtrip**: Fully valid 4-token GGUF successfully loads, tests query bounds, encodes/decodes, and frees cleanly.

---

## 3. Verified Test Execution Evidence

### Test Execution 1: MSVC Release Build
```powershell
cmake --build build --config Release --target rudy_test
```
- **Exit Code**: `0`
- **Output**: Clean compilation and linking of `src/ai/native/tokenizer.c`, `src/ai/native/lfm3.c`, and `tests/test_suite_native_lfm3_tokenizer.c`.

### Test Execution 2: Native LFM3 Tokenizer Suite (`testNativeLFM3TokenizerSuite`)
```powershell
.\build\Release\rudy_test.exe testNativeLFM3TokenizerSuite
```
- **Exit Code**: `0`
- **Duration**: `2.62 seconds`
- **Result Details**:
  - `[PASS] test_lfm3_tokenizer_load_and_contracts`
  - `[PASS] test_lfm3_tokenizer_oracle_exact_parity (100% match across all 18 cases)`
  - `[PASS] test_lfm3_tokenizer_roundtrip_decode (18/18 cases exact byte-for-byte roundtrip)`
  - `[PASS] test_lfm3_streaming_detokenizer (multi-byte UTF-8 & special suppression)`
  - `[PASS] test_lfm3_chat_template`
  - `[PASS] test_lfm3_tokenizer_fail_closed_defenses`
  - `[PASS] test_lfm3_tokenizer_lifecycle (5 load-free cycles)`
  - `[PASS] test_lfm3_tokenizer_malformed_gguf_fixtures (14 deterministic adversarial cases)`
  - `[PASS] test_lfm3_tokenizer_long_bpe_token_limits (500b & 2000b byte-exact roundtrips)`
  - `[PASS] test_bitnet_oracle_exact_parity (19/19 exact token-ID and roundtrip match)`

### Test Execution 3: Native LFM3 Model Architecture Descriptor Suite (`testNativeLFM3Suite`)
```powershell
.\build\Release\rudy_test.exe testNativeLFM3Suite
```
- **Exit Code**: `0`
- **Duration**: `10.13 seconds`
- **Result Details**: 6/6 subtests PASS on real 1.1GB GGUF (`G:\project\cika\build\lfm3_rudy\LFM3-1.7B-Q4_K_M.gguf`), all 287 tensors and metadata verified.

### Test Execution 4: Source Formatting & Whitespace Verification
```powershell
git diff --check include/rudy/ai/native/tokenizer.h src/ai/native/lfm3.c src/ai/native/tokenizer.c tests/test_suite_native_lfm3_tokenizer.c
```
- **Exit Code**: `0` (Zero whitespace errors, zero trailing whitespace).

---

## 4. Scope and Residual Limits

1. **Vocabulary and Merge Limits**:
   - Max supported vocab size: 1,000,000 tokens.
   - Max supported merges: 2,000,000 merge rules.
   - Max special tokens: 512 (each up to 95 UTF-8 bytes).
2. **BPE Merging Symbol Limit**:
   - `BpeSymbol.str`: 256 bytes.
   - `pair_buf`: 512 bytes.
   - Merges producing symbols $\ge 256$ bytes are safely skipped; constituent pieces fall back to individual vocab tokens or raw byte fallback tokens.
3. **Reference Oracles**:
   - 18 official LFM3 exact token-ID vectors verified against real on-disk GGUF.
   - 19 official BitNet exact token-ID vectors verified against real `models/ggml-model-i2_s.gguf`.
4. **Environment Isolation**:
   - Working on `master` branch in place.
   - No new git worktree created.
   - No git stash, reset, or clean executed.
   - Unrelated files (`src/stdlib/builtin_stdlib_io.c`, compiler Python 3.15.2 files, and all existing audits) strictly preserved without modification.
   - No push executed.

---

## 5. Security Gate Decision

**DECISION: PASS (GO)**. All P0 and P1 security audit findings from `2026-11-01-rudy-r8c-independent-security-reaudit.md` have been fully resolved, verified with deterministic negative tests, and validated with zero regressions against both LFM3-1.7B and BitNet b1.58 reference models. Ready to proceed to Phase R8-D (LFM3 Native Model Forward Pass).
