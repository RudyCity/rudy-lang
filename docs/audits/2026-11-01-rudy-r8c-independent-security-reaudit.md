# Rudy Lang R8-C — Independent Native Tokenizer Security & Parity Reaudit

Date: 2026-11-01 Asia/Jakarta. Project: G:\project\rudy-lang, branch master; audited commit `72d9ff9`. Scope: GGUF tokenizer loader, LFM2 pre-tokenizer, special tokens, native chat formatting, decoder. Source reviewed directly using @s009; no worktree or unrelated changes.

## Evidence and boundaries
- Targeted `testNativeLFM3TokenizerSuite` was independently executed (exit 0) with actual Cika model; 7 subtests PASS and 18 embedded exact ID vectors PASS. Prior agent log confirms BitNet native suite (19 tokenizer oracles; exit 0, ~798 seconds).
- The 18 LFM3 oracle vectors are checked against native code and labels indicate HF origin, but no independent repeat from upstream Python/HF tokenizer has yet been witnessed by this review. Limited sample parity is not universal parity.
- **Decision: functional subset PASS; production-security release NO-GO until P0 issues remedied.** This is not the LFM3 model forward-pass implementation.

## P0-D1: Out-of-bounds reads / arithmetic overflow in generic GGUF tokenizer loader
In `src/ai/native/tokenizer.c:628-645` code casts `data+offset` directly to `uint32_t*`/`uint64_t*` and unconditionally dereferences; C11 alignment and buffer bounds cannot be assumed for untrusted GGUF data. Checks like `offset + klen + 4 > file_size`, `offset + count * each > file_size` (around :644, :798-815) can wrap on UINT64 values and bypass validation. Some loops use `break` on truncated input, but loader continues with partially parsed vocab/merges arrays. Replace all pointer casts with checked bounded reader operations via memcpy and `len <= size-offset` after verifying offset <= size. Check every nested scalar/string/array element; propagate failure to one cleanup path and return false.

## P0-D2: Missing allocation- and array-completeness gates
`src/ai/native/tokenizer.c:665-720` allocates token arrays and hash table but does not reject failed calloc before indexing. On truncated string or failed malloc, inner loop breaks then sets `found_tokens=true`. Merges parser :727-756 has same partial-array acceptance. Require exact declared counts consumed, all expected allocations and lengths checked, and resource release on all failure paths, with no `is_loaded=true` if any partial parse. Reject invalid hash-table capacity multiplication or probe overflow.

## P0-D3: Token-type array length mismatch
`src/ai/native/tokenizer.c:798-806` allocates token_types for `count` but `is_special_token` and special-table loop index to `vocab_size` without storing/checking count. A GGUF that supplies a shorter token-type array causes OOB read at :573/:888. Enforce `count==vocab_size` (including if parsed before vocabulary metadata: reconcile later), bounded multiplication, mandatory reject if array incomplete/alloc fails.

## P1-D4: Unsupported metadata may be silently treated as GPT2/LLAMA3
`RudyNativeTokenizerModel` GPT2=0 and `pre_profile` LLAMA3=0, while `out_tok` is zero-initialized. Missing `tokenizer.ggml.model` or `tokenizer.ggml.pre` can be accepted through default enum values. Enforce explicit recognized model and pre metadata when certifying LFM3; ensure generic BitNet compatibility and fail closed on unknown pre-profile instead of silent fallback, with negative fixtures.

## P1-D5: Size arithmetic in decode and chat template
`rudy_native_tokenizer_decode` allocates `count * 8 + 64` with unchecked overflow and expands `(cap+slen)*2` unchecked; potential buffer overrun. `rudy_lfm3_apply_chat_template` uses `pos+_sl+1 > out_cap` unchecked. Use checked subtractive bounds and bounded grow helper, return NULL/false on overflow.

## P1-D6: Special token and BPE normalization behavior
`split_lfm2` aliases `split_llama3` exactly (tokenizer.c:355-359); 18 sample cases pass but wider Unicode/Unicode-version parity not established. `special_tokens` silently truncates once `RUDY_NATIVE_TOKENIZER_MAX_SPECIAL` is exceeded; fail closed if required tokens cannot be represented. `bpe_encode_chunk` uses fixed `BpeSymbol.str[128]` and stops merging when a combined symbol exceeds 127 bytes; test long inputs and document or implement safe behavior. Avoid regressing 19 BitNet oracle vectors.

## Required acceptance
1. Create small adversarial GGUF fixtures in bounded temporary files for: undersized scalar/header, UINT64_MAX string length, overflow count*type_size, short token_type vs vocab, truncated vocab/merge arrays, corrupt metadata type/unknown profile; require no crash, no silent PASS, no heap leak.
2. Rebuild MSVC Release with enabled `assert` and execute targeted 7-subtest LFM3 suite on the real 1.1GB GGUF (require fixture gate), and existing BitNet 19-token reference tests; full BitNet suite may take >12 minutes and need not be repeated on every intermediate attempt, but run once before phase closure.
3. Independent reference corpus (HF official tokenizer or other trusted oracle), at least existing 18 verified tokens plus adversarial Unicode and long text. Record exact environment/provenance.
4. Verify no new worktree/branch/reset/stash/push and preserve concurrent CPython changes.
5. Produce `docs/audits/2026-11-01-rudy-r8c-security-remediation-verification.md`, scoped commit on master if all relevant tests green. Do not start R8-D until the fatal loader issues are closed.
