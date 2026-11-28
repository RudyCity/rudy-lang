# Rudy Lang R4.2 — Second-Pass Independent Native Safety Audit

**Date:** 2026-10-31 (Asia/Jakarta)  
**Repository:** `<REPO>`  
**Audited HEAD:** `8df6ed4` (`master`)  
**Scope:** Native BitNet b1.58 model and KV-cache lifecycle, memory ownership, concurrent inference, regression evidence, release gates  
**Decision:** **SECURITY NO-GO** despite Windows Release regression PASS.  
**Method:** Independent read-only code trace of implementation, test source, CMake/MSVC compile configuration, and previous R4.2 verification and audit reports. The second-pass reviewer **did not** run a new sanitizer suite, create a race reproducer, or modify application source.

## 1. Verified state and positive evidence

- `git log` confirms `8df6ed4` on `master`. No new implementation commit since first R4.2 audit. Existing unrelated modified `src/stdlib/builtin_stdlib_io.c`, six earlier untracked docs, and pre-existing detached worktree `.kilo/worktrees/spangle-hoverfly` are preserved.
- Implementer report `docs/audits/2026-10-31-rudy-native-r42-lifecycle-concurrency-safety-verification.md` records MSVC Release build exit 0, native 1/1 PASS (157.80s), full 224/224 PASS (189.00s), and `git diff --check` PASS. These are **previously recorded test results**, not new tests in this second pass.
- **Release assertions verified active:** `CMakeLists.txt:468-476` strips `/DNDEBUG` and `-DNDEBUG` from Release / RelWithDebInfo flags; `build/rudy_test.vcxproj` Release preprocessor definitions do not include `NDEBUG`. Thus test `assert()` expressions are not silently erased from the checked Windows Release target. `CMakeCache.txt` showing cached `/DNDEBUG` is not sufficient to override inspection of generated project definitions.
- Checked APIs `kv_cache_destroy_checked`, `kv_cache_zero_checked`, `model_free_checked` correctly refuse certain calls while the registry has active borrower/operation records, and distinguish heap-created from stack-owned objects. Tests exercise foreign-owner attempted destroy/zero, poison structs, a model borrow and quota counters.

## 2. P0 release blockers

### P0-S1: KV teardown race / missing durable CLOSING tombstone

**Source:** `src/ai/native/bitnet.c:383-417`, `:592-631`, `:698-743`.

`rudy_bitnet_kv_cache_zero_checked`, `_free_checked` and `_destroy_checked` set `CLOSING` but immediately **remove their registry entry** and unlock **before** freeing K/V memory and writing the caller struct. Another thread can attempt init on the same address while prior teardown remains in flight. Because registry no longer marks the address as closing, new operations can treat it as unregistered and overlap the deallocation/memset. The new registry generation field does not prevent this: lookups accept raw address only, not generation tokens. Potential impacts are lost buffers/quota accounting, data races, double-free, or use-after-free.

**Required fix:** Keep the exact-generation CLOSING record until object cleanup has completed, reject new init/read/borrow during CLOSING, then remove the matching record atomically. For heap storage, explicitly document/implement caller lifetime contract: foreign threads must not continue to use a raw pointer after successful destroy, or provide an opaque/refcounted handle. Add controlled scheduler/barrier test for teardown-versus-init, not just teardown-versus-already-borrowed access.

### P0-S2: Forward dereferences model before successful borrow

**Source:** `src/ai/native/bitnet.c:1301-1320`, `:1539-1553`, `:1645-1661`.

`forward_layer`, `forward_token`, and `forward_prefill` all evaluate `model->is_fully_bound` **before** `model_begin_borrow()`. Concurrent `model_free_checked`/`model_destroy_checked` can unregister, unbind, zero or release the model at that instant. This is a C memory lifetime/data race even if `model_begin_borrow()` subsequently rejects the call. The existing tests hold a borrow *before* attempting destroy; they do not test the initial forward-entry race.

**Required fix:** Check only null and non-model argument validity before borrowing, verify fully-bound state *after* borrow succeeds, audit every early return to release borrow. Enforce a documented pointer-owner lifetime rule against stale raw pointers. Test a barrier-coordinated first forward entry contending with model destroy/reload and examine with ThreadSanitizer.

### P0-S3: KV cache published ACTIVE before initialized fields installed

**Source:** `src/ai/native/bitnet.c:424-545`, especially `:486-489`, `:518-545`.

Init reserves quota under lock and unlocks for `calloc`; no registry record marks this cache address as **INITIALIZING**. A concurrent `zero_checked` or second init can treat the object as unregistered. Later, `kv_registry_insert_locked()` publishes the record as **ACTIVE** and unlocks, but `kv->k_data`, `kv->v_data`, lengths and allocation fields are only written in `538-545`. Another thread can `destroy_checked` or `reset` against that ACTIVE record during this unfinished publication. The independent review found no protection ensuring only one initializer and no concurrent teardown across this window.

**Required fix:** Establish INITIALIZING reservation/owner state for the object address before allocating, finalize K/V fields before publishing ACTIVE, and make reservation rollback atomic with exact quota accounting. Add deterministic init-versus-zero/destroy/duplicate-init tests and fault injection at both heap allocation and registry growth.

## 3. P1 significant robustness gaps

### P1-S4: Model registry allocation failure produces a false-success or leaked heap handle

**Source:** `src/ai/native/bitnet.c:773-779`, `:1128-1136`, `:238-269`.

`model_registry_insert_locked` can return false if the dynamic registry grows and malloc/realloc fails. `rudy_bitnet_model_create` and `rudy_bitnet_model_load` **ignore the return value**. A created heap object then cannot be destroyed through `_destroy_checked` (not registered); a loaded model may return success without borrow registration, leaving an mmap-backed object operationally unusable and not safely releasable.

**Required fix:** Validate insertion result, cleanup object/mmap on failure, report false/null, and exercise capacity-growth injection.

### P1-S5: Model reload/free/destroy also unregister before finishing teardown

**Source:** `src/ai/native/bitnet.c:750-770`, `:782-810`, `:817-859`, `:1139-1160`.

Marking CLOSING then removing the registry record and unlocking allows another thread to enter `model_load` as though address were unregistered while prior `unbind`/`memset` is still executing. Multiple model load/reload operations are likewise not protected by a full loading transaction.

**Required fix:** Keep CREATED/LOADING/ACTIVE/CLOSING tombstones, serialize ownership per model address across mapping/cleanup, and enforce generation-safe finalization. Test overlap during partial/failed bind.

### P1-S6: Heap provenance lost after free/zero; subsequent destroy cannot reclaim struct

**Source:** `src/ai/native/bitnet.c:383-417`, `:698-748`, `:1139-1165` versus `:592-635`, `:782-815`.

For a heap object created by `kv_cache_create`, a `kv_cache_free_checked` or `zero_checked` removes its only registry record, including `is_heap_allocated`, but **does not free the struct**. A later `kv_cache_destroy_checked` refuses unregistered objects and therefore cannot free the heap struct through the intended public API. Likewise, a heap model created via `model_create`, then `model_free_checked`, cannot subsequently be reclaimed by `model_destroy_checked`. The tests cover direct create→destroy and some stack free cases, not this free→destroy sequence.

**Required fix:** Define separate owning-object record from allocated-buffer state (e.g. CREATED/EMPTY stays registered after buffer free), ensure destroy releases heap allocation exactly once, distinguish stack zero/reset from heap close, and add deterministic create→free→destroy/create→zero→destroy leak tests.

## 4. Additional limitations

- **P2-S7 — ABA/opaque ownership:** The registry records a generation counter, yet public APIs accept only raw pointers, and registry lookup matches address alone. Generation metadata therefore cannot itself prove ownership when an allocator reuses an address. Include explicit supported lifetime ownership semantics or opaque tagged handles in the longer-term design.
- **Unverified on Linux:** No independent ASan/UBSan/TSan or Linux portability run was performed in this audit; availability and portability must not be guessed.
- **Numerical oracle:** Passing known English/Indonesian prompt tests supports tested parity only; does not certify every prompt or CPU architecture.
- **Scope boundary:** This audit is primarily lifecycle/concurrency review, not a broad claim about total model RSS, performance, security of GGUF parsing, R5 or R6.

## 5. Recommended remediation / release gates

**Priority order:** (1) P0-S1 durable CLOSING transaction, (2) P0-S3 INITIALIZING→ACTIVE atomic publication and reservation, (3) P0-S2 borrow-before-read for all forward entry points, (4) P1-S4/P1-S5/P1-S6 ownership and failure rollback, (5) address-reuse contract and sanitizers.

Build failure injection and coordinated overlap reproducers first. Require Windows Release build exit 0, meaningful targeted lifecycle tests, full 224/224 PASS on post-fix code, clean diff, no unrelated changes, Linux sanitizer results or explicit NOT RUN, and **another independent source review** before contemplating production GO. Existing source problems are sufficient for **NO-GO** even if tests remain green.

**Repository policy:** no new worktrees, no parallel code writers, no broad resets/clean, preserve unrelated dirty/untracked files, no push without user instruction.

**Final decision: FUNCTIONAL PASS (previously recorded), SAFETY CERTIFICATION NO-GO (current code inspection).**
