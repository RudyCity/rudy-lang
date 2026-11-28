# Rudy Lang R4.2 — Independent Post-Implementation Safety Re-Audit

Date: 2026-10-31 (Asia/Jakarta)
Project: `<REPO>`
Audited commit: `8df6ed4` on `master`
Reviewer: independent source inspection, not the implementing Antigravity agent
Status: **FUNCTIONAL PASS / SECURITY RELEASE NO-GO**

## Verified evidence

The implementer job `clj_1793426302191_09c1ef2c` reported `ARTIFACTS_VERIFIED`, exit 0, and committed five scoped files to `8df6ed4`; the repository HEAD and worktree list were independently checked. The implementing report documents Windows Release build PASS, native suite 1/1 PASS (157.80 s) and full 224/224 PASS (189.00 s). These are tests of covered behavior, not exhaustive evidence of C lifetime safety. This review is source-only; no sanitizer or newly authored race reproducer was run. Unrelated dirty `src/stdlib/builtin_stdlib_io.c`, earlier untracked documentation and prior detached worktree were preserved.

## Positive improvements

1. `rudy_bitnet_kv_cache_destroy_checked` now tests `rec->in_use` and `rec->is_heap_allocated` while holding the registry lock, instead of blindly `free(kv)` after a rejected teardown (`src/ai/native/bitnet.c:592-635`).
2. `rudy_bitnet_kv_cache_zero_checked` rejects zero when `rec->in_use`, and removes the registry entry and quota under the lock (`383-417`).
3. `rudy_bitnet_model_free_checked` refuses to dereference an unregistered object, while model forward operations now use an active borrower count (`1139-1165`, `292-320`).
4. R4.2 checks and the 224-suite regression passed in the implementer's verification report.

## Release-blocking findings requiring remediation

### P0-A1 — Registry entry is removed before resource teardown completes

`kv_cache_zero_checked` removes the cache registry entry and releases the lock at `395-404`, but only afterwards reads/frees its K/V buffers and zeroes the caller object at `406-410`. `kv_cache_free_checked` does the same at `717-743`, and `kv_cache_destroy_checked` at `607-630`. Another thread can call first-init on the *same* still-addressable cache after it disappears from the registry but before teardown finishes; that init may register new K/V buffers, and the original cleanup can then overwrite their fields or free object storage. The process quota may count the new allocation whose pointers are lost. If the heap object is destroyed, concurrent access without an explicit external ownership contract can also dereference freed storage.

**Required:** reserve a durable CLOSING tombstone that blocks all operations until resource reclamation and final unregister are complete; ensure finalize cannot unregister a new generation. Provide synchronized, deterministic overlapping teardown/init tests. Opaque handles or an explicit separate lifetime owner may be needed for a fully enforceable contract. Avoid holding the global mutex while slow alloc/free if possible.

### P0-A2 — Model forward reads public fields before acquiring its borrow

`rudy_bitnet_forward_layer` checks `model->is_fully_bound` at `1310` before `model_begin_borrow` at `1318`; `rudy_bitnet_forward_token` does the same at `1546` before `1550`. A different thread may call `rudy_bitnet_model_destroy_checked` or `model_free_checked`, remove the registry record and unmap/free memory in that window. The pre-borrow field read can race with `memset` or free. Even failed reads are undefined behavior when object memory has been freed.

**Required:** validate only the pointer (not its fields) before acquiring a stable lifetime borrow, then validate state while protected; precisely define how caller prevents a stale pointer from outliving its owning handle. Add test for concurrent first forward entry versus model destroy/free.

### P1-A3 — Model registry insertion failures are silently ignored

`rudy_bitnet_model_create` calls `model_registry_insert_locked` without checking its return at `777` and returns a model pointer regardless. If registry growth allocation fails, subsequent `model_destroy_checked` refuses to free the unregistered heap object. Similarly `rudy_bitnet_model_load` ignores registry insertion failure at `1133` and returns true even though borrow gating cannot find the model and mapped resources may remain unowned.

**Required:** check registry insertion results and fail/rollback exactly once; inject allocation failures around registry capacity expansion; assert no leaks and no misleading successful model load.

### P1-A4 — Model load/teardown has similar cross-thread closing gaps

`rudy_bitnet_model_init` (`750-770`), `model_destroy_checked` (`782-810`) and `model_load` (`836-859`) unregister a model before performing unbind, memset or bind outside the lock. Another caller can race a new load or borrow of the same raw pointer. Model load is also not guarded as a whole against simultaneous reload/destroy. Treat model lifetime transactions as one state-machine design with CLOSING, not simply a registry address lookup.

**Required:** maintain a closing tombstone, prohibit new use/load while teardown is in progress, and ensure exact generation matches. Clarify thread-ownership and stale pointer limits.

## Exit criteria / next action

- **R4.2 functional regression: PASS** under Windows Release, 224/224.
- **Independent security audit: NO-GO** due to P0-A1 and P0-A2; P1-A3 and P1-A4 also require remediation.
- Run barrier-controlled race tests, failure-injection and Linux ASan/UBSan/TSan on the final code before an unrestricted production decision. Do not claim numerical oracle exact parity outside the tested scope.
- Implement a scoped follow-up on `master` **without new worktrees**. Preserve unrelated working changes and do not push. Require independent re-review after any new commit.

This document is an evidence-based source inspection, **not** a runtime sanitizer certification.
