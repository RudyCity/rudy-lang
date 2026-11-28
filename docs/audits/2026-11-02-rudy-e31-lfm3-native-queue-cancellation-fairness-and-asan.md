# Rudy Lang E31 — Native LFM3 bounded queue cancellation, reuse and fairness contract

**Date:** 2026-11-02 (Asia/Jakarta)
**Workspace:** `<REPO>`, branch `master`; baseline pushed HEAD `5209b1d`.
**Change discipline:** No new worktree; no commit/push; no reset/stash. Existing concurrent Rudy LFM3 / Python edits were preserved.

## Purpose and design choice

Rather than create a duplicate scheduler, E31 strengthens Rudy's existing POSIX-native single-model LFM3 queue prototype in `tools/ai/lfm3_posix_persistent_queue.c`. This is **development of Rudy itself**, not Smart Seller or Cika. The tool already implements a synchronous stdin-driven batch, up to 12 pending jobs, 4 tenants, 4 pending jobs per tenant, 256 UTF-8 user bytes per job, max 8 generated tokens, and round-robin dispatch between tenants with a single reusable model and one reusable KV session.

Existing pre-E31 changes to this queue, including cooperative deadline cancellation and optional research-only token prompt trace, were retained.

## Changes implemented

- **Queued-job-only `CANCEL <ordinal>`** protocol. It cancels a request before dispatch, never publishes output, wipes the canceled request's prompt bytes, reports `CANCEL_OK`, and updates the global pending count and tenant's pending count. Missing/stale/duplicate/noncanonical/out-of-range IDs fail closed with exit code 14 (`CANCEL_REJECTED`).
- **Stable ordinal within each batch**, even if a canceled slot is reused. The ordinal does *not* identify a job globally across batches: it intentionally resets following `FLUSH`. This API is a bounded local CLI prototype, not a durable distributed queue.
- **Slot reuse**: canceled job slots can be used for new work, while total **live pending** slots remain capped at 12. Prior canceled jobs no longer consume queue admission capacity.
- **Tenant-lane reuse**: when the 4 tenant lanes are in use, a lane with zero outstanding requests may be reclaimed for a new tenant without changing the IDs of other active lanes.
- **Fair dispatch, unchanged**: `pick_next` rotates tenants, skipping canceled slots. A processed job is removed from live pending quota. `BATCH_OK jobs=` now reports the actual number served, excluding canceled jobs. An empty post-cancel `FLUSH` resets queue state.
- **Safe shutdown**: `QUIT` and EOF reject *live pending* jobs but allow already-canceled entries. `EXIT_OK` includes the count of pre-dispatch cancellations.
- The existing cooperative `RUDY_LFM3_JOB_DEADLINE_MS` remains the **only** runtime cancellation mechanism for a job already executing a 24-layer forward. stdin `CANCEL` is not an active-generation interrupt.

Files updated (pre-existing dirty files, preserving other modifications):
1. `tools/ai/lfm3_posix_persistent_queue.c`
2. `tools/ai/lfm3_persistent_queue_contract.py`

## Tests

### Build and deterministic contract

`bash tools/ai/instabox-probes/q6_persistent_queue.sh` on native Ubuntu WSL2 Linux:

- `gcc -O3 -std=c11 -Wall -Wextra -Werror` compile PASS.
- Existing round-robin, repeated flushes, 10 negative queue admissions and deadline-environment validation PASS.
- E31 new cases: cancellation of ordinal 0 and later ordinal 1, slot reuse with newly issued ordinal, cancel/reclaim tenant lane, 12-live-job admission after 2 cancellations and 2 replacements, cancel all and flush empty, multiple malformed/duplicate/stale cancellation requests, and no output for canceled IDs: **PASS**.
- Final output: `PASS E31 native queue: stable cancel IDs, slot/tenant reuse, fair order, overcapacity recovery, 8 negative cancellation contracts`.

### Sanitizers

Recompiled the standalone queue and first-party model source directly under WSL GCC with `-fsanitize=address,undefined -fno-omit-frame-pointer`, then ran the complete Python queue contract with `ASAN_OPTIONS=detect_leaks=1:halt_on_error=1` and `UBSAN_OPTIONS=halt_on_error=1`.

**PASS**: no AddressSanitizer/UndefinedBehaviorSanitizer error was reported by this bounded test corpus. This does not replace wider concurrency/thread sanitization or clean-tree CI.

### Actual LFM3 GGUF inference

Ran the real native LFM3 Q4 GGUF at `/tmp/rudy-e28-model-run/models/LFM3-1.7B-Q4_K_M.gguf`, two queued jobs from `tenant_a` and `tenant_b`; canceled ordinal 0 before `FLUSH`:

```text
READY model_load_seconds=0.324 cache_budget_bytes=12302396 worker_env=2
CANCEL_OK ordinal=0 tenant=tenant_a
RESULT ordinal=1 tenant=tenant_b input_tokens=14 output_tokens=1 first_id=48 seconds=10.365
BATCH_OK jobs=1 model_reloads=0
PEAK_RSS_MiB 1097.02
EXIT_OK served=1 model_loads=1 canceled=1
```

Exit 0. The canceled prompt never entered inference. All outputs are from first-party native Rudy LFM3, not Ollama or llama.cpp.

## Limitations and priority for next phase

1. **No production multi-session scheduler yet.** The queue is synchronous and batch-oriented with one live model and one session. FIFO between jobs of one tenant plus round-robin across tenant lanes; it does not run 2+ forward sessions simultaneously.
2. **No active-job stdin cancellation.** `CANCEL` handles pending jobs only. Model generation deadline uses cooperative checks at safe token boundaries and cannot preempt a single 24-layer forward.
3. **No durable IDs or persistent state.** The per-batch ordinal resets on each flush, and the stdin protocol provides no authentication, network exposure or durable resume semantics. Tenant names are provided by a trusted caller, not verified identities.
4. **No production 4-vCPU/8-GiB certification.** Real GGUF run was one served and one canceled job, not many simultaneous tenants or a memory-pressure trial.
5. **Additional gates:** Introduce a reusable first-party C scheduler interface with queue admission, fairness, cancellation, deadline and per-session ownership; integrate only with explicit opt-in and preserve the native model/GGUF oracle. Ensure no global KV cache sharing and no duplicate scheduler paths. Run deterministic randomized state-machine tests, thread ownership sanitizer tests, and actual cgroup-limited capacity trials.
6. **No commit/push** performed for E31; earlier BitNet E24–E29 commit `5209b1d` remains latest acknowledged baseline.

**Disposition:** E31 pending-cancellation and bounded queue reuse implemented and validated, actual native LFM3 one-job-after-cancel PASS. Production scheduler certification remains **PENDING**.
