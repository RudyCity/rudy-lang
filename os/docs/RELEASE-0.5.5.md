# RudyOS 0.5.5 — futex waiter queue

Released 2026-12-08. `FUTEX_WAIT` now blocks the calling task and `FUTEX_WAKE`
readies the matching waiters instead of polling.

## What is new

* Kernel waiter table (`FutexWaiter[8]`, address-keyed) and a new scheduler
  block kind `WAIT_FUTEX`; `task_wake_futex(slot)` readies the blocked task.
* `FUTEX_WAIT` registers itself, blocks, and after waking re-checks the word
  (loop) or returns `ETIMEDOUT` when the relative timeout/queue conditions say so.
* `FUTEX_WAKE` wakes up to `val` waiters registered on the same address and
  returns the number woken.
* Kernel-context selftest at boot (`futex_selftest`): creates a kernel task that
  blocks on the queue, sets the shared word and wakes it, then prints
  `futex       : waiter queue PASS (block/wake round trip)`.

## Verified

```
futex       : waiter queue PASS (block/wake round trip)
demo        : futex demo exit=0
futex-ok
```

`os/tools/e2e.ps1` → **PASS 115 / SKIP 0 / FAIL 0** (one new queue check plus
the existing futex checks). kernel.bin = **394,340 B** (771 sectors, padded to
394,752).

## Limits / lessons

* The userland threading demo (`clone(CLONE_VM)` + blocked thread) hung the boot
  at `[proc] fork ... (shared)`; that experiment was reverted and the queue is
  verified by the kernel task selftest instead. A safe userland blocked-thread
  demo (thread lifetime vs. process exit) is still open.
* Waiters are address-keyed globally (no per-mm namespace), and fork/exit do not
  yet cancel queued waiters.
* `FUTEX_WAIT_BITSET`/`REQUEUE`/priority inheritance are not implemented.


## Addendum (2026-12-08): timeout waits poll

The cooperative scheduler has no timer-driven wake queue, so a blocking WAIT
with a relative timeout could outlive its deadline. `FUTEX_WAIT` now polls
cooperatively (bounded spin + deadline) when a timeout is supplied, and uses the
blocking waiter queue only when no timeout is given. The kernel queue selftest
(no timeout) still exercises block/wake; e2e remains PASS 115.
