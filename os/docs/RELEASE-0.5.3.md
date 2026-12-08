# RudyOS 0.5.3 — futex ABI slice

Released 2026-12-08. Adds the futex syscall family used by pthread mutex/condvar.

## What is new

* `futex(uaddr, op, val, timeout, uaddr2, val3)` (syscall 202):
  * `FUTEX_WAIT`: reads the 32-bit word; returns `EAGAIN` when it differs from
    `val`, otherwise polls cooperatively (yielding) until the word changes, the
    relative timeout expires, or a bounded spin cap is hit (returns
    `ETIMEDOUT`). The cap guarantees a matched value can never hang the
    cooperative scheduler.
  * `FUTEX_WAKE`: reports 0 woken — this slice has no waiter queue yet.
* Freestanding user demo `os/user/futex.c`: asserts the ABI paths
  (`EAGAIN` for a mismatched value, `WAKE` returns 0) and prints `futex-ok`.
  Built as a static ELF, executed natively on the host as a sanity check,
  embedded as a kernel blob and run in ring 3.

## Verified

```
demo        : futex demo exit=0
futex-ok
```

`os/tools/e2e.ps1` → **PASS 112 / SKIP 0 / FAIL 0** (two new futex checks).
kernel.bin = **386,756 B** (756 sectors, padded to 387,072).

## Limits

* No futex wait queue: `FUTEX_WAKE` does not actually wake a blocked task; WAIT
  observes word changes by polling. Real pthread blocking semantics therefore
  only work when another task changes the word.
* No `FUTEX_WAIT_BITSET`/`FUTEX_REQUEUE`/priority inheritance.
* The Linux-guest boot (H34) and the full `AF_INET` socket API remain open.
