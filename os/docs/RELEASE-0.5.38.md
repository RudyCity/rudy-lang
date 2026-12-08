# RudyOS 0.5.38 — eventfd / eventfd2

Released 2026-12-08. Pollable counter descriptor.

## What is new

* `eventfd(284)` and `eventfd2(290)` create `FD_EVENT` descriptors whose counter
  lives in `Fd.pos`.
* `write` requires exactly 8 bytes and adds the value (0xFFFF... rejected);
  `read` returns the current counter and resets it to 0, or `EAGAIN` when zero.
* `poll` reports `POLLIN` when the counter is non-zero and `POLLOUT` while it can
  still grow.
* Userland demo `os/user/eventfdt.c`: create, write 1, poll (`POLLIN`), read 1,
  poll again (not ready) → `eventfd-ok`.

## Verified

```
demo        : eventfd exit=0
eventfd-ok
```

`bash os/tools/e2e-linux.sh` (WSL QEMU 8.2, TCG) →
**PASS 185 / SKIP 0 / FAIL 0**; kernel.bin = **431,980 B** (844 sectors,
padded to 432,128).

## Limits

* No blocking wait on read (returns EAGAIN), no `EFD_SEMAPHORE`, no
  `EFD_NONBLOCK` bookkeeping (only `EFD_CLOEXEC` accepted).
* Counter is a plain 64-bit add with no wait queue wakeups.
