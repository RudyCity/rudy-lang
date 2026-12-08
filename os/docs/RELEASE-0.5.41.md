# RudyOS 0.5.41 — signalfd / signalfd4

Released 2026-12-08. Pending signals as a pollable descriptor.

## What is new

* `signalfd(282)` / `signalfd4(289)` create `FD_SIGFD` descriptors; the 8-byte
  mask argument is stored in `Fd.size`.
* `read` returns the task's pending signals that intersect the mask (8-byte
  sigset) and clears them, or `EAGAIN` when none; `poll` reports `POLLIN` while
  any masked signal is pending.
* Userland demo `os/user/signalfdt.c`: block `SIGUSR1` with `rt_sigprocmask`,
  `kill(self, SIGUSR1)`, poll the signalfd, read the sigset, verify the bit.
* Fixed a bad syscall number: the old `SYS_FUTIMENS` was defined as 282, which is
  actually `signalfd`; the define and its case were removed (glibc implements
  `futimens` through `utimensat(280)`).

## Verified

```
demo        : signalfd exit=0
signalfd-ok
```

`bash os/tools/e2e-linux.sh` (WSL QEMU 8.2, TCG) →
**PASS 191 / SKIP 0 / FAIL 0**; kernel.bin = **448,812 B** (877 sectors,
padded to 449,024).

## Limits

* Mask is ignored at delivery time (the kernel still blocks/delivers by its own
  masks); signalfd only exposes already-pending signals.
* No `SFD_NONBLOCK` bookkeeping, no multiple-signal info records, no write.
