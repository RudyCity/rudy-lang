# RudyOS 0.5.40 — timerfd + ramfs growth

Released 2026-12-08. Timer descriptors, with the ramfs limits raised to fit the
growing userland set.

## What is new

* `timerfd_create(283)`, `timerfd_settime(286)` and `timerfd_gettime(287)`:
  `FD_TIMER` keeps `pos` = next expiry (ms), `size` = interval (ms), `idx` = armed.
  Reads return the number of expirations (one-shot disarms); `poll` reports
  `POLLIN` once expired. `CLOCK_MONOTONIC` only, `EFD_CLOEXEC` accepted.
* Userland demo `os/user/timerfdt.c`: 50 ms one-shot timer, sleep 120 ms, poll,
  read count ≥ 1 → `timerfd-ok` (stack aligned to the SysV entry rule because
  GCC spills with `movaps`).
* **ramfs**: `RAMFS_MAX_FILES` 16 → 32 and the 512 KiB arena moved from
  `0x140000` to `0x180000` (the kernel .bss had grown into the old address).
  This fixed an earlier boot where the last `ramfs_add()` calls silently failed
  and the ext2/fat/rfs demos disappeared.

## Verified

```
demo        : timerfd exit=0
timerfd-ok
```

`bash os/tools/e2e-linux.sh` (WSL QEMU 8.2, TCG) →
**PASS 189 / SKIP 0 / FAIL 0**; kernel.bin = **443,196 B** (866 sectors,
padded to 443,392).

## Limits

* One-shot or fixed-interval only; no absolute (TFD_TIMER_ABSTIME) mode, no
  cancel-on-set, no blocking read (EAGAIN), no wake queue.
* Moving the arena means only one ramfs region is mapped; the 512 KiB cap and
  32-file cap still apply.
