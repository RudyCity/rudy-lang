# RudyOS 0.5.39 — sysinfo(99)

Released 2026-12-08. System-wide statistics.

## What is new

* `sysinfo(99)` fills the Linux x86_64 `struct sysinfo`: uptime (seconds),
  `totalram` from `mem_usable_bytes()`, live task count in `procs`, `mem_unit`
  1; loads, free/shared/buffer ram and swap are zero (no accounting yet).
* Userland test `os/user/sysinfot.c` calls it and requires `totalram > 0` and
  `procs > 0` → `sysinfo-ok`.

## Verified

```
demo        : sysinfo exit=0
sysinfo-ok
```

`bash os/tools/e2e-linux.sh` (WSL QEMU 8.2, TCG) →
**PASS 187 / SKIP 0 / FAIL 0**; kernel.bin = **436,908 B** (854 sectors,
padded to 437,248).

## Limits

* No load averages, free-memory accounting, swap or shared/buffer numbers.
* `mem_unit` 1 with raw usable bytes; `uptime` comes from the PIT millisecond
  counter.
