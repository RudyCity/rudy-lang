# RudyOS 0.5.30 — stat/lstat on /proc/<pid>/fd/<n>

Released 2026-12-08. The descriptor link entries are now proper symlinks.

## What is new

* `stat`/`lstat` on `/proc/<pid>/fd/<n>` returns a symlink (`S_IFLNK`, mode
  0777, size = target length), using the same target text as `readlink`.
* `/proc/self/...` is mapped to `/proc/<pid>/...` inside `stat_path_kernel`, so
  `busybox test -L /proc/self/fd/0` succeeds.
* Demo additionally checks `[ -L /proc/self/fd/0 ] && echo fdlink-ok`.

## Verified

```
readlink-ok
fdlink-ok
demo        : proc fd exit=0
```

`bash os/tools/e2e-linux.sh` (WSL QEMU 8.2, TCG) →
**PASS 174 / SKIP 0 / FAIL 0**; kernel.bin = **412,580 B** (806 sectors,
padded to 412,672).

## Limits

* Only `/proc/self` is rewritten; other magic links are not.
* Symlink targets are synthesised, and `readlink` of `/proc/self/exe` still
  returns `/bin/busybox` for every program.
