# RudyOS 0.5.35 — /dev directory listing

Released 2026-12-08. `ls /dev` now works.

## What is new

* `/dev` is a virtual directory (kind 11) listing `null`, `zero`, `tty`
  (reported as `DT_CHR`), so `ls /dev` and `[ -d /dev ]` succeed.
* Demo extends the device check with `ls /dev; [ -d /dev ] && echo devdir-ok`.

## Verified

```
demo        : dev nodes exit=0
devdir-ok
devnull-ok
```

`bash os/tools/e2e-linux.sh` (WSL QEMU 8.2, TCG) →
**PASS 180 / SKIP 0 / FAIL 0**; kernel.bin = **425,060 B** (831 sectors,
padded to 425,472).

## Limits

Read-only fixed list; no `mknod`, no other nodes, no `/dev/shm` or `/dev/pts`.
