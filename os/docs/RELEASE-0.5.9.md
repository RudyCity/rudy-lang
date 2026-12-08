# RudyOS 0.5.9 — /proc/mounts and /proc/self/fd

Released 2026-12-08. Two more generated /proc files.

## What is new

* `/proc/mounts`: the mounted volumes in Linux mounts format
  (`/dev/rfs /disk rfs rw 0 0`, `/dev/disk /ext2 ext2 ro 0 0`,
  `/dev/disk /fat vfat ro 0 0`, `proc /proc proc ro 0 0`).
* `/proc/self/fd`: one line per used descriptor (`0 -> stdio`, `3 -> proc`, ...)
  with the backend kind (stdio/ramfs/pipe/rfs/ext2/fat/proc/sock).
* `/proc` listing keeps the new `mounts` entry; `self/fd` is reachable under
  `self/`.

## Verified

```
demo        : busybox cat /proc/mounts exit=0
demo        : busybox cat /proc/self/fd exit=0
proc /proc proc ro 0 0
0 -> stdio
```

`os/tools/e2e.ps1` → **PASS 125 / SKIP 0 / FAIL 0** (four new checks).
kernel.bin = **396,996 B** (776 sectors, padded to 397,312).

## Limits

* mounts text is static (matches RudyOS's fixed mount table), not a live VFS walk.
* self/fd lists kernel descriptor kinds, not POSIX open flags/paths.
