# RudyOS 0.5.29 — readlink(/proc/<pid>/fd/<n>)

Released 2026-12-08. Descriptor targets for `ls -l /proc/<pid>/fd`.

## What is new

* Existing `readlink` (89) extended: `/proc/<pid>/fd/<n>` and
  `/proc/self/fd/<n>` resolve to a target string derived from the descriptor
  kind — `/dev/console`, `pipe:[n]r|w`, `/disk/...`, `/ext2/...`, `/fat/...`,
  `/ramfs/...`, `/proc`, `socket:[n]`, `anon:[n]`.
* `readlinkat(267)` dispatches to the same implementation.
* `/proc/self/exe` still returns `/bin/busybox`.
* Demo runs `ls -l /proc/1/fd` and prints `readlink-ok`.

## Verified

```
demo        : proc fd exit=0
readlink-ok
```

`bash os/tools/e2e-linux.sh` (WSL QEMU 8.2, TCG) →
**PASS 173 / SKIP 0 / FAIL 0**; kernel.bin = **412,292 B** (806 sectors,
padded to 412,672).

## Limits

Targets are synthesised, not real symlink inodes (stat on `/proc/<pid>/fd/<n>`
is not implemented); `pipe:[n]r/w` is RudyOS-specific.
