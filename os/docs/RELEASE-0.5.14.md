# RudyOS 0.5.14 — relative paths for stat/lstat and unlink

Released 2026-12-08. Completes relative path handling for the common syscalls.

## What is new

* `stat(4)`/`lstat(6)` resolve relative paths against the task cwd before
  `stat_path_kernel`.
* `unlink(87)`/`unlinkat(263)` resolve relative paths before the RFS unlink.
* Demo extended: after `cd /disk`, `echo rfs-data > rel.txt`, `cat rel.txt`,
  `[ -e rel.txt ] && echo stat-rel-ok`, `rm rel.txt`,
  `[ ! -e rel.txt ] && echo unlink-rel-ok`, `pwd`.

## Verified

```
demo        : busybox cd relative exit=0
rfs-data
stat-rel-ok
unlink-rel-ok
/disk
```

`os/tools/e2e.ps1` → **PASS 135 / SKIP 0 / FAIL 0** (two new checks).
kernel.bin = **399,652 B** (781 sectors, padded to 399,872).

## Remaining limits

* `chdir` accepts only the mounted root directories, not subdirectories.
* Path resolution is text concatenation (no `..` normalisation, no symlinks).
