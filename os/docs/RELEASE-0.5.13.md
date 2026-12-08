# RudyOS 0.5.13 — fork inherits the working directory

Released 2026-12-08. Bugfix for 0.5.12: relative paths now work through busybox.

## Root cause

`fork` created the child with a fresh `Task.cwd` (`/`) instead of copying the
parent's. The shell's `cd /disk` only changed the shell task; `cat rel.txt` ran
in a forked child and resolved against `/`, falling through to ramfs (`EPERM`).

## Fix

`proc.c` now copies `parent->cwd` into the child when forking (and keeps it
across execve, since execve reuses the same task).

## Verified

```
demo        : busybox cd relative exit=0
rfs-data          (echo > /disk/rel.txt then cat rel.txt)
/disk             (pwd)
```

`os/tools/e2e.ps1` → **PASS 133 / SKIP 0 / FAIL 0**. kernel.bin =
**399,844 B** (781 sectors, padded to 399,872).

## Remaining limits

* `stat`/`unlink` still do not resolve relative paths.
* `chdir` accepts only the mounted root directories (`/`, `/apps`, `/bin`,
  `/disk`, `/ext2`, `/fat`, `/proc`), not subdirectories.
