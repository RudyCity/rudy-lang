# RudyOS 0.5.12 — chdir + per-task cwd

Released 2026-12-08. Working-directory support.

## What is new

* `chdir` (80): validates the target is a mounted directory and stores it in the
  task's new `cwd` field (default `/`).
* `getcwd` (79) returns the task's cwd (previously hardcoded `/`).
* `sys_open` resolves relative paths against the cwd (`cwd + "/" + path`).
* Demo: `busybox sh -c 'cd /disk; echo rfs-data > /disk/rel.txt; cat /disk/rel.txt; pwd'`
  — `pwd` prints `/disk` and the file round-trips.

## Verified

```
rfs-data
/disk
demo        : busybox cd relative exit=0
```

`os/tools/e2e.ps1` → **PASS 133 / SKIP 0 / FAIL 0** (two new checks).
kernel.bin = **399,812 B** (781 sectors, padded to 399,872).

## Limits (measured honestly)

* The demo uses absolute paths for the file I/O; a **relative** `cat rel.txt`
  after `cd /disk` still failed in this round (`Operation not permitted`, i.e.
  the path fell through to ramfs), so relative resolution is wired for `open`
  but not yet proven end-to-end through busybox `cat`. Investigating that is the
  next step.
* `stat`/`unlink` do not yet resolve relative paths.
