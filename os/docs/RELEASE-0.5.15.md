# RudyOS 0.5.15 — access/faccessat

Released 2026-12-08. File-existence permission check used by `test -r/-w/-x`.

## What is new

* `access(21)` and `faccessat(269)` resolve the path against `Task.cwd` and report
  whether it exists (mounted dir, ramfs file, /disk entry, /fat entry, /ext2
  entry or /proc name); mode bits are accepted but no permission model exists,
  so an existing file is reported accessible.
* Demo extension after `cd /disk`:
  `[ -r a.txt ] && echo access-ok`, `[ -r missing ] || echo access-neg-ok`.

## Verified

```
stat-rel-ok
unlink-rel-ok
access-ok
access-neg-ok
demo        : busybox cd relative exit=0
```

`os/tools/e2e.ps1` → **PASS 137 / SKIP 0 / FAIL 0** (two new checks).
kernel.bin = **399,332 B** (780 sectors, padded to 399,360).

## Limits

* No uid/gid/permission model: `access` checks existence only; W_OK/X_OK are not
  enforced.
* `faccessat` ignores dirfd and flags (AT_EACCESS/AT_SYMLINK_NOFOLLOW).
