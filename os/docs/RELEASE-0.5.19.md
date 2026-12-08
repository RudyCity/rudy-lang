# RudyOS 0.5.19 — statfs/fstatfs (busybox `df`)

Released 2026-12-08. Filesystem statistics for busybox df.

## What is new

* `statfs(137)` and `fstatfs(138)` fill a 120-byte Linux `statfs` with
  plausible values per mount: `/disk` (rfs type, 256 blocks), `/ext2` (0xEF53),
  `/fat` (0x4d44), `/proc` (0x9fa0). Free counts are 0 (no allocator stats).
* `busybox df` now succeeds and prints the standard header.

## Verified

```
Filesystem           1K-blocks      Used Available Use% Mounted on
demo        : busybox df exit=0
```

`os/tools/e2e.ps1` → **PASS 143 / SKIP 0 / FAIL 0** (two new checks).
kernel.bin = **401,348 B** (784 sectors, padded to 401,408).

## Limits

* Block/file counts are fixed approximations; f_bfree/f_bavail/f_ffree are 0, so
  df's Used/Use% columns are not meaningful yet.
* No f_flags, fsid, or per-filesystem name lengths.
