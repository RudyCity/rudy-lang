# RudyOS 0.5.11 — unlink/unlinkat on /disk

Released 2026-12-08. Write-side VFS: removing a file from the writable RFS.

## What is new

* `unlink` (87) and `unlinkat` (263) for `/disk/<name>` calling `rfs_unlink`;
  `/ext2` and `/fat` return EROFS; other paths return ENOENT.
* Demo: `busybox sh -c 'echo hi > /disk/unlinkme && rm /disk/unlinkme && [ ! -e /disk/unlinkme ] && echo unlink-ok'`
  — creates, deletes and stats the file through busybox's own tools.

## Verified

```
demo        : busybox rm /disk exit=0
unlink-ok
```

`os/tools/e2e.ps1` → **PASS 131 / SKIP 0 / FAIL 0** (two new checks).
kernel.bin = **398,980 B** (780 sectors, padded to 399,360).

## Limits

* RFS allocation is append-only: unlink frees the directory slot but not the
  sectors (documented in rfs.h).
* No directory removal, no `unlinkat` flags beyond ignoring them, no renaming.
