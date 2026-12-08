# RudyOS 0.5.17 — rename/renameat on /disk

Released 2026-12-08. Copy-based rename for the writable RFS.

## What is new

* `rename(82)` and `renameat(264)`: when both paths resolve under `/disk/`, the
  file is copied (4 KiB cap) to the new name and the old entry unlinked; other
  mounts return EROFS.
* Demo: after `cd /disk`, `echo rename-me > a.txt; mv a.txt b.txt && cat b.txt
  && echo rename-ok`.

## Verified

```
chmod-ok
rename-ok
demo        : busybox cd relative exit=0
```

`os/tools/e2e.ps1` → **PASS 139 / SKIP 0 / FAIL 0** (one new check).
kernel.bin = **400,260 B** (782 sectors, padded to 400,384).

## Limits

* Rename is a **copy + unlink**, not an atomic directory-entry rename; files
  larger than 4 KiB are rejected with EINVAL.
* No cross-filesystem rename, no directory rename.
