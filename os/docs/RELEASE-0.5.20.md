# RudyOS 0.5.20 — utimensat/futimens (busybox touch)

Released 2026-12-08. Timestamp-call acceptance so busybox touch works.

## What is new

* `utimensat(280)` and `futimens(282)` resolve the path against `Task.cwd`,
  require it to exist, and accept the timestamp request. RudyOS stores no
  timestamps, so the operation is accepted and ignored (documented).
* Demo: `busybox touch /disk/t.txt`, then `[ -e t.txt ] && echo touch-ok`
  (relative check), then `rm t.txt`.

## Verified

```
demo        : busybox touch exit=0
touch-ok
demo        : busybox touch check exit=0
```

`os/tools/e2e.ps1` → **PASS 146 / SKIP 0 / FAIL 0** (three new checks).
kernel.bin = **401,700 B** (785 sectors, padded to 401,920).

## Limits

* No timestamp storage: utimensat/futimens accept but do not persist times.
* No atime/mtime reporting in stat beyond zeroes.
