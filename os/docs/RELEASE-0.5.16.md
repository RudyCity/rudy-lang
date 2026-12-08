# RudyOS 0.5.16 — chmod/fchmod/fchmodat

Released 2026-12-08. Permission-call acceptance for busybox tools.

## What is new

* `chmod(90)`, `fchmod(91)` and `fchmodat(268)` are accepted: the path is
  resolved against `Task.cwd` and must exist; `fchmod` accepts any valid fd.
  RudyOS has no uid/gid/permission model, so the mode is **accepted and ignored**
  (documented explicitly, not a silent lie).
* Demo: after `cd /disk`, `chmod 755 a.txt && echo chmod-ok`.

## Verified

```
access-ok
access-neg-ok
chmod-ok
demo        : busybox cd relative exit=0
```

`os/tools/e2e.ps1` → **PASS 138 / SKIP 0 / FAIL 0** (one new check).
kernel.bin = **399,748 B** (781 sectors, padded to 399,872).

## Limits

* Mode bits are not stored or enforced; `chmod` only validates existence.
* No ownership model (`chown` not implemented).
