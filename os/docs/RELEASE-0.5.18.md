# RudyOS 0.5.18 — busybox `id` works (getgroups)

Released 2026-12-08. Small ABI completion that makes a real applet work.

## What is new

* `getgroups(115)` returns zero supplementary groups (uid/gid getters already
  returned 0 in the dispatcher; they are part of the no-permission-model
  design).
* `busybox id` now succeeds: `uid=0 gid=0` (no supplementary groups, so no
  `groups=` suffix).

## Verified

```
uid=0 gid=0
demo        : busybox id exit=0
```

`os/tools/e2e.ps1` → **PASS 141 / SKIP 0 / FAIL 0** (two new checks).
kernel.bin = **400,292 B** (782 sectors, padded to 400,384).

## Limits

* No uid/gid/permission model: everything is root, setuid/setgid are accepted
  but ignored.
