# RudyOS 0.5.37 — chown/lchown/fchown/fchownat

Released 2026-12-08. Ownership calls accepted (no ownership model yet).

## What is new

* `chown(92)`, `lchown(94)`, `fchown(93)` and `fchownat(260)` resolve the path
  (or validate the fd) and accept the request; ownership is **not stored**,
  because RudyOS has no uid/gid model (documented, matching chmod/access).
* Demo: create `/disk/own.txt`, `chown 0:0` it, expect `chown-ok`, remove it.

## Verified

```
demo        : busybox chown exit=0
chown-ok
```

`bash os/tools/e2e-linux.sh` (WSL QEMU 8.2, TCG) →
**PASS 183 / SKIP 0 / FAIL 0**; kernel.bin = **426,636 B** (834 sectors,
padded to 427,008).

## Limits

Ownership is validated but ignored; `stat` still reports uid/gid 0.
