# RudyOS 0.5.26 — busybox cp across mounts

Released 2026-12-08. Cross-filesystem copy verified.

## What is new

* Demo runs a busybox shell command that copies `/ext2/hello.txt` (read-only
  ext2) to `/disk/copy.txt` (writable RFS), cats it back, checks it exists and
  removes it again.

## Verified

`bash os/tools/e2e-linux.sh` (WSL QEMU 8.2, TCG) →
**PASS 169 / SKIP 0 / FAIL 0**; kernel.bin = **410,436 B** (802 sectors,
padded to 410,624).
