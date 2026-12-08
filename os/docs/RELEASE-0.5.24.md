# RudyOS 0.5.24 — busybox wc/stat

Released 2026-12-08. Read/stat applets verified.

## What is new

* Demo runs `busybox wc -c /ext2/hello.txt` (prints the file's 38 bytes) and
  `busybox stat /ext2/hello.txt` (prints the `File:` header); no kernel changes.

## Verified

`bash os/tools/e2e-linux.sh` (WSL QEMU 8.2, TCG) →
**PASS 164 / SKIP 0 / FAIL 0**; kernel.bin = **404,612 B** (791 sectors,
padded to 404,992).
