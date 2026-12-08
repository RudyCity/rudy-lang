# RudyOS 0.5.22 — busybox ulimit (rlimit calls already present)

Released 2026-12-08. First release verified through the WSL `e2e-linux.sh`
harness after the Windows QEMU binary disappeared from the workspace.

## What is new

* No kernel code was needed: `getrlimit`/`setrlimit`/`prlimit64` already existed.
  This release adds the busybox `ulimit -n` demo (prints the 16-descriptor
  NOFILE limit) plus `echo rlimit-ok`, wired into both harnesses.
* Version strings bumped to 0.5.22.

## Verified

```
16
rlimit-ok
demo        : busybox ulimit exit=0
```

`bash os/tools/e2e-linux.sh` (WSL QEMU 8.2, TCG) →
**PASS 155 / SKIP 0 / FAIL 0**; kernel.bin = **403,940 B** (789 sectors,
padded to 403,968).

## Environment note

The Windows QEMU tree (`build\qemu-win64`) is missing from the workspace, so
`os/tools/e2e.ps1` cannot boot. `os/tools/e2e-linux.sh` inside WSL is the
deterministic gate until QEMU is restored.
