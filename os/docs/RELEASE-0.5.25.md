# RudyOS 0.5.25 — MAP_SHARED frames + futex across fork

Released 2026-12-08. First true shared memory between processes.

## What is new

* `mmap(MAP_SHARED | MAP_ANONYMOUS)` allocates one 2 MiB frame, maps it into the
  calling process and records `{va, phys, owner_pid}` in a small global table
  (4 slots).
* `fork()` maps the same physical frame at the same VA in the child when the
  parent owns the shared mapping (copy_user_pages consults `shm_phys_for`), so
  writes are visible in both directions. The frame is not freed on either side
  (documented leak).
* Ownership is checked against the parent pid, so later processes that reuse the
  same mmap window do not inherit a stale shared frame.
* Demo `os/user/shmfutex.c`: mmap MAP_SHARED, fork, child blocks in
  `FUTEX_WAIT` on a word inside the shared frame, parent writes the word and
  calls `FUTEX_WAKE`, child prints `shm-futex-ok`.

## Verified

`bash os/tools/e2e-linux.sh` (WSL QEMU 8.2, TCG) →
**PASS 166 / SKIP 0 / FAIL 0**; kernel.bin = **410,212 B** (802 sectors,
padded to 410,624).

## Limits

* 4 shared mappings maximum, 2 MiB each, never freed.
* Fork-inherited user callee-saved registers are *not* restored by the kernel
  (a `fork` child starts with rbp=0); the demo avoids relying on them by loading
  the shared pointer from a global inside the child. A general fix was attempted
  and reverted because it broke existing busybox fork paths.

## Environment note

The Windows QEMU tree is still absent; the WSL `e2e-linux.sh` harness is the
deterministic gate.
