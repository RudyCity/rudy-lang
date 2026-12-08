# RudyOS status — 0.5.20 (2026-12-08)

Every item below is asserted by `os/tools/e2e.ps1`
(**PASS 146 / SKIP 0 / FAIL 0**) or measured and documented in
`docs/EVIDENCE.md` / `docs/KVM-PLAN.md`.

## Delivered in 0.5.x

| Release | Feature |
|---|---|
| 0.5.1 | `/proc` virtual files + listing |
| 0.5.2 | AF_UNIX `socketpair` + send/recv (`FD_SOCK`) |
| 0.5.3 | `futex` EAGAIN/WAKE |
| 0.5.4 | AF_UNIX `bind`/`listen`/`accept`/`connect` + `unixsock` demo |
| 0.5.5 | futex waiter queue (block/wake) + kernel selftest; timeout polling |
| 0.5.6 | `/proc/self/maps` + `cmdline` |
| 0.5.7 | `getsockname` |
| 0.5.8 | `getpeername` + `shutdown` |
| 0.5.9 | `/proc/mounts` + `/proc/self/fd` |
| 0.5.10 | `/proc/loadavg` + `/proc/stat` (busybox `uptime`) |
| 0.5.11 | `unlink`/`unlinkat` on `/disk` (busybox `rm`) |
| 0.5.12–0.5.13 | `chdir` + per-task cwd; fork inherits cwd (relative paths) |
| 0.5.14 | relative paths for `stat`/`lstat` and `unlink` |
| 0.5.15 | `access`/`faccessat` |
| 0.5.16 | `chmod`/`fchmod`/`fchmodat` (accepted, no permission model) |
| 0.5.17 | `rename`/`renameat` on `/disk` (copy+unlink, 4 KiB cap) |
| 0.5.18 | `getgroups` — busybox `id` works (`uid=0 gid=0`) |
| 0.5.19 | `statfs`/`fstatfs` — busybox `df` works |
| 0.5.20 | `utimensat`/`futimens` — busybox `touch` works |

Kernel: **401,700 B = 785 sectors**; last commit `be3a6f1`.

## Track 4 (KVM guest) — blocked by this environment

Measured repeatedly (rounds 4–26 and earlier):

* **QEMU 11 TCG** shuts down a 64-bit long-mode guest (`exit 0x7F`), so the H34
  bzImage loader cannot be verified on the deterministic gate.
* **Nested KVM in WSL** intermittently floods the serial port: 4 boots on the
  0.5.5 image produced 5.9–6.5 MB of '0' characters, and 4 CPU-model variants
  (`host`, `EPYC`, `max`, `qemu64,+svm`) produced 3.5 MB each — no kernel
  marker. Successful runs earlier did boot fully (`npt ok`, event injection).
* **WHPX** fails on this host (`hr=c0350005`).
* No Linux KVM-capable host with QEMU is available.

The Alpine assets (`os/build/alpine/vmlinuz-lts`, `initramfs-lts`) and the H34
plan are ready for a machine where KVM works.

## Optional work not done

* True shared memory (`mmap MAP_SHARED`) — would let futex be exercised from
  userland across fork (CLONE_VM writes are not shared today).
* `AF_INET` BSD sockets over the kernel TCP stack.
* `/proc/<pid>` directories (busybox `ps`), timestamps, permissions/ownership,
  symlinks, subdirectory chdir.
