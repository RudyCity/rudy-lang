# RudyOS status — 0.5.21 (2026-12-08)

Every item below is asserted by `os/tools/e2e.ps1`
(**PASS 150 / SKIP 0 / FAIL 0**) or measured/documented in
`docs/EVIDENCE.md`, `docs/KVM-PLAN.md` and the per-release notes.

## Delivered in 0.5.x

| Release | Feature |
|---|---|
| 0.5.1 | `/proc` virtual files + listing |
| 0.5.2 | AF_UNIX `socketpair` + send/recv |
| 0.5.3 | `futex` EAGAIN/WAKE |
| 0.5.4 | AF_UNIX `bind`/`listen`/`accept`/`connect` |
| 0.5.5 | futex waiter queue (block/wake) + timeout polling |
| 0.5.6 | `/proc/self/maps` + `cmdline` |
| 0.5.7 | `getsockname` |
| 0.5.8 | `getpeername` + `shutdown` |
| 0.5.9 | `/proc/mounts` + `/proc/self/fd` |
| 0.5.10 | `/proc/loadavg` + `/proc/stat` (busybox `uptime`) |
| 0.5.11 | `unlink`/`unlinkat` `/disk` (busybox `rm`) |
| 0.5.12–0.5.13 | `chdir`/cwd; fork inherits cwd (relative paths) |
| 0.5.14 | relative `stat`/`lstat` and `unlink` |
| 0.5.15 | `access`/`faccessat` |
| 0.5.16 | `chmod`/`fchmod`/`fchmodat` (accepted) |
| 0.5.17 | `rename`/`renameat` `/disk` |
| 0.5.18 | `getgroups` — busybox `id` works |
| 0.5.19 | `statfs`/`fstatfs` — busybox `df` works |
| 0.5.20 | `utimensat`/`futimens` — busybox `touch` works |
| 0.5.21 | `/proc/<pid>` dirs + full stat line — `cat /proc/<pid>/status` works; `ps` exits 0 but prints no table |

Kernel: **403,812 B = 789 sectors**; last commit `cc88ae4`.

## Track 4 (KVM guest) — blocked by this environment

* **QEMU 11 TCG** shuts down a 64-bit long-mode guest (`exit 0x7F`) → H34 bzImage
  loader cannot be verified on the deterministic gate.
* **Nested KVM in WSL** floods the serial port on every attempt: 5.9–6.5 MB of
  '0' characters on the 0.5.5 image, 3.5 MB with each of `host`, `EPYC`, `max`,
  `qemu64,+svm` — no kernel marker. Earlier runs did boot fully (`npt ok`,
  event injection).
* **WHPX** fails on this host (`hr=c0350005`).
* No Linux KVM-capable host with QEMU is available.

Alpine assets (`os/build/alpine/vmlinuz-lts`, `initramfs-lts`) and the H34 plan
are ready for a machine where KVM works.

## Optional work not done

* True shared memory (`mmap MAP_SHARED`) for cross-task futex.
* `AF_INET` BSD sockets over the kernel TCP stack.
* `busybox ps` table output, permissions/ownership, symlinks, timestamps,
  subdirectory `chdir`.


## Latest measurements (rounds 31–32)

* After a WSL hang (round 31) the service recovered; `os/kernel/vmm.c` was
  verified clean and the image rebuilt to 403,812 B.
* H35 (64-bit long-mode guest) was re-tested on Windows QEMU 11 TCG with
  `-cpu max` via `os/tools/boot.ps1 -Cpu max`:
  `guest longmode rax=0 exit=7f (unexpected)` — long mode is unavailable under
  TCG regardless of CPU model. The experiment was reverted.
* Final state: e2e **PASS 150 / SKIP 0 / FAIL 0**, kernel 403,812 B = 789
  sectors, commits `3d9c38a` (H35 note) and `21912ba` (status).
