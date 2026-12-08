# RudyOS status — 0.5.41 (2026-12-08)

Verified through the WSL gate `os/tools/e2e-linux.sh`:
**PASS 191 / SKIP 0 / FAIL 0**. Kernel **448,812 B = 877 sectors** (padded to
449,024). Last commit `117887c`.

The Windows QEMU tree (`build\qemu-win64`) is still absent, so `e2e.ps1` cannot
boot; `e2e-linux.sh` inside WSL is the deterministic gate.

## Complete 0.5.x coverage

| Area | Releases |
|---|---|
| `/proc` | files/listing (0.5.1), maps/cmdline (0.5.6), mounts/self-fd (0.5.9), loadavg/stat (0.5.10), `/proc/<pid>` + full stat (0.5.21), `fd` dir (0.5.28), `fdinfo` (0.5.33) |
| AF_UNIX | socketpair (0.5.2), bind/listen/accept/connect (0.5.4), getsockname (0.5.7), getpeername/shutdown (0.5.8) |
| futex | EAGAIN/WAKE (0.5.3), blocking waiter queue + selftest + timeout (0.5.5), **cross-process MAP_SHARED futex** (0.5.25) |
| VFS | unlink `/disk` (0.5.11), chdir/cwd + fork cwd (0.5.12–13), relative stat/unlink (0.5.14), access (0.5.15), chmod (0.5.16), rename (0.5.17) |
| process | **fork inherits callee-saved registers** (0.5.27), shared mmap owner scoping (0.5.25) |
| readiness | poll (0.5.31), select (0.5.32), eventfd (0.5.38), timerfd (0.5.40), signalfd (0.5.41) |
| devices | /dev/null, /dev/zero, /dev/tty (0.5.34), /dev listing (0.5.35), /dev/random+urandom (0.5.36) |
| syscalls | sysinfo (0.5.39), chown family (0.5.37), getgroups (0.5.18), statfs/fstatfs (0.5.19), utimensat (0.5.20) |
| busybox applets verified | id, df, touch, ulimit, free, date, hostname, wc, stat, cp (cross-mount), uptime, rm |

Every item has a serial marker, harness checks, a `RELEASE-0.5.x.md` note and a
separate commit. `docs/EVIDENCE.md` records the evidence and the measured limits.

## Track 4 (KVM guest) — blocked by environment

* **QEMU 11 TCG** shuts down 64-bit long-mode guests (`exit 0x7F`), with the
  default CPU and with `-cpu max` (round 32, `boot.ps1 -Cpu max`).
* **Nested KVM in WSL** floods the serial port: 5.9–6.5 MB of '0' (round 4) and
  3.5 MB for `host`/`EPYC`/`max`/`qemu64,+svm` (round 15); successful runs
  earlier booted fully (`npt ok`, event injection).
* **WHPX** fails (`hr=c0350005`); no Linux KVM-capable host.
* The Windows QEMU tree disappeared from the workspace, so `e2e.ps1` cannot boot.

H34/H35 (`vmlinuz-lts`, `initramfs-lts` in `os/build/alpine`) and the Android
image in `os/build/android` remain unverified/unrun.

## To continue

A Linux host with KVM + QEMU (nested virtualization, `/dev/kvm`) or AMD SVM
hardware: run `os/tools/e2e-kvm.sh`, then H34/H35 with the Alpine assets, then
the Android image. Local-only optional work: `AF_INET`, `busybox ps` table,
symlink/permission storage, /dev/pts, mknod.
