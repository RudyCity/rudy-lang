# RudyOS status — 0.5.24 (2026-12-08, final round 40)

Verified through the WSL gate `os/tools/e2e-linux.sh`:
**PASS 164 / SKIP 0 / FAIL 0**. Kernel **404,612 B = 791 sectors**.

## 0.5.x delivered

| Area | Releases |
|---|---|
| `/proc` | 0.5.1 files+listing, 0.5.6 maps/cmdline, 0.5.9 mounts/self-fd, 0.5.10 loadavg/stat, 0.5.21 `/proc/<pid>` + full stat line |
| AF_UNIX | 0.5.2 socketpair/send/recv, 0.5.4 bind/listen/accept/connect, 0.5.7 getsockname, 0.5.8 getpeername/shutdown |
| futex | 0.5.3 EAGAIN/WAKE, 0.5.5 blocking waiter queue + selftest, timeout-safe polling |
| VFS | 0.5.11 unlink `/disk`, 0.5.12–13 chdir/cwd + fork inheritance, 0.5.14 relative stat/unlink, 0.5.15 access, 0.5.16 chmod, 0.5.17 rename |
| busybox applets verified | `id` (0.5.18), `df` (0.5.19), `touch` (0.5.20), `ulimit` (0.5.22), `free`/`date`/`hostname` (0.5.23), `wc`/`stat` (0.5.24) |

Every item has a serial marker, harness checks, a `RELEASE-0.5.x.md` note and a
separate commit.

## Track 4 (KVM guest) — blocked by environment

* TCG: 64-bit long-mode guest shutdown (`exit 0x7F`), default CPU and `-cpu max`.
* Nested KVM WSL: serial floods 3.5–6.5 MB on every attempted CPU model
  (`host`, `EPYC`, `max`, `qemu64,+svm`); successful runs earlier booted fully.
* WHPX fails (`hr=c0350005`); no Linux KVM-capable host.
* The Windows QEMU tree (`build\qemu-win64`) disappeared from the workspace, so
  `e2e.ps1` cannot boot; `e2e-linux.sh` inside WSL is the deterministic gate.

H34/H35 (loader `vmlinuz-lts` + `initramfs-lts`) and the Android image in
`os/build/android/` therefore remain unverified/unrun.

## To continue

Provide a Linux host with KVM + QEMU (nested virtualization, `/dev/kvm` access)
or AMD SVM hardware: run `os/tools/e2e-kvm.sh`, then H34/H35 with the Alpine
assets, then the Android image. Optional work that can still be done here:
true shared memory (`mmap MAP_SHARED`) for cross-task futex, `AF_INET` sockets,
`busybox ps` table.
