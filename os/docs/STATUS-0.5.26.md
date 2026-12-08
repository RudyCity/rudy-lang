# RudyOS status — 0.5.26 (2026-12-08)

Verified through the WSL gate `os/tools/e2e-linux.sh`:
**PASS 169 / SKIP 0 / FAIL 0**. Kernel **410,436 B = 802 sectors**.

## Highlights since 0.5.24

* 0.5.25: `mmap(MAP_SHARED|MAP_ANONYMOUS)` frames shared across `fork` (owner-
  scoped registry) + `shmfutex` demo: a child blocks in `FUTEX_WAIT` on a word
  in the shared frame; the parent writes it and calls `FUTEX_WAKE`
  (`shm-futex-ok`).
* 0.5.26: `busybox cp` from read-only ext2 to writable RFS, verified end to end.

## Full 0.5.x coverage

| Area | Releases |
|---|---|
| `/proc` | files/listing, maps, cmdline, mounts, self/fd, loadavg/stat, `/proc/<pid>` |
| AF_UNIX | socketpair, bind/listen/accept/connect, getsockname, getpeername, shutdown |
| futex | EAGAIN/WAKE, blocking waiter queue + selftest, timeout-safe polling, cross-process shared-memory futex |
| VFS | unlink, chdir/cwd + fork cwd, relative open/stat/unlink, access, chmod, rename, cross-mount copy |
| applets verified | id, df, touch, ulimit, free, date, hostname, wc, stat, cp, uptime, rm |

## Track 4 — still blocked

QEMU TCG shuts down 64-bit long-mode guests (`0x7F`, default CPU and `-cpu max`);
nested KVM in WSL floods the serial port on every attempted CPU model; WHPX
fails (`hr=c0350005`); no Linux KVM-capable host; the Windows QEMU tree is
missing from the workspace, so `e2e.ps1` cannot boot. H34/H35 (Alpine bzImage +
initramfs) and the Android image remain unverified/unrun.

## To continue

A KVM-capable Linux host (nested virtualization, `/dev/kvm`) or AMD SVM hardware:
`os/tools/e2e-kvm.sh`, then H34/H35 with `os/build/alpine/vmlinuz-lts` +
`initramfs-lts`, then `os/build/android/`. Optional local work: `AF_INET`,
general fork register inheritance, `busybox ps` table.
