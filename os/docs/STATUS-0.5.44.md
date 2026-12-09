# RudyOS status — 0.5.44 (2026-12-09, final rounds 78-80)

Verified gates (build+boot in one WSL invocation for KVM):

```
os/tools/e2e-kvm.sh   (real KVM, AMD Ryzen 7 6800H) : PASS 34 / SKIP 0 / FAIL 0
os/tools/e2e-linux.sh (TCG)                        : PASS 191 / SKIP 0 / FAIL 0
kernel.bin 449,916 B = 879 sectors (padded 450,048)
```

Last commits: `a77312c` … `db008d7`, `c9087a7`, `d3dc7c7` (H34/H35 work).

## (A) ABI breadth / userspace — complete

0.5.1–0.5.44: `/proc` (files, maps, cmdline, mounts, fd, fdinfo, `<pid>`),
AF_UNIX (socketpair, bind/listen/accept/connect, getsockname/getpeername,
shutdown), futex (EAGAIN/WAKE, blocking waiter queue, timeout, MAP_SHARED
cross-process), VFS (unlink/rename/chmod/chown/access/utimensat, chdir/cwd,
relative paths), fork callee-saved register inheritance, poll/select/eventfd/
timerfd/signalfd, /dev nodes, sysinfo/statfs, and verified busybox applets
(id, df, touch, ulimit, free, date, hostname, wc, stat, cp, uptime, rm).

## (B) Track 4

**H35 — 64-bit long-mode SVM guest: VERIFIED on real KVM.** Fix: VMCB EFER had
to include LMA (`SVME|LME|LMA`); marker
`vmm : guest longmode rax=12345678 exit=81 (64-bit guest ok)` is asserted by
`e2e-kvm.sh`.

**H34 — Alpine bzImage loader: PARTIAL.** Verified with evidence:
* `vmlinuz-lts` (10,961,920 B) and `initramfs-lts` (26,012,806 B) are appended
  to the image at LBA 40960/65536; the boot probe reads the `HdrS` header.
* The protected-mode payload copied to guest GPA 0x100000 is byte-identical to
  the file at offset 0x5000 (`fc fa 8d a6 e8 01 00 00`).
* The guest runs in 64-bit long mode (EFER=0x1500, own CR3), Linux stack assist
  works, and guest memory is isolated in a 128 MiB window (GPA 0..128 MiB →
  HPA 128..256 MiB).
* **Not reached:** userspace/serial. The decompressor faults on a high-half
  address (0xffffffffb92ff39a, PML4[511]) and then #UD; no VGA/serial output.
  Header relocation (pref 16 MiB + init_size 36.3 MiB) fits the window, so the
  remaining hypothesis is a boot_params value or the missing real-mode setup
  handover for the direct 32-bit entry.

**Egg/Android:** not attempted; depends on H34.

## Environment notes

Nested KVM in WSL works but needs `chmod 666 /dev/kvm` after every distro start;
build and boot must run in the same WSL invocation or a cold distro can read a
stale image. The Windows QEMU tree (`build\qemu-win64`) is absent, so
`e2e.ps1` cannot boot; WHPX failed earlier (`hr=c0350005`).

## What H34 still needs

1. Real-mode setup handover (load setup at 0x90000, pass boot_params, enter the
   protected-mode entry through the documented path), or the 64-bit handover
   entry if `xloadflags` requires it; or
2. A controlled 64-bit Linux/PVH payload with its own early serial console to
   sidestep decompressor relocation.
