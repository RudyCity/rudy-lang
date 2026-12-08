# RudyOS 0.5.43 — H35 verified: 64-bit long-mode guest on real KVM

Released 2026-12-09. The prerequisite for the Linux/Android guest track now
works under hardware virtualization.

## Fix

The H35 VMCB set `EFER.SVME | LME` but not **LMA**. On real AMD SVM that makes
the VMCB state invalid (VMRUN fails: exit `0xFFFFFFFF`). Setting
`EFER = SVME | LME | LMA` makes the 64-bit guest enter and reach `VMMCALL`:

```
vmm         : guest longmode rax=12345678 exit=81 (64-bit guest ok)
```

(The TCG path is unchanged: it cannot do SVM long mode and still reports
`exit=7f`; no check asserts the TCG case.)

## Verified

* `bash os/tools/e2e-kvm.sh` under real KVM (AMD Ryzen 7 6800H, `svm`,
  `/dev/kvm`, root or `chmod 666`) → **PASS 33 / SKIP 0 / FAIL 0**, including
  the new `guest longmode rax=12345678 exit=81 (64-bit guest ok)` check, NPT,
  event injection and the H30/H33 guest tests.
* `bash os/tools/e2e-linux.sh` (TCG) → **PASS 191 / SKIP 0 / FAIL 0**.
* kernel.bin **449,340 B = 878 sectors** (padded to 449,536).

## Operational note

`e2e-kvm.sh` does not build. Boot the image in the **same WSL invocation** as
the build (`bash os/tools/build.sh && bash os/tools/e2e-kvm.sh`), otherwise a
cold distro can read a stale/partial image from the Windows drive and produce an
empty serial log.

## Still open

* H34: load and boot the Alpine `vmlinuz-lts` + `initramfs-lts` with the 64-bit
  guest now that H35 works (next step).
* Android x86_64 image.
* Windows QEMU tree is still missing (`e2e.ps1` cannot boot); WHPX untested.
